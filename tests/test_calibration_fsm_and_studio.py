"""Regression & Gate Tests for Resumable Calibration FSM, Finger-Only Color Overlay,
Colored-Cap ROI Assist, and Multi-Sample Customizable Data Studio.

Uses synthetic landmarks, BGR arrays, FakeClock, FakeCapture, and tmp_path only
(never touches real camera hardware or saves any images to dataset storage).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Detection, Reason, TrackResult
from airwrite.web import COMMAND_GROUPS, ROUTE_GROUPS, WebRuntime, make_server
from core.calibration_wizard import (
    ALLOWED_TRANSITIONS,
    CalState,
    CalStep,
    CalibrationStateMachine,
)
from core.dataset import (
    DEFAULT_ANCHOR_CORNERS,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    EventType,
    FORBIDDEN_MEDIA_EXTENSIONS,
    TriggerType,
    build_session_plan,
)
from core.dataset.replay import replay_filtered
from core.finger_overlay import (
    FINGER_CHAINS,
    FingerStyleConfig,
    OverlayMode,
    build_finger_overlay,
    calibrate_cap_color,
    detect_colored_cap_roi,
    fuse_tip_with_cap,
    indicator_style_for_state,
    infer_pointing_finger,
    validate_hex_color,
)
from core.profile_storage import ProfileLibrary


class FakeClock:
    def __init__(self, initial: float = 100.0):
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


class FakeCapture:
    """In-memory capture stub for testing WebRuntime without camera hardware."""

    def __init__(self, clock: FakeClock, width: int = 640, height: int = 480, fps: float = 30.0):
        self.clock = clock
        self.actual_width = width
        self.actual_height = height
        self.actual_fps = fps
        self.opened = False
        self.released = False
        self.error = None
        self.error_code = None
        self._frames: list[tuple[float, np.ndarray]] = []
        self._lock = threading.Lock()
        self.stop_event = threading.Event()

    def start(self):
        self.opened = True
        return self

    def push_frame(self, frame: np.ndarray | None = None):
        with self._lock:
            img = frame if frame is not None else np.full((self.actual_height, self.actual_width, 3), 120, dtype=np.uint8)
            self._frames.append((self.clock(), img))

    def take(self):
        with self._lock:
            return self._frames.pop(0) if self._frames else None

    def release(self):
        self.released = True

    def close(self, timeout: float = 1.0):
        self.stop_event.set()
        self.release()


def _http_json(url: str, payload: dict | None = None, method: str | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"X-Airwrite": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))
    try:
        with urlopen(req, timeout=3) as res:
            raw = res.read()
            ct = res.headers.get("Content-Type", "")
            body = json.loads(raw.decode("utf-8")) if "json" in ct else raw
            return res.status, dict(res.headers), body
    except HTTPError as err:
        raw = err.read()
        ct = err.headers.get("Content-Type", "")
        body = json.loads(raw.decode("utf-8")) if "json" in ct else raw
        return err.code, dict(err.headers), body


def _make_hand_landmarks(
    tip_xy: tuple[float, float] = (0.50, 0.40),
    *,
    active_finger: str = "index",
    pinch_ratio: float = 0.70,
    extended_only: str | None = None,
) -> np.ndarray:
    """Build a valid 21x3 synthetic hand skeleton in normalized coordinates."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [0.50, 0.75, 0.0]

    base_xs = {"thumb": 0.41, "index": 0.45, "middle": 0.50, "ring": 0.55, "little": 0.60}
    base_ys = {"thumb": 0.65, "index": 0.55, "middle": 0.55, "ring": 0.56, "little": 0.58}

    for finger, chain in FINGER_CHAINS.items():
        bx, by = base_xs[finger], base_ys[finger]
        is_ext = extended_only is None or extended_only == finger
        ext_len = 0.24 if is_ext else 0.05
        for step_idx, lm_idx in enumerate(chain):
            frac = step_idx / 3.0
            lm[lm_idx] = [bx, by - frac * ext_len, -0.01 * step_idx]

    if extended_only is None:
        mcp_idx = FINGER_CHAINS[active_finger][0]
        mcp = lm[mcp_idx]
        target = np.array([float(tip_xy[0]), float(tip_xy[1]), -0.02], dtype=np.float32)
        for step_idx, lm_idx in enumerate(FINGER_CHAINS[active_finger]):
            frac = step_idx / 3.0
            lm[lm_idx] = mcp + frac * (target - mcp)

        if active_finger != "thumb":
            lm[4] = [float(tip_xy[0]) - float(pinch_ratio) * 0.20, float(tip_xy[1]), -0.02]
    return lm


def _make_runtime_server(tmp_path, clock=None, capture_factory=None, detector_factory=None, config=None):
    clock = clock or FakeClock()
    lib = ProfileLibrary(tmp_path / "profiles")
    lib.create("StudioTester")
    ds_root = tmp_path / "dataset_root"
    cfg = replace(
        config or Config(),
        dataset_data_root=str(ds_root),
        output=str(tmp_path / "exports" / "ink.png"),
    )
    if detector_factory is None:
        class EmptyDetector:
            def detect(self, frame, ts):
                return []

            def close(self):
                pass
        detector_factory = lambda _cfg: EmptyDetector()
    runtime = WebRuntime(
        cfg,
        clock=clock,
        detector_factory=detector_factory,
        capture_factory=capture_factory or (lambda _idx: FakeCapture(clock)),
        profile_library=lib,
        dataset_root=ds_root,
    )
    runtime.start()
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return runtime, f"http://127.0.0.1:{port}", server, thread


# ---------------------------------------------------------------------------
# PART 1: Calibration FSM Pause / Resume Deadlock Regression
# ---------------------------------------------------------------------------


def test_calibration_fsm_pause_resume_preserves_completed_steps_and_discards_partial_hold():
    gate_info = {"state": "NEEDS_SHORT_CAL", "reason": "test", "can_write": False}
    clock = FakeClock(10.0)
    sm = CalibrationStateMachine(Config(), clock=clock)
    assert sm.state == CalState.IDLE
    assert CalState.PAUSED in ALLOWED_TRANSITIONS[CalState.RUNNING]
    assert CalState.RUNNING in ALLOWED_TRANSITIONS[CalState.PAUSED]

    snap = sm.begin(now=clock())
    assert snap["state"] == CalState.STARTING_CAMERA.value
    assert sm.fsm_state == "STARTING_CAM"
    assert sm.snapshot(gate_info)["fsm_state"] == "STARTING_CAM"
    sm.on_camera_opened()

    # Partial HOLD (0.9s out of 2.0s) then PAUSE mid-step
    for _ in range(28):
        t = clock.advance(1.0 / 30.0)
        sm.on_track(TrackResult(True, Reason.OK, (0.50, 0.50), 0.20, 0.70, t), brightness=120.0)
    assert sm.state == CalState.RUNNING
    assert sm.step == CalStep.HOLD
    assert sm.wizard.hold_start is not None

    paused_res = sm.pause()
    assert sm.state == CalState.PAUSED
    assert paused_res["step"] == CalStep.HOLD.value
    assert sm.fsm_state == "PAUSED"
    assert sm.wizard.hold_start is None  # Partial in-progress hold dwell discarded cleanly

    # Double pause is idempotent; invalid jump PAUSED -> COMPLETE is rejected cleanly
    assert sm.pause()["idempotent"] is True
    with pytest.raises(ValueError, match="INVALID_TRANSITION"):
        sm._transition(CalState.COMPLETE)

    # Resume starts 0.4s settle window on exact HOLD step
    res_out = sm.resume(now=clock(), settle_seconds=0.4)
    assert sm.state == CalState.RUNNING
    assert res_out["step"] == CalStep.HOLD.value
    assert sm.snapshot(gate_info)["settling"] is True

    # Feed tracks during 0.4s settle window -> hold_start stays None until settle finishes
    for _ in range(10):  # ~0.33s < 0.4s
        t = clock.advance(1.0 / 30.0)
        sm.on_track(TrackResult(True, Reason.OK, (0.50, 0.50), 0.20, 0.70, t), brightness=120.0)
    assert sm.wizard.hold_start is None

    # Complete HOLD -> transitions cleanly to REACH
    for _ in range(70):
        t = clock.advance(1.0 / 30.0)
        sm.on_track(TrackResult(True, Reason.OK, (0.50, 0.50), 0.20, 0.70, t), brightness=120.0)
    assert sm.step == CalStep.REACH

    # Feed partial REACH corners, PAUSE on REACH, then RESUME -> HOLD stays completed!
    sm.on_track(TrackResult(True, Reason.OK, (0.2, 0.2), 0.20, 0.70, clock.advance(0.05)), brightness=120.0)
    sm.pause()
    assert sm.state == CalState.PAUSED
    assert sm.step == CalStep.REACH
    assert any(s["id"] == "HOLD" and s["status"] == "done" for s in sm.snapshot(gate_info)["steps"])

    sm.resume(now=clock(), settle_seconds=0.4)
    assert sm.state == CalState.RUNNING
    assert sm.step == CalStep.REACH

    # Finish 0.4s settle + feed full reach envelope -> COMPLETE
    for _ in range(15):
        clock.advance(1.0 / 30.0)
        sm.on_track(TrackResult(True, Reason.OK, (0.50, 0.50), 0.20, 0.70, clock()), brightness=120.0)
    corners = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    for idx in range(28):
        clock.advance(1.0 / 30.0)
        sm.on_track(TrackResult(True, Reason.OK, corners[idx % 4], 0.20, 0.70, clock()), brightness=120.0)

    sm.next()
    assert sm.state == CalState.COMPLETE
    assert sm.fsm_state == "COMPLETED"
    assert sm.snapshot(gate_info)["fsm_state"] == "COMPLETED"


def test_calibration_http_pause_resume_reuses_live_camera_and_reconnects_on_drop(tmp_path):
    clock = FakeClock(50.0)
    caps: list[FakeCapture] = []

    def cap_factory(_idx: int):
        cap = FakeCapture(clock)
        caps.append(cap)
        return cap

    lm = _make_hand_landmarks((0.5, 0.5))

    class SteadyDetector:
        def detect(self, frame, ts):
            return [Detection(landmarks=lm.copy(), confidence=0.95, handedness="Right", world_landmarks=lm * 0.1)]

        def close(self):
            pass

    runtime, url, server, thread = _make_runtime_server(
        tmp_path, clock=clock, capture_factory=cap_factory, detector_factory=lambda _c: SteadyDetector()
    )
    try:
        st, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert st == 200
        assert len(caps) == 1
        caps[0].push_frame()

        s = {}
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, s = _http_json(f"{url}/api/calibration/state")
            if s["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)
        assert s["state"] == CalState.RUNNING.value

        # Advance through HOLD -> REACH synchronously per processed frame (latest-frame capture pump)
        for _ in range(150):
            with runtime.lock:
                prev_fc = runtime.frame_count
                runtime.last_contact = clock()
            clock.advance(1.0 / 30.0)
            caps[0].push_frame()
            step_dl = time.monotonic() + 1.0
            while time.monotonic() < step_dl:
                with runtime.lock:
                    if runtime.frame_count > prev_fc:
                        break
                time.sleep(0.002)
            with runtime.lock:
                if runtime.calibration.step == CalStep.REACH:
                    break
        assert runtime.calibration.step == CalStep.REACH

        # Pause calibration -> camera stays alive!
        st, _, pause_res = _http_json(f"{url}/api/calibration/command", {"action": "pause", "client": "c1"})
        assert st == 200
        assert pause_res["calibration"]["state"] == CalState.PAUSED.value
        assert runtime.enabled is True
        assert caps[0].released is False

        # Resume calibration while camera is still live -> MUST reuse same capture handle (no reopen!)
        st, _, res_live = _http_json(f"{url}/api/calibration/command", {"action": "resume", "client": "c1"})
        assert st == 200
        assert res_live["reused_camera"] is True
        assert len(caps) == 1
        assert res_live["calibration"]["state"] == CalState.RUNNING.value
        assert res_live["calibration"]["step"] == CalStep.REACH.value

        # Pause again, simulate camera drop while PAUSED, then Resume -> auto-reconnects onto exact REACH step!
        _http_json(f"{url}/api/calibration/command", {"action": "pause", "client": "c1"})
        with runtime.lock:
            caps[0].released = True
            runtime.camera_ready = False
        st, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "resume", "client": "c1"})
        assert st == 200
        assert len(caps) == 2
        assert caps[1] is not caps[0]
        caps[1].push_frame()
        s2 = {}
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, s2 = _http_json(f"{url}/api/calibration/state")
            if s2["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)
        assert s2["state"] == CalState.RUNNING.value
        assert s2["step"] == CalStep.REACH.value
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
        thread.join(timeout=2)


def test_calibration_pause_cancel_restart_never_deadlocks():
    clock = FakeClock(100.0)
    sm = CalibrationStateMachine(Config(), clock=clock)
    sm.begin(now=clock())
    sm.on_camera_opened()
    sm.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.7, clock.advance(0.03)), brightness=120.0)
    sm.pause()
    assert sm.state == CalState.PAUSED
    cancelled = sm.cancel()
    assert cancelled["state"] == CalState.IDLE.value

    # Immediately restart -> cleanly re-enters STARTING_CAMERA / RUNNING
    restarted = sm.begin(now=clock())
    assert restarted["state"] == CalState.STARTING_CAMERA.value
    sm.on_camera_opened()
    sm.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.7, clock.advance(0.03)), brightness=120.0)
    assert sm.state == CalState.RUNNING


# ---------------------------------------------------------------------------
# PART 2: Finger-Only Color Isolation & Colored-Cap ROI Assist
# ---------------------------------------------------------------------------


def test_finger_only_isolates_4_joint_chain_all_fingers_while_dataset_keeps_21_landmarks(tmp_path):
    lm = _make_hand_landmarks((0.42, 0.35))
    custom_hex = "#a855f7"
    style = FingerStyleConfig(
        overlay_mode=OverlayMode.FINGER_ONLY.value,
        finger_color=custom_hex,
        non_active_opacity=0.0,
    ).validate()

    for finger, expected_chain in FINGER_CHAINS.items():
        overlay = build_finger_overlay(
            lm,
            valid=True,
            pen_state="WRITING",
            active_finger=finger,
            style=style,
            trail=[(0.40, 0.36), (0.42, 0.35)],
        )
        assert len(overlay["joints"]) == 4
        assert [j["index"] for j in overlay["joints"]] == list(expected_chain)
        assert len(overlay["bone_segments"]) == 3
        expected_segs = [[a, b] for a, b in zip(expected_chain, expected_chain[1:])]
        assert [s["indices"] for s in overlay["bone_segments"]] == expected_segs
        assert all(s["color"] == custom_hex for s in overlay["bone_segments"])
        assert overlay["ring_style"]["state"] == "WRITING"
        assert overlay["ring_style"]["color"] == custom_hex

    with pytest.raises(ValueError, match="hex"):
        validate_hex_color("not-a-color")

    # Even with FINGER_ONLY active, DatasetRecorder stores all 21 landmarks intact in NPZ
    cfg = DatasetConfig(anchor_hold_seconds=0.1, idle_timeout_s=0.15, trigger=TriggerType.HOLD_SPACE.value)
    storage = DatasetStorage(tmp_path / "ds", config=cfg)
    clock = FakeClock(10.0)
    storage.save_consent("w_finger", accepted=True, consent_version=cfg.consent_version, timestamp=clock())
    plan = build_session_plan("PILOT", seed=1, session_index=0, config=cfg)
    recorder = DatasetRecorder(
        storage,
        writer_id="w_finger",
        plan=plan,
        config=cfg,
        app_config=Config(pen_finger="ring"),
        hand="Right",
        mirror_state=True,
        clock=clock,
    )
    lm_ring = _make_hand_landmarks((0.50, 0.50), active_finger="ring")
    det = Detection(landmarks=lm_ring, confidence=0.95, handedness="Right", world_landmarks=lm_ring * 0.1)
    for _ in range(5):
        t = clock.advance(0.04)
        recorder.observe_frame(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.7, t), det)
    for cx, cy in DEFAULT_ANCHOR_CORNERS:
        for _ in range(4):
            t = clock.advance(0.04)
            d_c = Detection(landmarks=_make_hand_landmarks((cx, cy), active_finger="ring"), confidence=0.95, handedness="Right")
            recorder.observe_frame(TrackResult(True, Reason.OK, (cx, cy), 0.2, 0.7, t), d_c)
    recorder.set_custom_target("a", stay_on_target=True)
    for _ in range(8):
        t = clock.advance(0.04)
        recorder.observe_frame(TrackResult(True, Reason.OK, (0.45, 0.45), 0.2, 0.7, t), det, space_held=True)
    for _ in range(6):
        t = clock.advance(0.04)
        recorder.observe_frame(TrackResult(True, Reason.OK, (0.45, 0.45), 0.2, 0.7, t), det, space_held=False)
    sess_id = recorder.session_id
    recorder.close()
    sess = storage.load_session("w_finger", sess_id)
    assert sess.landmarks_raw.shape[1:] == (21, 3)
    assert np.isfinite(sess.landmarks_raw[-1]).all()


def test_indicator_style_and_pointing_finger_detection():
    assert indicator_style_for_state("HOVER", "#38bdf8")["halo"] is False
    assert indicator_style_for_state("WRITING", "#22c55e")["halo"] is True
    assert indicator_style_for_state("PAUSED", "#38bdf8")["dash"] == [5, 4]
    assert indicator_style_for_state("TRANSIT", "#38bdf8")["color"] == "#f59e0b"
    assert indicator_style_for_state("TRACKING_LOST", "#38bdf8")["show_x"] is True

    # Extend ONLY the middle finger -> infer_pointing_finger must pick "middle"
    lm_mid = _make_hand_landmarks(extended_only="middle")
    det = Detection(landmarks=lm_mid, confidence=0.95, handedness="Right")
    res = infer_pointing_finger(det)
    assert res["status"] == "ok"
    assert res["finger"] == "middle"


def test_colored_cap_roi_calibration_fusion_and_fallback():
    import cv2

    # Gray background with bright cyan/blue circular cap centered at pixel (160, 120) -> (0.5, 0.5)
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    cv2.circle(frame, (160, 120), 10, (255, 210, 0), -1)  # BGR cyan

    calib = calibrate_cap_color(frame, (160 / 319.0, 120 / 239.0), palm_scale=0.20)
    assert calib["status"] == "ok"

    cap_xy, conf, roi_box = detect_colored_cap_roi(frame, (0.51, 0.51), 0.20, calib)
    assert cap_xy is not None
    assert roi_box is not None and len(roi_box) == 4
    assert conf >= 0.55
    assert abs(cap_xy[0] - (160 / 319.0)) < 0.03
    assert abs(cap_xy[1] - (120 / 239.0)) < 0.03

    fused_cap, src_cap = fuse_tip_with_cap((0.52, 0.52), cap_xy, conf, cap_mode=True, conf_threshold=0.55)
    assert src_cap == "cap"
    assert fused_cap == cap_xy

    # Missing/occluded cap on blank frame falls back cleanly to MediaPipe tip without crash
    blank = np.full((240, 320, 3), 90, dtype=np.uint8)
    cap_none, conf_none, _ = detect_colored_cap_roi(blank, (0.50, 0.50), 0.20, calib)
    assert cap_none is None
    assert conf_none == 0.0
    fused_mp, src_mp = fuse_tip_with_cap((0.52, 0.52), cap_none, conf_none, cap_mode=True, conf_threshold=0.55)
    assert src_mp == "mediapipe"
    assert fused_mp == (0.52, 0.52)


# ---------------------------------------------------------------------------
# PART 3: Multi-Sample Customizable Data Studio
# ---------------------------------------------------------------------------


def _complete_recorder_anchor(recorder: DatasetRecorder, clock: FakeClock):
    lm = _make_hand_landmarks((0.5, 0.5))
    det = Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=lm * 0.1)
    hold_steps = int(math.ceil(recorder.config.anchor_hold_seconds * 30.0)) + 2
    for _ in range(hold_steps):
        t = clock.advance(1.0 / 30.0)
        recorder.observe_frame(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.7, t), det)
    for cx, cy in DEFAULT_ANCHOR_CORNERS:
        for _ in range(4):
            t = clock.advance(1.0 / 30.0)
            d_c = Detection(landmarks=_make_hand_landmarks((cx, cy)), confidence=0.95, handedness="Right", world_landmarks=lm * 0.1)
            recorder.observe_frame(TrackResult(True, Reason.OK, (cx, cy), 0.2, 0.7, t), d_c)


def test_studio_stay_on_target_5x_toggle_space_preroll_and_filmstrip_revisions(tmp_path):
    data_root = tmp_path / "dataset_root"
    clock = FakeClock(10.0)
    cfg = DatasetConfig(
        anchor_hold_seconds=0.1,
        idle_timeout_s=0.12,
        pre_roll_s=0.10,
        trigger=TriggerType.TOGGLE_SPACE.value,
        guide_mode="ghost",
        stay_on_target=True,
        variation_nudge=True,
    )
    storage = DatasetStorage(data_root, config=cfg)
    storage.save_consent("w_studio", accepted=True, consent_version=cfg.consent_version, timestamp=clock())
    app_cfg = Config(trigger_mode="toggle_space", finger_color="#22c55e", overlay_mode="FINGER_ONLY")
    plan = build_session_plan("PILOT", seed=7, session_index=0, config=cfg)
    recorder = DatasetRecorder(
        storage,
        writer_id="w_studio",
        plan=plan,
        config=cfg,
        app_config=app_cfg,
        hand="Right",
        mirror_state=True,
        clock=clock,
        stay_on_target=True,
        target_reps=None,  # Stay on target indefinitely until switched
        guide_mode="ghost",
        variation_nudge=True,
        pipeline_snapshot={"finger_color": "#22c55e", "overlay_mode": "FINGER_ONLY", "trigger_mode": "toggle_space"},
    )
    _complete_recorder_anchor(recorder, clock)
    recorder.set_custom_target("a", reps=None, stay_on_target=True, guide_mode="ghost")

    # Record 5 sequential repetitions of "a" in the SAME session using TOGGLE_SPACE + pre-roll
    for _ in range(5):
        for _ in range(5):
            t = clock.advance(1.0 / 30.0)
            lm = _make_hand_landmarks((0.40, 0.50))
            recorder.observe_frame(
                TrackResult(True, Reason.OK, (0.40, 0.50), 0.2, 0.7, t),
                Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=lm * 0.1),
                space_held=False,
            )
        for k in range(10):
            t = clock.advance(1.0 / 30.0)
            x = 0.40 + 0.02 * k
            lm = _make_hand_landmarks((x, 0.50))
            recorder.observe_frame(
                TrackResult(True, Reason.OK, (x, 0.50), 0.2, 0.7, t),
                Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=lm * 0.1),
                space_held=(k == 0 or k == 9),
            )
        for _ in range(6):
            t = clock.advance(1.0 / 30.0)
            lm = _make_hand_landmarks((0.58, 0.50))
            recorder.observe_frame(
                TrackResult(True, Reason.OK, (0.58, 0.50), 0.2, 0.7, t),
                Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=lm * 0.1),
                space_held=False,
            )

    st = recorder.state()
    assert st["stay_on_target"] is True
    assert st["counts_by_target"].get("a") == 5
    assert st["current_target_count"] == 5
    assert len(st["filmstrip"]) == 5
    assert all(card["guide_mode"] == "ghost" for card in st["filmstrip"])
    s0 = recorder._samples[0]
    first_ink_rel = next(i for i in range(s0.start_frame, s0.end_frame) if recorder._pen_state[i] == "INK")
    assert first_ink_rel > s0.start_frame  # pre-roll captured preceding hover frames

    # Variation nudge alternates speed/size tags
    speed_tags = {c["condition_tags"]["speed_tag"] for c in st["filmstrip"]}
    assert len(speed_tags) >= 2

    # Filmstrip Redo & Discard write immutable REDO/DISCARD events
    first_id = st["filmstrip"][0]["sample_id"]
    second_id = st["filmstrip"][1]["sample_id"]
    recorder.redo_sample(sample_id=first_id)
    recorder.discard_sample(sample_id=second_id)
    recorder.repeat_current_target(count=2)

    sess_id = recorder.session_id
    recorder.close()
    sess = storage.load_session("w_studio", sess_id)
    ev_types = [e.event_type for e in sess.events]
    assert EventType.REDO.value in ev_types
    assert EventType.DISCARD.value in ev_types

    # Replay works from landmarks only
    rep_view = replay_filtered(sess)
    assert rep_view.filtered_xy.shape[0] == len(sess.t)

    # Privacy invariant: ZERO image/video files written anywhere under data_root
    media_files = [
        p for p in data_root.rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS
    ]
    assert media_files == []


# ---------------------------------------------------------------------------
# PART 4 & ROUTES: Customization Persistence, Mid-Stroke Interrupt & HTTP Route
# ---------------------------------------------------------------------------


def test_studio_customization_mid_stroke_interrupt_prevents_bridge_and_persists_profile(tmp_path):
    clock = FakeClock(200.0)
    active_lm = {"lm": _make_hand_landmarks((0.40, 0.45), active_finger="middle")}

    class DynamicDetector:
        def detect(self, frame, ts):
            return [Detection(landmarks=active_lm["lm"].copy(), confidence=0.95, handedness="Left", world_landmarks=active_lm["lm"] * 0.1)]

        def close(self):
            pass

    runtime, url, server, thread = _make_runtime_server(
        tmp_path,
        clock=clock,
        detector_factory=lambda _c: DynamicDetector(),
        config=Config(enforce_access_gate=False),
    )
    try:
        st, _, _ = _http_json(f"{url}/api/command", {
            "action": "dataset_consent_accept",
            "client": "c1",
            "accepted": True,
            "consent_version": "1.0",
            "profile_id": runtime.profile["id"],
        })
        assert st == 200

        st, _, cfg_res = _http_json(f"{url}/api/command", {
            "action": "studio_settings",
            "client": "c1",
            "preferred_handedness": "Left",
            "pen_finger": "middle",
            "track_selected_finger": True,
            "overlay_mode": "FINGER_ONLY",
            "finger_color": "#22c55e",
            "tip_radius": 14,
            "bone_thickness": 5,
            "trail_length": 20,
            "non_active_opacity": 0.25,
            "trigger_mode": "toggle_space",
            "pinch_pair": "thumb+middle",
            "idle_timeout_s": 1.2,
            "pre_roll_s": 0.15,
            "guide_mode": "baseline",
            "stay_on_target": True,
        })
        assert st == 200
        assert cfg_res["ok"] is True

        # Start a live stroke in session (open trigger clears require_fresh_trigger, then toggle down -> WRITING)
        with runtime.lock:
            runtime.session.resume()
            tr0 = TrackResult(True, Reason.OK, (0.38, 0.45), 0.20, 0.70, clock.advance(0.03))
            runtime.session.update(tr0, False)
            tr1 = TrackResult(True, Reason.OK, (0.40, 0.45), 0.20, 0.70, clock.advance(0.03))
            runtime.session.update(tr1, True)
            tr2 = TrackResult(True, Reason.OK, (0.45, 0.45), 0.20, 0.70, clock.advance(0.03))
            runtime.session.update(tr2, True)
            assert runtime.session.pen.state.value == "WRITING"
            assert runtime.session.canvas.active is not None

        # Change pen_finger & color MID-STROKE via HTTP -> cleanly interrupts stroke (no bridge!)
        st, _, _ = _http_json(f"{url}/api/command", {
            "action": "studio_settings",
            "client": "c1",
            "pen_finger": "ring",
            "finger_color": "#ef4444",
        })
        assert st == 200
        with runtime.lock:
            assert runtime.session.pen.state.value != "WRITING"
            assert runtime.session.canvas.active is None
            assert len(runtime.session.canvas.strokes) == 1
            snap_after = runtime.snapshot()
            assert snap_after["studio"]["pen_finger"] == "ring"
            assert snap_after["studio"]["finger_color"] == "#ef4444"
            assert snap_after["studio"]["hand"] == "Left"
            assert snap_after["studio"]["pinch_pair"] == ["thumb", "middle"]
            assert snap_after["studio"]["idle_timeout_s"] == pytest.approx(1.2)
            assert snap_after["studio"]["pre_roll_s"] == pytest.approx(0.15)
            assert snap_after["studio"]["guide_mode"] == "baseline"
            assert snap_after["studio"]["stay_on_target"] is True

        profile_id = runtime.profile["id"]
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
        thread.join(timeout=2)

    reloaded_lib = ProfileLibrary(tmp_path / "profiles")
    reloaded_lib.select(profile_id)
    ds_root = tmp_path / "dataset_root"
    rt2 = WebRuntime(
        replace(Config(), dataset_data_root=str(ds_root), output=str(tmp_path / "exports" / "ink.png")),
        clock=clock,
        profile_library=reloaded_lib,
        dataset_root=ds_root,
    )
    snap2 = rt2.snapshot()
    assert snap2["studio"]["hand"] == "Left"
    assert snap2["studio"]["pen_finger"] == "ring"
    assert snap2["studio"]["finger_color"] == "#ef4444"
    assert snap2["studio"]["pinch_pair"] == ["thumb", "middle"]
    assert snap2["studio"]["guide_mode"] == "baseline"
    assert snap2["studio"]["stay_on_target"] is True
    assert snap2["studio"]["idle_timeout_s"] == pytest.approx(1.2)


def test_studio_ui_js_route_served_over_http(tmp_path):
    assert "/studio_ui.js" in ROUTE_GROUPS["A"]
    assert "studio_settings" in COMMAND_GROUPS["B"]
    assert "collect_set_target" in COMMAND_GROUPS["C"]

    runtime, url, server, thread = _make_runtime_server(tmp_path)
    try:
        st, hdrs, raw = _http_json(f"{url}/studio_ui.js")
        assert st == 200
        assert "javascript" in hdrs.get("Content-Type", "").lower()
        assert b"drawFingerOverlayCanvas" in raw
        assert b"renderFilmstripCards" in raw
        assert b"computePinchMeterState" in raw
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
        thread.join(timeout=2)


def test_apply_calibration_via_command_and_save_alias_persists_palm_scale_and_unlocks_board_across_polls(tmp_path):
    from core.profile_storage import PROFILE_FILENAME

    clock = FakeClock(300.0)
    cap = FakeCapture(clock, width=800, height=600, fps=20.0)
    lm = _make_hand_landmarks((0.5, 0.5))

    class CalDetector:
        def detect(self, frame, ts):
            return [Detection(landmarks=lm.copy(), confidence=0.95, handedness="Right", world_landmarks=lm * 0.1)]

        def close(self):
            pass

    runtime, url, server, thread = _make_runtime_server(
        tmp_path,
        clock=clock,
        capture_factory=lambda _idx: cap,
        detector_factory=lambda _c: CalDetector(),
    )
    try:
        profile_id = runtime.profile["id"]
        profile_path = Path(runtime.profile["folder"]) / PROFILE_FILENAME

        # Before calibration: /api/command apply_calibration fails explicitly (APPLY_NOT_READY, never silent)
        st_early, _, err_early = _http_json(f"{url}/api/command", {
            "action": "apply_calibration",
            "client": "c1",
            "profile_id": profile_id,
        })
        assert st_early == 400
        assert err_early["ok"] is False
        assert err_early["code"] == "APPLY_NOT_READY"

        # Run calibration steps 1-3 cleanly
        st_b, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert st_b == 200
        cap.push_frame()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cs = _http_json(f"{url}/api/calibration/state")
            if cs["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)

        with runtime.lock:
            t = max(300.0, float(runtime.calibration.wizard.last_timestamp or 300.0)) + 1.0 / 30.0
            clock.now = t
            runtime.last_contact = t
            runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.21, 0.6, t), brightness=120.0)
            for _ in range(62):
                t += 1.0 / 30.0
                clock.now = t
                runtime.last_contact = t
                runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.21, 0.6, t), brightness=120.0)
            corners = [(0.21, 0.11), (0.84, 0.11), (0.84, 0.79), (0.21, 0.79)]
            for idx in range(28):
                t += 1.0 / 30.0
                clock.now = t
                runtime.last_contact = t
                runtime.calibration.on_track(TrackResult(True, Reason.OK, corners[idx % 4], 0.21, 0.6, t), brightness=120.0)

        st_n, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "next", "client": "c1"})
        assert st_n == 200
        _, _, st_before = _http_json(f"{url}/api/state?client=c1")
        assert st_before["calibration"]["state"] == CalState.COMPLETE.value
        assert "Save setup" not in st_before["message"]
        assert "Apply Calibration" in st_before["calibration"]["instruction"]

        # Apply Calibration via POST /api/command apply_calibration
        st_ap, _, res_ap = _http_json(f"{url}/api/command", {
            "action": "apply_calibration",
            "client": "c1",
            "profile_id": profile_id,
        })
        assert st_ap == 200
        assert res_ap["ok"] is True
        assert res_ap["gate"]["state"] == "READY"
        assert res_ap["gate"]["calibration_level"] == "BASIC"
        assert res_ap["calibration"]["state"] == CalState.IDLE.value
        assert res_ap["calibration"]["applied"] is True
        assert all(step["status"] == "done" for step in res_ap["calibration"]["steps"])

        # Profile saved atomically on disk with rms_jitter, reach_box, min_cutoff, palm_scale, and camera_fingerprint
        saved = json.loads(profile_path.read_text(encoding="utf-8"))
        assert saved["palm_scale"] == pytest.approx(0.21)
        assert saved["camera_fingerprint"]["width"] == 800
        assert saved["camera_fingerprint"]["height"] == 600
        sc = saved["short_calibration"]
        assert sc["level"] == "BASIC"
        assert sc["passed"] is True
        assert sc["palm_scale"] == pytest.approx(0.21)
        assert sc["rms_jitter"] >= 0.0
        assert sc["reach_box"] == pytest.approx([0.21, 0.11, 0.84, 0.79])
        assert sc["min_cutoff"] > 0

        # Subsequent /api/state polls keep 3. Board unlocked (no bounce back to NEEDS_SHORT_CAL)
        for _ in range(4):
            _, _, poll_state = _http_json(f"{url}/api/state?client=c1")
            assert poll_state["gate"]["state"] == "READY"
            assert poll_state["gate"]["calibration_level"] == "BASIC"
            assert poll_state["calibrating"] is False
            assert poll_state["calibration"]["state"] == CalState.IDLE.value
            assert poll_state["calibration"]["applied"] is True
            assert "Save setup" not in poll_state["message"]

        # Verify legacy save_calibration alias via /api/command works on COMPLETE too
        _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        cap.push_frame()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cs2 = _http_json(f"{url}/api/calibration/state")
            if cs2["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)
        with runtime.lock:
            runtime.last_contact = clock()
            runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.22, 0.6, clock.advance(0.04)), brightness=120.0)
            for _ in range(62):
                runtime.last_contact = clock()
                runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.22, 0.6, clock.advance(0.04)), brightness=120.0)
            for idx in range(28):
                runtime.last_contact = clock()
                runtime.calibration.on_track(TrackResult(True, Reason.OK, corners[idx % 4], 0.22, 0.6, clock.advance(0.04)), brightness=120.0)
        _http_json(f"{url}/api/calibration/command", {"action": "next", "client": "c1"})
        st_sv, _, res_sv = _http_json(f"{url}/api/command", {
            "action": "save_calibration",
            "client": "c1",
            "profile_id": profile_id,
        })
        assert st_sv == 200
        assert res_sv["ok"] is True
        assert res_sv["gate"]["state"] == "READY"
        assert res_sv["calibration"]["applied"] is True
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
        thread.join(timeout=2)


def test_uncalibrated_fresh_profile_and_midway_exit_keep_board_and_collection_unlocked(tmp_path):
    """Fresh profile with zero calibration history uses safe defaults and unlocks Board/Camera/Practice/Dataset."""
    clock = FakeClock(500.0)
    cap = FakeCapture(clock, width=640, height=480, fps=30.0)
    active_lm = {"lm": _make_hand_landmarks((0.35, 0.45))}

    class MockDetector:
        def detect(self, frame, ts):
            return [Detection(landmarks=active_lm["lm"].copy(), confidence=0.95, handedness="Right", world_landmarks=active_lm["lm"] * 0.1)]

        def close(self):
            pass

    ds_root = tmp_path / "ds_unlock"
    lib = ProfileLibrary(tmp_path / "profiles_unlock")
    cfg = replace(Config(), dataset_data_root=str(ds_root), output=str(tmp_path / "exports" / "ink.png"))
    runtime = WebRuntime(
        cfg,
        clock=clock,
        detector_factory=lambda _c: MockDetector(),
        capture_factory=lambda _idx: cap,
        profile_library=lib,
        dataset_root=ds_root,
    )
    runtime.start()
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1. Even with zero profiles & zero calibration history, board is unlocked with safe defaults
        st_s0, _, s0 = _http_json(f"{url}/api/state?client=c1")
        assert st_s0 == 200
        assert s0["board_unlocked"] is True
        assert s0["can_open_board"] is True
        assert s0["camera_allowed"] is True
        assert s0["practice_allowed"] is True
        assert s0["calibration_required"] is False
        assert s0["gate"]["state"] == "READY"
        assert s0["gate"]["status"] == "UNLOCKED"
        assert s0["studio"]["reach_box"] == [0.15, 0.15, 0.85, 0.85]
        assert s0["studio"]["min_cutoff"] == pytest.approx(1.0)
        assert s0["studio"]["beta"] == pytest.approx(0.02)
        assert s0["studio"]["d_cutoff"] == pytest.approx(1.0)

        # 2. Create fresh profile with zero calibration -> still unlocked, starts camera & writes ink!
        st_c, _, _ = _http_json(f"{url}/api/command", {"action": "profile_create", "client": "c1", "name": "UncalWriter"})
        assert st_c == 200
        st_s1, _, s1 = _http_json(f"{url}/api/state?client=c1")
        assert st_s1 == 200 and s1["board_unlocked"] is True and s1["gate"]["state"] == "READY"

        st_go, _, _ = _http_json(f"{url}/api/command", {"action": "start", "client": "c1", "profile_id": s1["profile"]["id"]})
        assert st_go == 200
        t0 = clock()
        cap.push_frame()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl:
            _, _, st_live = _http_json(f"{url}/api/state?client=c1")
            with runtime.lock:
                ts_done = runtime.tracker.last_timestamp
            if st_live["camera_ready"] and ts_done is not None and ts_done >= t0:
                break
            time.sleep(0.01)
        assert st_live["camera_ready"] is True

        # Switch to space trigger, release open trigger -> draw stroke without calibration -> clear/undo work!
        _http_json(f"{url}/api/command", {"action": "settings", "client": "c1", "trigger_mode": "space"})
        for down, xy in (
            (False, (0.35, 0.45)),
            (False, (0.36, 0.45)),
            (True, (0.38, 0.46)),
            (True, (0.41, 0.48)),
            (True, (0.44, 0.50)),
            (False, (0.44, 0.50)),
        ):
            _http_json(f"{url}/api/command", {"action": "space", "client": "c1", "held": down})
            with runtime.lock:
                active_lm["lm"] = _make_hand_landmarks(xy)
                runtime.last_contact = clock()
            frame_ts = clock.advance(0.04)
            cap.push_frame()
            w_dl = time.monotonic() + 1.0
            while time.monotonic() < w_dl:
                with runtime.lock:
                    ts_done = runtime.tracker.last_timestamp
                if ts_done is not None and ts_done >= frame_ts:
                    break
                time.sleep(0.005)

        _, _, after_draw = _http_json(f"{url}/api/state?client=c1")
        assert after_draw["strokes"] >= 1
        assert _http_json(f"{url}/api/command", {"action": "undo", "client": "c1"})[0] == 200
        assert _http_json(f"{url}/api/command", {"action": "clear", "client": "c1"})[0] == 200

        # 3. Practice & consented dataset collection work without calibration!
        assert _http_json(f"{url}/api/command", {"action": "practice_start", "client": "c1"})[0] == 200
        assert _http_json(f"{url}/api/command", {"action": "practice_exit", "client": "c1"})[0] == 200
        _http_json(f"{url}/api/command", {"action": "dataset_consent_accept", "client": "c1", "accepted": True, "consent_version": "1.0"})
        assert _http_json(f"{url}/api/command", {"action": "collect_start", "client": "c1", "protocol_id": "PILOT"})[0] == 200
        assert _http_json(f"{url}/api/command", {"action": "collect_exit", "client": "c1"})[0] == 200

        # 4. Entering optional calibration and canceling mid-way still leaves board unlocked
        assert _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})[0] == 200
        assert _http_json(f"{url}/api/calibration/command", {"action": "cancel", "client": "c1"})[0] == 200
        assert _http_json(f"{url}/api/command", {"action": "start", "client": "c1"})[0] == 200
        assert _http_json(f"{url}/api/ink.png")[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
        thread.join(timeout=2)
