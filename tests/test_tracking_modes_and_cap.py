"""Regression & Gate Tests for 3-Mode Tracking, Colored-Cap Tracking & Complete Char Database.

All tests run hermetically with synthetic BGR images, FakeClock, FakeCapture, and tmp_path
(zero real camera access and zero forbidden image/video writes in dataset folders).
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from airwrite.config import Config, normalize_cap_strategy, normalize_tracking_mode
from airwrite.pen_controller import PenController, State
from airwrite.tracker import Detection, HandTracker, Reason, TrackResult
from airwrite.web import WebRuntime
from core.cap_tracker import (
    CAP_COLOR_PRESETS,
    CapTracker,
    calibrate_cap_color_patch,
    list_cap_presets,
    preset_cap_target,
)
from core.dataset import (
    DIGITS_09,
    FORBIDDEN_MEDIA_EXTENSIONS,
    LOWERCASE_AZ,
    SYMBOLS_COMMON,
    UPPERCASE_AZ,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    TriggerType,
    build_character_coverage,
    build_session_plan,
    compute_dataset_dashboard,
    resolve_target_catalogue,
)
from core.personalization import PersonalProfile
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage


class FakeClock:
    def __init__(self, initial: float = 100.0):
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


class SyntheticCapCapture:
    def __init__(self, frame_fn):
        self.frame_fn = frame_fn
        self.opened = False
        self.released = False
        self.error = None
        self.error_code = None
        self.actual_width = 320
        self.actual_height = 240
        self.actual_fps = 30.0
        self.actual_backend = "SYNTHETIC"

    def start(self):
        self.opened = True
        return self

    def take(self):
        if self.released:
            return None
        time.sleep(0.015)
        return time.monotonic(), self.frame_fn()

    def release(self):
        self.released = True

    def close(self, timeout: float = 1.0):
        self.released = True


def _make_hand(center_xy=(0.5, 0.5), *, scale=0.20, handedness="Right", confidence=0.95):
    cx, cy = center_xy
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [cx, cy + scale * 0.5, 0.0]
    lm[9] = [cx, cy - scale * 0.5, 0.0]
    lm[1] = [cx - 0.05, cy + scale * 0.3, 0.0]
    lm[2] = [cx - 0.07, cy + scale * 0.2, 0.0]
    lm[3] = [cx - 0.09, cy + scale * 0.1, 0.0]
    lm[4] = [cx - 0.10, cy, 0.0]
    for base, dx in ((5, -0.02), (13, 0.03), (17, 0.06)):
        for k in range(4):
            lm[base + k] = [cx + dx, cy - scale * 0.5 - k * 0.03, 0.0]
    # Extended index finger
    lm[6] = [cx, cy - scale * 0.65, -0.01]
    lm[7] = [cx, cy - scale * 0.80, -0.01]
    lm[8] = [cx, cy - scale * 0.95, -0.02]
    return Detection(landmarks=lm, confidence=confidence, handedness=handedness, world_landmarks=lm * 0.1)


def _draw_cap_frame(center_norm=(0.5, 0.5), bgr=(40, 220, 40), radius=12, width=320, height=240):
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    cx = int(round(center_norm[0] * (width - 1)))
    cy = int(round(center_norm[1] * (height - 1)))
    cv2.circle(frame, (cx, cy), radius, bgr, -1)
    return frame


def test_normalize_modes_and_strategies():
    assert normalize_tracking_mode("HAND") == "LOCKED_HAND"
    assert normalize_tracking_mode("LOCKED_HAND") == "LOCKED_HAND"
    assert normalize_tracking_mode("ANYONE_HAND") == "ANYONE_HAND"
    assert normalize_tracking_mode("COLOR_CAP_FINGER") == "COLOR_CAP_FINGER"
    assert normalize_cap_strategy("CAP_HYBRID") == "CAP_HYBRID"
    assert normalize_cap_strategy("CAP_ONLY") == "CAP_ONLY"
    with pytest.raises(ValueError):
        normalize_tracking_mode("UNKNOWN_MODE")
    with pytest.raises(ValueError):
        normalize_cap_strategy("UNKNOWN_STRAT")


def test_locked_hand_vs_anyone_hand_switching_and_anti_bridge():
    hand_a = _make_hand((0.20, 0.55), handedness="Left")
    hand_b = _make_hand((0.80, 0.55), handedness="Right")

    # 1) LOCKED_HAND refuses quick jump from Left to Right within lock_release_ms
    cfg_locked = Config(tracking_mode="LOCKED_HAND", preferred_handedness="Left").validate()
    tr_locked = HandTracker(cfg_locked)
    r1 = tr_locked.update([hand_a], 1.00, 1.00)
    assert r1.valid and r1.tracking_mode == "LOCKED_HAND"
    r2 = tr_locked.update([hand_b], 1.033, 1.033)
    assert not r2.valid and r2.reason == Reason.JUMP

    # 2) ANYONE_HAND breaks stroke with single JUMP (anti-bridge -> Pen SUSPENDED) then acquires Hand B next frame!
    cfg_any = Config(tracking_mode="ANYONE_HAND", preferred_handedness="Auto", trigger_mode="space").validate()
    tr_any = HandTracker(cfg_any)
    pen = PenController(cfg_any)
    a1 = tr_any.update([hand_a], 2.00, 2.00)
    assert a1.valid
    pen.update(a1.valid, False)  # Arm cleanly in HOVER (require_fresh_trigger=True on init)
    assert pen.state == State.HOVER
    pen.update(a1.valid, True)
    assert pen.state == State.WRITING

    a_swap = tr_any.update([hand_b], 2.033, 2.033)
    assert not a_swap.valid and a_swap.reason == Reason.JUMP and a_swap.hard_break is True
    pen.update(a_swap.valid, True, hard_break=a_swap.hard_break)
    assert pen.state == State.SUSPENDED  # Must NOT bridge while space still held

    a_b = tr_any.update([hand_b], 2.066, 2.066)
    assert a_b.valid and abs(a_b.point_xy[0] - 0.80) < 0.05
    # Still requires recovery_frames (3 valid frames) + fresh trigger release before writing with Hand B!
    pen.update(True, True)
    assert pen.state == State.SUSPENDED
    pen.update(True, False)
    pen.update(True, False)
    assert pen.state == State.HOVER
    pen.update(True, True)
    assert pen.state == State.WRITING

    # Overlapping hands near active locked hand still trigger HIJACK_OVERLAP in ANYONE_HAND
    overlap_1 = _make_hand((0.79, 0.55), handedness="Left")
    overlap_2 = _make_hand((0.81, 0.56), handedness="Right")
    r_ov = tr_any.update([overlap_1, overlap_2], 2.10, 2.10)
    assert not r_ov.valid and r_ov.reason == Reason.HIJACK_OVERLAP


def test_cap_presets_click_calibration_and_cap_only_jump_guard():
    preset_bgr = {
        "green_cap": (40, 220, 40),
        "blue_cap": (235, 110, 30),
        "red_cap": (30, 30, 235),
        "yellow_cap": (20, 230, 235),
        "orange_cap": (20, 140, 245),
        "magenta_cap": (220, 50, 235),
    }
    assert len(list_cap_presets()) == 6
    tracker = CapTracker()
    for idx, (pid, bgr) in enumerate(preset_bgr.items()):
        tracker.reset()
        frame = _draw_cap_frame((0.40, 0.50), bgr=bgr, radius=14)
        res, info = tracker.update_cap_only(frame, 1.0 + idx, 1.0 + idx, preset_cap_target(pid), conf_threshold=0.55)
        assert res.valid, f"Preset {pid} failed to detect synthetic cap: {res}"
        assert res.tracking_source == "cap"
        assert info["conf"] >= 0.55
        assert abs(res.point_xy[0] - 0.40) < 0.04
        assert abs(res.point_xy[1] - 0.50) < 0.04

    # 15x15 preview click calibration succeeds on vivid purple cap, rejects gray wall
    custom_frame = _draw_cap_frame((0.65, 0.35), bgr=(230, 60, 170), radius=12)
    pick_ok = calibrate_cap_color_patch(custom_frame, (0.65, 0.35), patch_half=7)
    assert pick_ok["status"] == "ok"
    pick_wall = calibrate_cap_color_patch(custom_frame, (0.10, 0.10), patch_half=7)
    assert pick_wall["status"] == "invalid"

    # CAP_ONLY tracks smooth motion and blocks teleport distractors
    tracker.reset()
    t1, _ = tracker.update_cap_only(_draw_cap_frame((0.30, 0.40), bgr=(230, 60, 170)), 10.00, 10.00, pick_ok)
    assert t1.valid
    t2, _ = tracker.update_cap_only(_draw_cap_frame((0.33, 0.41), bgr=(230, 60, 170)), 10.033, 10.033, pick_ok)
    assert t2.valid
    t_jump, _ = tracker.update_cap_only(_draw_cap_frame((0.90, 0.85), bgr=(230, 60, 170)), 10.066, 10.066, pick_ok, max_jump=0.35)
    assert not t_jump.valid and t_jump.reason == Reason.JUMP


def test_web_runtime_cap_only_pinch_warning_click_cal_and_no_bridge(tmp_path):
    current_pos = [0.45, 0.48]

    class EmptyDetector:
        def detect(self, frame, ts):
            return []

        def close(self):
            pass

    cap = SyntheticCapCapture(lambda: _draw_cap_frame(tuple(current_pos), bgr=(40, 220, 40), radius=14))
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("CapUser")
    lib.select(entry["id"])

    runtime = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="pinch"),
        profile_library=lib,
        detector_factory=lambda _c: EmptyDetector(),
        capture_factory=lambda _idx: cap,
        dataset_root=tmp_path / "ds",
    )
    runtime.start()
    try:
        # 1) Selecting CAP_ONLY while trigger=pinch explicitly surfaces PINCH_REQUIRES_HAND_SKELETON
        res_warn = runtime.command({
            "action": "studio_settings",
            "client": "c1",
            "tracking_mode": "COLOR_CAP_FINGER",
            "cap_assist_strategy": "CAP_ONLY",
            "trigger_mode": "pinch",
        })
        assert res_warn["status"] == "PINCH_REQUIRES_HAND_SKELETON"
        assert runtime.snapshot()["tracking_status"] == "PINCH_REQUIRES_HAND_SKELETON"

        # 2) Start camera -> wait for live frame -> preview click calibrate on green cap at (0.45, 0.48)
        runtime.command({"action": "camera_start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not runtime.snapshot()["camera_ready"]:
            time.sleep(0.01)
        assert runtime.snapshot()["camera_ready"] is True

        cal_res = runtime.command({
            "action": "cap_calibrate",
            "client": "c1",
            "norm_x": 0.45,
            "norm_y": 0.48,
            "enable": True,
            "tracking_mode": "COLOR_CAP_FINGER",
            "cap_assist_strategy": "CAP_ONLY",
        })
        assert cal_res["cap_color_target"]["status"] == "ok"

        # Switch trigger to space and verify CAP_ONLY draws strokes with EmptyDetector (no skeleton)
        runtime.command({"action": "studio_settings", "client": "c1", "trigger_mode": "space"})
        runtime.command({"action": "resume", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = runtime.snapshot()
            if snap["finger_overlay"] and snap["finger_overlay"]["cap"]["source"] == "cap":
                break
            time.sleep(0.01)
        assert runtime.snapshot()["finger_overlay"]["cap"]["source"] == "cap"

        runtime.command({"action": "space", "client": "c1", "held": True})
        current_pos[0], current_pos[1] = 0.49, 0.50
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if runtime.snapshot()["state"] == "WRITING":
                break
            time.sleep(0.01)
        assert runtime.snapshot()["state"] == "WRITING"

        # Switching to LOCKED_HAND mid-stroke must interrupt active stroke & reset space (ZERO bridge)
        runtime.command({"action": "studio_settings", "client": "c1", "tracking_mode": "LOCKED_HAND"})
        snap_after = runtime.snapshot()
        assert snap_after["state"] != "WRITING"
        assert snap_after["studio"]["tracking_mode"] == "LOCKED_HAND"
    finally:
        runtime.close()


def test_profile_persists_tracking_mode_cap_strategy_and_preset(tmp_path):
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create(
        "PresetUser",
        tracking_mode="COLOR_CAP_FINGER",
        cap_assist_strategy="CAP_ONLY",
        cap_color_preset="blue_cap",
        cap_mode=True,
    )
    loaded = ProfileStorage(Path(lib.folder(entry["id"])) / PROFILE_FILENAME).load()
    assert loaded.tracking_mode == "COLOR_CAP_FINGER"
    assert loaded.cap_assist_strategy == "CAP_ONLY"
    assert loaded.cap_color_preset == "blue_cap"
    cfg = loaded.to_config().validate()
    assert cfg.tracking_mode == "COLOR_CAP_FINGER"
    assert cfg.cap_assist_strategy == "CAP_ONLY"
    assert cfg.cap_color_preset == "blue_cap"

    # Legacy HAND profile loads as canonical LOCKED_HAND cleanly
    legacy = PersonalProfile.from_dict({"schema_version": 3, "name": "Old", "tracking_mode": "HAND"})
    assert legacy.tracking_mode == "LOCKED_HAND"


def test_complete_character_database_prompts_and_dual_stream_storage(tmp_path):
    assert len(LOWERCASE_AZ) == 26
    assert len(UPPERCASE_AZ) == 26
    assert len(DIGITS_09) == 10
    assert len(SYMBOLS_COMMON) == 14
    assert resolve_target_catalogue("LOWERCASE_AZ") == list(LOWERCASE_AZ)
    assert resolve_target_catalogue("SYMBOLS_COMMON") == list(SYMBOLS_COMMON)
    assert len(resolve_target_catalogue("WORDS")) >= 10
    assert len(resolve_target_catalogue("TRANSIT_DRILLS")) >= 4

    for pid, expected_len in (("LOWERCASE_AZ", 26), ("UPPERCASE_AZ", 26), ("DIGITS_09", 10), ("SYMBOLS_COMMON", 14)):
        plan = build_session_plan(pid, seed=0, session_index=0)
        assert len(plan.prompts) == expected_len

    cfg = DatasetConfig(anchor_hold_seconds=0.1, idle_timeout_s=0.12, trigger=TriggerType.HOLD_SPACE.value)
    storage = DatasetStorage(tmp_path / "ds", config=cfg)
    clock = FakeClock(200.0)
    storage.save_consent("w_char", accepted=True, consent_version=cfg.consent_version, timestamp=clock())

    plan1 = build_session_plan("LOWERCASE_AZ", seed=0, session_index=0, config=cfg)
    app_cfg1 = Config(tracking_mode="COLOR_CAP_FINGER", cap_mode=True, cap_assist_strategy="CAP_ONLY", trigger_mode="space")
    rec1 = DatasetRecorder(
        storage,
        writer_id="w_char",
        session_id="s_char_01",
        plan=plan1,
        config=cfg,
        app_config=app_cfg1,
        hand="Auto",  # Auto in CAP_ONLY must pass DatasetSession validation cleanly!
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        async_save=False,
    )
    rec1.set_custom_targets(["a", "7", "?"], stay_on_target=False, guide_mode="ghost")

    for ch, cx, use_cap in (("a", 0.35, False), ("7", 0.50, True), ("?", 0.65, True)):
        for i in range(6):
            t = clock.advance(1.0 / 30.0)
            tr = TrackResult(
                True,
                Reason.OK,
                (cx + i * 0.01, 0.50 + i * 0.01),
                0.20,
                math.inf,
                t,
                tracking_mode="COLOR_CAP_FINGER",
                tracking_source="cap" if use_cap else "mediapipe",
                cap_xy=(cx + i * 0.01, 0.50) if use_cap else None,
                cap_conf=0.91 if use_cap else 0.0,
            )
            det = None if use_cap else _make_hand((cx + i * 0.01, 0.50))
            rec1.observe_frame(
                tr,
                det,
                space_held=True,
                raw_2d_xy=(400.0 + i * 5.0, 300.0),
                display_2d_xy=(400.0 + i * 5.0, 280.0),
            )
        rec1.observe_frame(TrackResult(True, Reason.OK, (cx + 0.05, 0.50), 0.20, math.inf, clock.advance(0.03)), None, space_held=False)
        rec1.observe_frame(TrackResult(True, Reason.OK, (cx + 0.05, 0.50), 0.20, math.inf, clock.advance(0.20)), None, space_held=False)
    rec1.close()

    loaded = storage.load_session("w_char", "s_char_01")
    assert loaded.tracking_mode_frame is not None and len(loaded.tracking_mode_frame) == loaded.num_frames
    assert loaded.tracking_source is not None and "cap" in set(loaded.tracking_source.tolist())
    assert [s.target_text for s in loaded.samples] == ["a", "7", "?"]
    assert all(s.attempt_index == 1 for s in loaded.samples)
    assert all(s.strokes_2d and len(s.strokes_2d[0]["raw_points"]) >= 5 for s in loaded.samples)

    # Session 2 for same writer increments cumulative attempt_index and coverage seamlessly
    rec2 = DatasetRecorder(
        storage,
        writer_id="w_char",
        session_id="s_char_02",
        plan=plan1,
        config=cfg,
        app_config=app_cfg1,
        hand="Right",
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        async_save=False,
    )
    st2 = rec2.state()
    assert st2["cumulative_counts_by_target"]["a"] == 1
    assert st2["cumulative_counts_by_target"]["7"] == 1
    assert st2["cumulative_counts_by_target"]["?"] == 1
    assert st2["coverage"]["lowercase_covered"] == 1
    assert st2["coverage"]["digits_covered"] == 1
    assert st2["coverage"]["symbols_covered"] == 1

    for i in range(5):
        t = clock.advance(1.0 / 30.0)
        rec2.observe_frame(TrackResult(True, Reason.OK, (0.35 + i * 0.01, 0.50), 0.20, math.inf, t), None, space_held=True)
    rec2.observe_frame(TrackResult(True, Reason.OK, (0.40, 0.50), 0.20, math.inf, clock.advance(0.03)), None, space_held=False)
    rec2.observe_frame(TrackResult(True, Reason.OK, (0.40, 0.50), 0.20, math.inf, clock.advance(0.20)), None, space_held=False)
    rec2.close()

    loaded2 = storage.load_session("w_char", "s_char_02")
    assert loaded2.samples[0].target_text == "a"
    assert loaded2.samples[0].attempt_index == 2

    dash = compute_dataset_dashboard(tmp_path / "ds", config=cfg)
    assert dash["counts_by_target"]["a"] == 2
    assert dash["counts_by_target"]["7"] == 1
    assert dash["counts_by_target"]["?"] == 1
    cov = build_character_coverage(dash["counts_by_target"])
    assert cov["lowercase_covered"] == 1

    # Verify zero forbidden image/video files exist anywhere in data root
    bad_files = [
        p for p in (tmp_path / "ds").rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS
    ]
    assert bad_files == []


def test_cap_hybrid_local_roi_fallback_and_canonical_tracking_source():
    from core.cap_tracker import canonical_tracking_source

    target = preset_cap_target("green_cap")
    frame = _draw_cap_frame(center_norm=(0.45, 0.55), bgr=(20, 210, 20), radius=14, width=320, height=240)
    tracker = CapTracker()
    # First seed hybrid while MediaPipe tip is present
    xy1, conf1, src1, _ = tracker.update_hybrid(frame, (0.45, 0.55), 0.18, target, conf_threshold=0.5, timestamp=1.0)
    assert xy1 is not None and src1 == "cap" and conf1 >= 0.5
    # Move cap slightly and drop MediaPipe tip -> velocity-gated local ROI fallback recovers cap!
    frame2 = _draw_cap_frame(center_norm=(0.48, 0.55), bgr=(20, 210, 20), radius=14, width=320, height=240)
    xy2, conf2, src2, _ = tracker.update_hybrid(frame2, None, 0.18, target, conf_threshold=0.5, timestamp=1.04)
    assert xy2 is not None and src2 == "cap" and conf2 >= 0.5

    assert canonical_tracking_source("LOCKED_HAND", "CAP_HYBRID", "mediapipe", valid=True) == "MEDIAPIPE"
    assert canonical_tracking_source("COLOR_CAP_FINGER", "CAP_HYBRID", "cap", valid=True) == "CAP_HYBRID"
    assert canonical_tracking_source("COLOR_CAP_FINGER", "CAP_ONLY", "cap", valid=True) == "CAP_ONLY"
    assert canonical_tracking_source("ANYONE_HAND", "CAP_HYBRID", "mediapipe", valid=False) == "NONE"

    cal = calibrate_cap_color_patch(frame, (0.45, 0.55), 0.20)
    assert cal["hex_preview"].startswith("#") and len(cal["hex_preview"]) == 7


def test_locked_hand_auto_reacquire_within_3s_and_requires_fresh_trigger():
    from airwrite.pen_controller import PinchTrigger

    cfg = Config(tracking_mode="LOCKED_HAND", trigger_mode="space", auto_reacquire_seconds=3.0)
    tracker = HandTracker(cfg)
    pen = PinchTrigger(cfg)
    ctrl = PenController(cfg)

    h1 = _make_hand((0.50, 0.50), handedness="Right")
    r1 = tracker.update([h1], 1.0, 1.0)
    assert r1.valid and not r1.reacquired
    ctrl.update(True, False)
    assert ctrl.update(True, True).start

    # Brief dropout drops lock and suspends pen (require_fresh_trigger=True)
    r_lost = tracker.update([], 1.1, 1.1)
    assert not r_lost.valid
    ev_lost = ctrl.update(False, True, hard_break=True)
    assert ctrl.state == State.SUSPENDED

    # Same region/scale hand returns within 2.0s (<= 3.0s) -> auto-reacquires, still no ink until fresh trigger
    h_back = _make_hand((0.53, 0.49), handedness="Right")
    r2 = tracker.update([h_back], 2.0, 2.0)
    # After long frame gap (>stale_ms), first frame sets STALE, next frame reacquires smoothly
    if not r2.valid:
        r2 = tracker.update([h_back], 2.033, 2.033)
    assert r2.valid and r2.reacquired is True
    # Trigger still held -> no bridge until trigger released
    for ts in range(cfg.recovery_frames + 1):
        ev = ctrl.update(True, True)
        assert not ev.append


def test_index_middle_disambiguation_emits_finger_warning():
    # Build detection where index is folded toward wrist and middle is extended
    h = _make_hand((0.5, 0.5))
    lm = h.landmarks.copy()
    # Curl index: move tip 8 below pip 6
    lm[6] = [0.50, 0.35, 0.0]
    lm[8] = [0.50, 0.52, 0.0]
    # Extend middle: tip 12 far above pip 10
    lm[10] = [0.52, 0.36, 0.0]
    lm[12] = [0.52, 0.20, 0.0]
    folded_idx = Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=None)

    tr_idx = HandTracker(Config(pen_finger="index")).update([folded_idx], 1.0, 1.0)
    assert not tr_idx.valid and tr_idx.reason == Reason.ANATOMY
    assert tr_idx.finger_warning == "IndexCurledMiddleExtended"

    # Now fold middle and extend index, track_selected_finger=True, pen_finger="middle"
    lm2 = h.landmarks.copy()
    lm2[6] = [0.50, 0.36, 0.0]
    lm2[8] = [0.50, 0.20, 0.0]
    lm2[10] = [0.52, 0.35, 0.0]
    lm2[12] = [0.52, 0.52, 0.0]
    folded_mid = Detection(landmarks=lm2, confidence=0.95, handedness="Right", world_landmarks=None)
    tr_mid = HandTracker(Config(pen_finger="middle", track_selected_finger=True)).update([folded_mid], 2.0, 2.0)
    assert tr_mid.finger_warning == "MiddleCurledIndexExtended"


def test_4_point_homography_flattening_depth_comp_and_zero_stationary_lead():
    from airwrite.filters import OneEuro2D, depth_gain_scale, extract_quad_from_points, map_reach

    quad = ((0.20, 0.25), (0.82, 0.20), (0.76, 0.78), (0.24, 0.80))
    cfg = Config(canvas_width=960, canvas_height=640, reach_quad=quad, baseline_palm_scale=0.20)
    expected_corners = [(0.0, 0.0), (959.0, 0.0), (959.0, 639.0), (0.0, 639.0)]
    for src_pt, dst_px in zip(quad, expected_corners):
        mapped = map_reach(src_pt, cfg, palm_scale=0.20)
        assert abs(mapped[0] - dst_px[0]) < 1.0
        assert abs(mapped[1] - dst_px[1]) < 1.0

    # Depth compensation clamps cleanly to [0.75, 1.35]
    assert depth_gain_scale(0.10, 0.20) == pytest.approx(1.35)
    assert depth_gain_scale(0.40, 0.20) == pytest.approx(0.75)

    # Extract convex quad from points cleanly
    ext = extract_quad_from_points(list(quad))
    assert ext is not None and len(ext) == 4

    # Stationary hold has 0 ms predictive lead & causal spike guard dampens single outlier
    filt = OneEuro2D(Config(beta=0.05, predictive_lead_max_ms=15.0, spike_guard_enabled=True))
    p1 = filt.update((300.0, 300.0), 0.0)
    p2 = filt.update((300.0, 300.0), 0.033)
    p3 = filt.update((300.0, 300.0), 0.066)
    assert p3 == pytest.approx((300.0, 300.0), abs=1e-6)
    # Teleport spike (+200px in 33ms) is attenuated rather than jumping full +200px
    p_spike = filt.update((500.0, 300.0), 0.099)
    assert p_spike[0] < 380.0


def test_browser_webcam_process_frame_and_telemetry_counters(tmp_path):
    import base64
    import json
    import threading
    import urllib.request
    from airwrite.web import make_server

    class FastDet:
        def detect(self, _frame, _ts):
            return [_make_hand((0.5, 0.5))]

        def close(self):
            return None

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("BrowserCamUser")
    lib.select(entry["id"])
    runtime = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        detector_factory=lambda _c: FastDet(),
        capture_factory=lambda _idx: None,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        frame_bgr = _draw_cap_frame((0.5, 0.5), bgr=(30, 180, 30), width=160, height=120)
        ok, enc = cv2.imencode(".jpg", frame_bgr)
        assert ok
        data_url = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/api/process_frame",
            data=json.dumps({"client": "bc1", "image_data_url": data_url}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Airwrite": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            out = json.loads(resp.read().decode("utf-8"))
        assert out["ok"] is True
        assert "tracking_fps" in out and "capture_fps" in out and "dropped_frames" in out
        snap = runtime.snapshot()
        assert snap["camera_ready"] is True
        assert snap["tracking_source"] if "tracking_source" in snap else ("tracking_fps" in snap)
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_whole_hand_stabilization_carries_blur_spikes_and_triggers_antibridge_past_limit():
    from airwrite.pen_controller import State
    from airwrite.session import InkSession

    cfg = Config(trigger_mode="space", tracking_anchor="stabilized_tip").validate()
    tracker = HandTracker(cfg)
    session = InkSession(cfg)

    h0 = _make_hand((0.40, 0.50))
    r0 = tracker.update([h0], 1.000, 1.000)
    assert r0.valid and r0.palm_anchor_xy is not None
    session.update(r0, space_held=False)
    assert session.pen.state == State.HOVER

    h1 = _make_hand((0.42, 0.50))
    r1 = tracker.update([h1], 1.033, 1.033)
    assert r1.valid and not r1.stabilized_carry
    session.update(r1, space_held=True)
    assert session.pen.state == State.WRITING
    tip_rel_x = r1.point_xy[0] - r1.palm_anchor_xy[0]
    tip_rel_y = r1.point_xy[1] - r1.palm_anchor_xy[1]

    # 2 consecutive frames where fingertip suffers extreme blur spike while palm moves smoothly
    for step, cx in enumerate((0.44, 0.46), start=2):
        ts = 1.0 + step * 0.033
        h_spike = _make_hand((cx, 0.50))
        h_spike.landmarks[8, :2] = [0.88, 0.14]  # wild anatomical detachment/jump
        tr = tracker.update([h_spike], ts, ts)
        assert tr.valid and tr.stabilized_carry is True
        expected_x = tr.palm_anchor_xy[0] + tip_rel_x
        expected_y = tr.palm_anchor_xy[1] + tip_rel_y
        assert abs(tr.point_xy[0] - expected_x) < 1e-5
        assert abs(tr.point_xy[1] - expected_y) < 1e-5
        session.update(tr, space_held=True)
        assert session.pen.state == State.WRITING

    # 3rd consecutive spiked frame (> 2 frames carry limit) -> hard_break Anti-Bridge SUSPENDED
    h_spike3 = _make_hand((0.48, 0.50))
    h_spike3.landmarks[8, :2] = [0.88, 0.14]
    tr3 = tracker.update([h_spike3], 1.132, 1.132)
    assert not tr3.valid and tr3.hard_break is True
    session.update(tr3, space_held=True)
    assert session.pen.state == State.SUSPENDED
    assert session.pen.require_fresh_trigger is True


def test_whole_hand_palm_anchor_immune_to_tip_curl_and_runtime_default_full_skeleton(tmp_path):
    cfg = Config(trigger_mode="space", tracking_anchor="whole_hand", track_selected_finger=True).validate()
    assert cfg.overlay_mode == "FULL_SKELETON"
    tracker = HandTracker(cfg)

    h1 = _make_hand((0.45, 0.52))
    r1 = tracker.update([h1], 1.000, 1.000)
    assert r1.valid and r1.tracking_anchor == "whole_hand"
    expected1 = 0.65 * h1.landmarks[5, :2] + 0.35 * np.array(r1.palm_anchor_xy)
    assert r1.point_xy[0] == pytest.approx(float(expected1[0]), abs=1e-5)
    assert r1.point_xy[1] == pytest.approx(float(expected1[1]), abs=1e-5)

    # Curl/jitter fingertip wildly on frame 2 -> whole_hand pointer stays glued smoothly to palm/knuckle
    h2 = _make_hand((0.48, 0.51))
    h2.landmarks[8, :2] = [0.92, 0.88]
    r2 = tracker.update([h2], 1.033, 1.033)
    assert r2.valid and r2.tracking_anchor == "whole_hand"
    expected2 = 0.65 * h2.landmarks[5, :2] + 0.35 * np.array(r2.palm_anchor_xy)
    assert r2.point_xy[0] == pytest.approx(float(expected2[0]), abs=1e-5)
    assert r2.point_xy[1] == pytest.approx(float(expected2[1]), abs=1e-5)

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("AnchorUser")
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        detector_factory=lambda _c: None,
        capture_factory=lambda _idx: None,
        dataset_root=tmp_path / "ds",
    )
    try:
        snap0 = rt.snapshot()
        assert snap0["studio"]["overlay_mode"] == "FULL_SKELETON"
        assert snap0["studio"]["tracking_anchor"] == "stabilized_tip"
        res = rt.command({"action": "studio_settings", "client": "c1", "tracking_anchor": "whole_hand"})
        assert res["studio"]["tracking_anchor"] == "whole_hand"
    finally:
        rt.close()


def test_whole_hand_antibridge_on_multiframe_loss_and_overlap():
    from airwrite.pen_controller import State
    from airwrite.session import InkSession

    cfg = Config(trigger_mode="space", tracking_anchor="whole_hand", hijack_iou=0.15).validate()
    tracker = HandTracker(cfg)
    session = InkSession(cfg)

    h1 = _make_hand((0.50, 0.50))
    session.update(tracker.update([h1], 1.000, 1.000), space_held=False)
    session.update(tracker.update([_make_hand((0.51, 0.50))], 1.033, 1.033), space_held=True)
    assert session.pen.state == State.WRITING

    # Overlapping second hand (IoU > 0.15) suspends writing & requires fresh trigger
    h_ov = _make_hand((0.52, 0.50), handedness="Left")
    for k in range(3):
        ts = 1.066 + k * 0.033
        r_ov = tracker.update([h1, h_ov], ts, ts)
        assert not r_ov.valid and r_ov.reason == Reason.HIJACK_OVERLAP
        session.update(r_ov, space_held=True)
    assert session.pen.state == State.SUSPENDED
    assert session.pen.require_fresh_trigger is True

    # Recover trigger release -> fresh stroke -> multi-frame hand loss suspends cleanly
    for k in range(cfg.recovery_frames + 1):
        ts = 1.200 + k * 0.033
        session.update(tracker.update([_make_hand((0.51, 0.50))], ts, ts), space_held=False)
    session.update(tracker.update([_make_hand((0.52, 0.50))], 1.350, 1.350), space_held=True)
    assert session.pen.state == State.WRITING

    for k in range(cfg.recovery_frames):
        ts = 1.383 + k * 0.033
        r_lost = tracker.update([], ts, ts)
        assert not r_lost.valid and r_lost.reason == Reason.NO_HAND
        session.update(r_lost, space_held=True)
    assert session.pen.state == State.SUSPENDED
    assert session.pen.require_fresh_trigger is True


def test_foreshortened_and_pinching_finger_accepted_and_defaults_stay_hand():
    from core.personalization import PersonalProfile

    default_cfg = Config().validate()
    default_prof = PersonalProfile()
    assert default_cfg.tracking_mode == "LOCKED_HAND" and default_cfg.cap_mode is False
    assert default_cfg.cap_assist_strategy == "CAP_HYBRID"
    assert default_prof.tracking_mode == "LOCKED_HAND" and default_prof.cap_mode is False

    for mode in ("LOCKED_HAND", "ANYONE_HAND"):
        cfg = Config(tracking_mode=mode, trigger_mode="space").validate()
        tracker = HandTracker(cfg)

        # Tilted/foreshortened palm (small 2D palm scale=0.10) with extended index toward webcam
        h_tilt = _make_hand((0.50, 0.55), scale=0.10)
        h_tilt.landmarks[6] = [0.50, 0.45, -0.01]
        h_tilt.landmarks[7] = [0.50, 0.36, -0.03]
        h_tilt.landmarks[8] = [0.50, 0.28, -0.05]  # 1.7x foreshortened palm scale (>1.45 old limit)
        r_tilt = tracker.update([h_tilt], 1.000, 1.000)
        assert r_tilt.valid and r_tilt.reason == Reason.OK

        # Pointing straight into the webcam (2D tip overlaps PIP, 3D z extends toward camera)
        h_fwd = _make_hand((0.50, 0.55), scale=0.14)
        h_fwd.landmarks[6] = [0.50, 0.42, -0.01]
        h_fwd.landmarks[8] = [0.50, 0.44, -0.06]
        r_fwd = tracker.update([h_fwd], 1.033, 1.033)
        assert r_fwd.valid and r_fwd.reason == Reason.OK

        # Brisk burst movement (15ms inter-frame delta) stays locked and valid
        h_fast = _make_hand((0.58, 0.50), scale=0.14)
        r_fast = tracker.update([h_fast], 1.048, 1.048)
        assert r_fast.valid and r_fast.reason == Reason.OK

    # Pinch gesture (thumb + index closing): must never be rejected as Reason.ANATOMY
    pinch_cfg = Config(trigger_mode="pinch", tracking_mode="LOCKED_HAND").validate()
    pinch_tracker = HandTracker(pinch_cfg)
    h_pinch = _make_hand((0.50, 0.50), scale=0.20)
    h_pinch.landmarks[6] = [0.50, 0.35, -0.01]
    h_pinch.landmarks[8] = [0.45, 0.43, -0.01]
    h_pinch.landmarks[4] = [0.44, 0.43, -0.01]
    r_pinch = pinch_tracker.update([h_pinch], 1.0, 1.0)
    assert r_pinch.valid and r_pinch.reason == Reason.OK


def test_start_and_async_resume_transition_to_hover_and_standard_mode_clears_cap(tmp_path):
    import threading

    class DelayedFrameCap:
        def __init__(self, _idx):
            self.actual_width, self.actual_height, self.actual_fps = 160, 120, 30.0
            self.opened = False
            self.released = False
            self.error = None
            self.ready_ev = threading.Event()

        def start(self):
            def _open():
                time.sleep(0.15)
                self.opened = True
                self.ready_ev.set()
            threading.Thread(target=_open, daemon=True).start()
            return self

        def take(self):
            if not self.opened:
                return None
            return time.monotonic(), np.full((120, 160, 3), 128, dtype=np.uint8)

        def release(self):
            self.released = True

        def close(self, timeout=1.0):
            self.release()

    class Det:
        def detect(self, _frame, _ts):
            return [_make_hand((0.5, 0.5))]

        def reset_gate(self):
            return None

        def close(self):
            return None

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("StandardUser", tracking_mode="LOCKED_HAND", trigger_mode="space")
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        detector_factory=lambda _c: Det(),
        capture_factory=DelayedFrameCap,
        dataset_root=tmp_path / "ds",
    )
    rt.start()
    try:
        # 1) Start camera puts runtime immediately in HOVER (never stuck PAUSED)
        rt.command({"action": "start", "client": "c1"})
        assert rt.snapshot()["state"] == "HOVER"
        rt.command({"action": "stop", "client": "c1"})

        # 2) camera_start -> resume BEFORE camera_ready must unpause immediately to HOVER, then allow WRITING
        rt.command({"action": "camera_start", "client": "c1"})
        assert rt.snapshot()["state"] == "PAUSED"
        rt.command({"action": "resume", "client": "c1"})
        assert rt.snapshot()["state"] == "HOVER"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not (rt.snapshot()["camera_ready"] and rt.snapshot()["state"] == "HOVER"):
            time.sleep(0.01)
        assert rt.snapshot()["camera_ready"] is True
        rt.command({"action": "space", "client": "c1", "held": True})
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and rt.snapshot()["state"] != "WRITING":
            time.sleep(0.01)
        assert rt.snapshot()["state"] == "WRITING"

        # 3) Cap preset followed by standard hand mode must clear cap_mode completely
        rt.command({"action": "studio_settings", "client": "c1", "cap_color_preset": "green_cap"})
        assert rt.snapshot()["studio"]["cap_mode"] is True
        rt.command({"action": "studio_settings", "client": "c1", "tracking_mode": "ANYONE_HAND"})
        assert rt.snapshot()["studio"]["tracking_mode"] == "ANYONE_HAND"
        assert rt.snapshot()["studio"]["cap_mode"] is False
    finally:
        rt.close()


def test_highres_monotonic_fps_clamp_and_cpu_inference_not_stale(tmp_path):
    import threading
    from airwrite.tracker import highres_monotonic

    # 1) Back-to-back highres_monotonic calls on Windows must advance strictly (no 15.6ms zero-delta plateau)
    samples = [highres_monotonic() for _ in range(20)]
    assert all(samples[i] < samples[i + 1] for i in range(len(samples) - 1))

    # 2) Rapid burst packets + slow CPU detect() must clamp capture_fps <= 120 and keep valid hand as OK
    clock = FakeClock(100.000)
    det_started = threading.Event()
    reasons_seen: list[str] = []

    class BurstSlowCap:
        def __init__(self, _idx):
            self.actual_width, self.actual_height, self.actual_fps = 160, 120, 30.0
            self.opened = True
            self.released = False
            self.error = None
            self.idx = 0

        def start(self):
            return self

        def take(self):
            if self.released:
                return None
            if self.idx == 0:
                self.idx = 1
                return 100.000, np.full((120, 160, 3), 120, dtype=np.uint8)
            if self.idx == 1:
                self.idx = 2
                # 2 ms MSMF burst gap; frame arrives 50 ms behind wall clock at pickup
                clock.advance(0.002)
                return 100.002, np.full((120, 160, 3), 121, dtype=np.uint8)
            time.sleep(0.020)
            ts = clock.now
            clock.advance(0.030)
            return ts, np.full((120, 160, 3), 122, dtype=np.uint8)

        def release(self):
            self.released = True

        def close(self, timeout=1.0):
            self.release()

    class SlowCpuDet:
        def __init__(self):
            self.calls = 0

        def detect(self, _frame, _ts):
            self.calls += 1
            det_started.set()
            # 160 ms total age > 150 ms stale_ms (started 0-50 ms old, detect takes 110 ms)
            clock.advance(0.115)
            return [_make_hand((0.5, 0.5))]

        def reset_gate(self):
            return None

        def close(self):
            return None

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("CpuBurstUser", tracking_mode="ANYONE_HAND", trigger_mode="space")
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space", stale_ms=150.0),
        clock=clock,
        profile_library=lib,
        detector_factory=lambda _c: SlowCpuDet(),
        capture_factory=BurstSlowCap,
        dataset_root=tmp_path / "ds",
    )
    orig_obs = rt._observe_track

    def _spy_obs(track, **kwargs):
        reasons_seen.append(track.reason.value)
        return orig_obs(track, **kwargs)

    rt._observe_track = _spy_obs
    rt.start()
    try:
        rt.command({"action": "start", "client": "c1"})
        assert det_started.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = rt.snapshot()
            if snap["frame_count"] >= 3 and "OK" in reasons_seen:
                break
            time.sleep(0.01)
        snap = rt.snapshot()
        assert snap["capture_fps"] <= 120.5
        assert "OK" in reasons_seen
    finally:
        rt.close()


def test_collect_anchor_hold_tolerates_single_frame_blink(tmp_path):
    from core.dataset import RecorderPhase

    storage = DatasetStorage(tmp_path / "ds")
    storage.save_consent("w_blink", accepted=True, timestamp=100.0)
    clock = FakeClock(10.0)
    dcfg = DatasetConfig(trigger=TriggerType.HOLD_SPACE.value, anchor_hold_seconds=3.0, idle_timeout_s=0.4)
    rec = DatasetRecorder(
        storage,
        writer_id="w_blink",
        session_id="s_blink",
        plan=build_session_plan("PILOT", seed=1, config=dcfg),
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        async_save=False,
    )
    try:
        det = _make_hand((0.50, 0.50))
        ok_track = TrackResult(True, Reason.OK, (0.50, 0.50), 0.95, 10.0, clock.now)
        bad_track = TrackResult(False, Reason.STALE, None, 0.0, math.inf, clock.now)

        # Hold steady for 1.5s
        for _ in range(15):
            clock.advance(0.10)
            st = rec.observe_frame(replace(ok_track, timestamp=clock.now), det, space_held=False, measured_fps=30.0)
        assert st["phase"] == RecorderPhase.ANCHOR_HOLD.value
        assert st["anchor"]["hold_elapsed_s"] >= 1.3

        # 1 transient 80ms blink must NOT reset hold progress
        clock.advance(0.08)
        st = rec.observe_frame(replace(bad_track, timestamp=clock.now), None, space_held=False, measured_fps=30.0)
        assert st["anchor"]["hold_elapsed_s"] >= 1.3

        # Continue holding to complete 3.0s -> transitions to ANCHOR_CORNERS
        for _ in range(18):
            clock.advance(0.10)
            st = rec.observe_frame(replace(ok_track, timestamp=clock.now), det, space_held=False, measured_fps=30.0)
        assert st["phase"] == RecorderPhase.ANCHOR_CORNERS.value
    finally:
        rec.close()


def test_detection_payload_fields_cap_only_reason_and_edge_clamp(tmp_path):
    # 1) Borderline negative/over-1 tip coords within [-0.08, 1.08] must clamp cleanly instead of dropping
    cfg_t = Config(trigger_mode="space", tracking_mode="ANYONE_HAND").validate()
    tr = HandTracker(cfg_t)
    h_edge = _make_hand((0.08, 0.14), scale=0.12)
    h_edge.landmarks[8] = [-0.02, 0.01, -0.02]
    r_edge = tr.update([h_edge], 1.0, 1.0)
    assert r_edge.valid and r_edge.reason == Reason.OK
    assert 0.0 <= r_edge.point_xy[0] <= 1.0 and 0.0 <= r_edge.point_xy[1] <= 1.0

    # Genuinely far OOB remains rejected
    h_far = _make_hand((0.50, 0.50))
    h_far.landmarks[8] = [-0.20, 0.50, 0.0]
    r_far = HandTracker(cfg_t).update([h_far], 1.0, 1.0)
    assert not r_far.valid and r_far.reason == Reason.NO_HAND

    # 2) WebRuntime /api/state snapshot emits explicit detection fields, handedness, cursor object, and CAP_ONLY_ACTIVE
    class FastFrameCap:
        def __init__(self, _idx):
            self.actual_width, self.actual_height, self.actual_fps = 160, 120, 30.0
            self.opened, self.released, self.error = True, False, None

        def start(self):
            return self

        def take(self):
            if self.released:
                return None
            time.sleep(0.015)
            return time.monotonic(), np.full((120, 160, 3), 120, dtype=np.uint8)

        def release(self):
            self.released = True

        def close(self, timeout=1.0):
            self.release()

    class Det:
        def detect(self, _frame, _ts):
            return [_make_hand((0.50, 0.50), handedness="Left")]

        def reset_gate(self):
            return None

        def close(self):
            return None

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("BareHandUser", tracking_mode="LOCKED_HAND", trigger_mode="space")
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        detector_factory=lambda _c: Det(),
        capture_factory=FastFrameCap,
        dataset_root=tmp_path / "ds",
    )
    rt.start()
    try:
        rt.command({"action": "start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = rt.snapshot()
            if snap["camera_ready"] and snap["finger_detected"]:
                break
            time.sleep(0.01)
        snap = rt.snapshot()
        assert snap["state"] == "HOVER"
        assert snap["hand_detected"] is True
        assert snap["finger_detected"] is True
        assert snap["detected_finger_label"] == "Index (8)"
        assert snap["tracking_reason"] == "OK"
        assert isinstance(snap["cursor"], dict) and snap["cursor"]["valid"] is True
        assert snap["cursor"]["x"] is not None and snap["cursor"]["y"] is not None
        fo = snap["finger_overlay"]
        assert fo["valid"] is True and fo["handedness"] == "Left"
        assert fo["active_finger"] == "index" and len(fo["joints"]) == 20

        # Select Middle finger -> label updates immediately
        rt.command({"action": "studio_settings", "client": "c1", "pen_finger": "middle", "track_selected_finger": True})
        assert rt.snapshot()["detected_finger_label"] == "Middle (12)"

        # Switch to COLOR_CAP_FINGER + CAP_ONLY -> surfaces explicit CAP_ONLY_ACTIVE reason
        rt.command({
            "action": "studio_settings",
            "client": "c1",
            "tracking_mode": "COLOR_CAP_FINGER",
            "cap_assist_strategy": "CAP_ONLY",
            "cap_color_preset": "green_cap",
        })
        cap_snap = rt.snapshot()
        assert cap_snap["tracking_reason"] == "CAP_ONLY_ACTIVE"
        assert cap_snap["tracking_status"] == "CAP_ONLY_ACTIVE"
    finally:
        rt.close()
