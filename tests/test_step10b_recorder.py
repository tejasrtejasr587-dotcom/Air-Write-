"""Gate tests for Step 10B: Protocol, Wordlist Coverage, Recorder, Quality Flags, Resume & Non-Blocking IO.

Uses synthetic landmark streams, FakeClock, FakeCapture, and tmp_path only (no real camera).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.session import InkSession
from airwrite.tracker import Detection, HandTracker, Reason, TrackResult
from airwrite.vector_canvas import VectorCanvas
from airwrite.web import WebRuntime, make_server
from core.dataset import (
    DEFAULT_ANCHOR_CORNERS,
    DataOrigin,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    EventType,
    FORBIDDEN_MEDIA_EXTENSIONS,
    LabelType,
    PenStateQuality,
    RecorderPhase,
    TriggerType,
    build_session_plan,
    compute_word_list_coverage,
    load_word_list,
    step9d_drills_available,
)
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


class FakeCapture:
    def __init__(self, clock: FakeClock, width: int = 640, height: int = 480, fps: float = 30.0):
        self.clock = clock
        self.actual_width = width
        self.actual_height = height
        self.actual_fps = fps
        self.opened = False
        self.released = False
        self.error = None
        self.error_code = None
        self._frames = []
        self._lock = threading.Lock()
        self.stop_event = threading.Event()

    def start(self):
        self.opened = True
        return self

    def push_frame(self, frame=None):
        with self._lock:
            f = frame if frame is not None else np.full((self.actual_height, self.actual_width, 3), 120, dtype=np.uint8)
            self._frames.append((self.clock(), f))

    def take(self):
        with self._lock:
            return self._frames.pop(0) if self._frames else None

    def release(self):
        self.released = True

    def close(self, timeout: float = 1.0):
        self.stop_event.set()
        self.release()


def _synthetic_detection(x: float, y: float, pinch_ratio: float = 0.70) -> Detection:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [0.50, 0.65, 0.0]
    lm[9] = [0.50, 0.45, 0.0]  # scale = 0.20
    lm[5] = [0.44, 0.47, 0.0]
    lm[6] = [float(x), float(y) + 0.05, -0.01]
    lm[8] = [float(x), float(y), -0.02]
    lm[4] = [float(x) - float(pinch_ratio) * 0.20, float(y), -0.02]
    lm[12] = [0.52, 0.25, 0.0]
    lm[16] = [0.56, 0.28, 0.0]
    lm[20] = [0.60, 0.33, 0.0]
    wl = lm * 0.1 - 0.05
    return Detection(landmarks=lm, confidence=0.95, handedness="Right", world_landmarks=wl)


def _feed_step(
    recorder: DatasetRecorder,
    clock: FakeClock,
    dt: float,
    x: float,
    y: float,
    *,
    valid: bool = True,
    space_held: bool = False,
    pinch_ratio: float = 0.70,
):
    now = clock.advance(dt)
    det = _synthetic_detection(x, y, pinch_ratio=pinch_ratio) if valid else None
    track = TrackResult(
        valid=valid,
        reason=Reason.OK if valid else Reason.NO_HAND,
        point_xy=(x, y) if valid else None,
        palm_scale=0.20 if valid else 0.0,
        pinch_ratio=pinch_ratio if valid else math.inf,
        timestamp=now,
    )
    return recorder.observe_frame(
        track,
        det,
        space_held=space_held,
        frame_age_ms=4.0,
        measured_fps=1.0 / dt if dt > 0 else 30.0,
    )


def _record_clean_sample_hold_space(
    recorder: DatasetRecorder,
    clock: FakeClock,
    *,
    fps: float = 30.0,
    stroke_frames: int = 12,
    invalid_frames: int = 0,
):
    dt = 1.0 / fps
    for i in range(stroke_frames):
        is_val = i >= invalid_frames
        _feed_step(
            recorder,
            clock,
            dt,
            0.35 + 0.30 * (i / max(1, stroke_frames)),
            0.50,
            valid=is_val,
            space_held=True,
        )
    # Key up + idle timeout (> 1.5s default)
    _feed_step(recorder, clock, dt, 0.65, 0.50, valid=True, space_held=False)
    idle_steps = max(1, int(math.ceil(recorder.config.idle_timeout_s / dt)) + 1)
    for _ in range(idle_steps):
        st = _feed_step(recorder, clock, dt, 0.65, 0.50, valid=True, space_held=False)
    return st


def test_protocol_seeded_determinism_counterbalance_and_counts():
    # Step 9D explicit availability check
    assert step9d_drills_available() is False

    pilot_a = build_session_plan("PILOT", seed=17, session_index=0)
    pilot_b = build_session_plan("PILOT", seed=17, session_index=0)
    pilot_diff = build_session_plan("PILOT", seed=18, session_index=0)
    assert [p.prompt_id for p in pilot_a.prompts] == [p.prompt_id for p in pilot_b.prompts]
    assert [p.target_text for p in pilot_a.prompts] != [p.target_text for p in pilot_diff.prompts]

    # Counterbalance check: no adjacent identical prompt target in letter stream
    for p1, p2 in zip(pilot_a.prompts, pilot_a.prompts[1:]):
        if p1.label_type == LabelType.LETTER.value and p2.label_type == LabelType.LETTER.value:
            assert p1.target_text != p2.target_text

    # Exact counts in PILOT: T1 a-z x5, 40 lifted words x1, T6 (3 distances x 2 speeds + word-gap)
    t1_letters = [p for p in pilot_a.prompts if p.task_id == "T1"]
    assert len(t1_letters) == 26 * 5
    for ch in "abcdefghijklmnopqrstuvwxyz":
        assert sum(1 for p in t1_letters if p.target_text == ch) == 5

    pilot_words = [p for p in pilot_a.prompts if p.label_type == LabelType.WORD.value]
    assert len(pilot_words) == 40
    assert all(p.style == "lifted" for p in pilot_words)

    t6_pilot = [p for p in pilot_a.prompts if p.task_id == "T6"]
    d2d = [p for p in t6_pilot if p.drill_kind == "dot_to_dot"]
    wgap = [p for p in t6_pilot if p.drill_kind == "word_gap"]
    assert len(d2d) == 6  # 3 distances x 2 speeds
    assert len(wgap) >= 4
    assert {p.speed_tag for p in d2d} == {"slow", "fast"}
    assert {p.size_tag for p in d2d} == {"small", "normal", "large"}

    # CORE counts + growing word coverage across sessions
    core0 = build_session_plan("CORE", seed=5, session_index=0)
    core1 = build_session_plan("CORE", seed=5, session_index=1)
    assert sum(1 for p in core0.prompts if p.task_id == "T1") == 26 * 3
    assert sum(1 for p in core0.prompts if p.task_id == "T2_digits") == 10 * 2
    assert sum(1 for p in core0.prompts if p.task_id == "T2_upper") == 26 * 2
    assert len([p for p in core0.prompts if p.task_id == "T2_punct"]) >= 20
    t3_words = {p.target_text for p in core0.prompts if p.task_id == "T3"}
    t4_words = {p.target_text for p in core0.prompts if p.task_id == "T4"}
    assert len(t3_words) == 40 and len(t4_words) == 40
    assert t3_words.isdisjoint(t4_words)
    assert sum(1 for p in core0.prompts if p.task_id == "T5") == 5
    assert sum(1 for p in core0.prompts if p.task_id == "T6") == len(t6_pilot)

    # Multi-session seeded word set differs so coverage grows across sessions
    words0 = set(core0.words_used)
    words1 = set(core1.words_used)
    assert words0 != words1
    assert len(words0 | words1) > len(words0)


def test_word_list_coverage_report_matches_fixture():
    bundle = load_word_list()
    assert bundle.license == "not verified"
    assert len(bundle.words) >= 200
    full_cov = compute_word_list_coverage(bundle.words, license_status=bundle.license)
    assert full_cov["license"] == "not verified"
    assert full_cov["letters_covered_count"] == 26
    assert full_cov["common_bigrams_missing"] == []

    # Controlled fixture verified against manual counts
    fixture = ["it", "joy", "tall", "book", "quick", "the"]
    cov = compute_word_list_coverage(fixture, common_bigrams=("th", "he", "it", "ll", "zz"))
    assert cov["total_words"] == 6
    assert cov["i_words_count"] == 2  # it, quick
    assert cov["j_words_count"] == 1  # joy
    assert cov["t_words_count"] == 3  # it, tall, the
    assert cov["i_j_t_words_count"] == 5
    assert cov["double_letter_words_count"] == 2  # tall, book
    assert cov["double_pair_counts"] == {"ll": 1, "oo": 1}
    assert cov["descender_words_count"] == 2  # joy (j, y), quick (q)
    assert cov["descender_letter_counts"] == {"j": 1, "q": 1, "y": 1}
    assert cov["common_bigrams_covered_count"] == 4
    assert cov["common_bigrams_missing"] == ["zz"]


def test_calibration_anchor_hold_space_and_pinch_modes(tmp_path):
    storage = DatasetStorage(tmp_path / "ds")
    storage.save_consent("w_rec", accepted=True, timestamp=500.0)
    clock = FakeClock(10.0)
    dcfg = DatasetConfig(trigger=TriggerType.HOLD_SPACE.value, anchor_hold_seconds=3.0, idle_timeout_s=0.5)
    plan = build_session_plan("PILOT", seed=1, config=dcfg)
    rec = DatasetRecorder(
        storage,
        writer_id="w_rec",
        session_id="s_anc",
        plan=plan,
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    assert rec.state()["countdown_enabled"] is False
    assert rec.state()["phase"] == RecorderPhase.ANCHOR_HOLD.value

    # 3s steady hold (0.25s step x 14 frames = 3.25s steady)
    for _ in range(14):
        st = _feed_step(rec, clock, 0.25, 0.50, 0.50, valid=True, space_held=False)
    assert st["phase"] == RecorderPhase.ANCHOR_CORNERS.value

    # 4 corner touches sequentially
    for idx, (cx, cy) in enumerate(DEFAULT_ANCHOR_CORNERS):
        st = _feed_step(rec, clock, 0.1, cx, cy, valid=True, space_held=False)
        assert st["anchor"]["corner_index"] == (idx + 1 if idx < 3 else 4)

    assert st["phase"] == RecorderPhase.PROMPT_READY.value
    assert st["anchor"]["done"] is True
    rec.flush()
    loaded = storage.load_session("w_rec", "s_anc")
    assert loaded.metadata.calibration_anchor_id == "anc_s_anc"
    assert loaded.calibration_anchor is not None
    assert len(loaded.calibration_anchor.corner_frames) == 4
    assert loaded.world_landmarks is not None
    rec.close()

    # PINCH mode: ready cue auto-start + DERIVED pen state from existing PenController
    p_cfg = DatasetConfig(trigger=TriggerType.PINCH.value, idle_timeout_s=0.3)
    p_rec = DatasetRecorder(
        storage,
        writer_id="w_rec",
        session_id="s_pinch",
        plan=build_session_plan("PILOT", seed=2, config=p_cfg),
        config=p_cfg,
        clock=FakeClock(200.0),
        wall_clock=FakeClock(200.0),
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    p_clock = p_rec.clock
    assert p_rec.state()["pen_state_quality"] == PenStateQuality.DERIVED.value
    assert "auto-start" in p_rec.state()["ready_cue"].lower()

    # First valid frame with open pinch auto-starts recording, clears require_fresh_trigger
    st = _feed_step(p_rec, p_clock, 0.033, 0.5, 0.5, valid=True, pinch_ratio=0.70)
    assert st["phase"] == RecorderPhase.RECORDING.value
    # Pinch down -> controller derives INK
    for _ in range(8):
        _feed_step(p_rec, p_clock, 0.033, 0.52, 0.50, valid=True, pinch_ratio=0.18)
    # Release pinch + idle timeout -> finalizes sample cleanly
    for _ in range(15):
        st = _feed_step(p_rec, p_clock, 0.033, 0.52, 0.50, valid=True, pinch_ratio=0.70)
    assert st["saved_samples"] == 1
    p_rec.flush()
    sess_p = storage.load_session("w_rec", "s_pinch")
    assert sess_p.metadata.pen_state_quality == PenStateQuality.DERIVED.value
    assert np.all(sess_p.pen_state[1:9] == "INK")
    assert sess_p.trigger_signal[1] == pytest.approx(0.18, abs=1e-4)
    p_rec.close()


def test_redo_discard_and_quality_flags_never_silently_dropped(tmp_path):
    storage = DatasetStorage(tmp_path / "ds")
    storage.save_consent("w_qf", accepted=True, timestamp=100.0)
    clock = FakeClock(10.0)
    dcfg = DatasetConfig(min_fps_gate=15.0, min_visible_hand_pct=90.0, idle_timeout_s=0.3)
    rec = DatasetRecorder(
        storage,
        writer_id="w_qf",
        session_id="s_qf",
        plan=build_session_plan("PILOT", seed=3, config=dcfg),
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )

    # 1. Low FPS sample (~10 FPS < 15): flagged and offers redo, NOT dropped
    st = _record_clean_sample_hold_space(rec, clock, fps=10.0, stroke_frames=6, invalid_frames=0)
    assert st["phase"] == RecorderPhase.REVIEW_FLAGGED.value
    assert "LOW_FPS" in st["flagged_review"]["reasons"]
    assert st["flagged_review"]["offer_redo"] is True
    assert st["saved_samples"] == 1 and st["prompt_index"] == 0

    # User triggers Redo -> prior attempt kept with discarded=True, REDO event logged, same prompt stays active
    st = rec.redo_sample()
    assert st["phase"] == RecorderPhase.PROMPT_READY.value
    assert st["prompt_index"] == 0

    # 2. Low visibility sample (3 invalid out of 8 down frames -> < 90%): flagged & retained
    dt = 1.0 / 30.0
    for i in range(8):
        _feed_step(rec, clock, dt, 0.4 + 0.02 * i, 0.5, valid=(i >= 3), space_held=True)
    for _ in range(12):
        st = _feed_step(rec, clock, dt, 0.56, 0.5, valid=True, space_held=False)
    assert st["phase"] == RecorderPhase.REVIEW_FLAGGED.value
    assert "LOW_VISIBILITY" in st["flagged_review"]["reasons"]
    assert st["flagged_samples"] == 2

    # User keeps flagged sample via confirm -> confirmed and advances to prompt 1
    st = rec.confirm_sample()
    assert st["phase"] == RecorderPhase.PROMPT_READY.value
    assert st["prompt_index"] == 1

    # 3. Record good sample on prompt 1 -> confirmed automatically
    st = _record_clean_sample_hold_space(rec, clock, fps=30.0, stroke_frames=10, invalid_frames=0)
    assert st["prompt_index"] == 2

    # 4. Discard during recording of prompt 2
    _feed_step(rec, clock, dt, 0.45, 0.5, valid=True, space_held=True)
    st = rec.discard_sample()
    assert st["prompt_index"] == 3
    rec.flush()

    loaded = storage.load_session("w_qf", "s_qf")
    assert len(loaded.samples) == 4
    assert loaded.samples[0].fps_flag is True and loaded.samples[0].discarded is True
    assert loaded.samples[1].visibility_flag is True and loaded.samples[1].confirmed is True
    assert loaded.samples[2].fps_flag is False and loaded.samples[2].visibility_flag is False and loaded.samples[2].confirmed is True
    assert loaded.samples[3].discarded is True
    ev_types = [e.event_type for e in loaded.events]
    assert EventType.REDO.value in ev_types and EventType.DISCARD.value in ev_types
    rec.close()


def test_resume_after_simulated_restart_keeps_samples(tmp_path):
    storage = DatasetStorage(tmp_path / "ds")
    storage.save_consent("w_res", accepted=True, timestamp=100.0)
    clock1 = FakeClock(500.0)
    dcfg = DatasetConfig(idle_timeout_s=0.3, anchor_hold_seconds=0.5)
    plan = build_session_plan("PILOT", seed=9, config=dcfg)

    rec1 = DatasetRecorder(
        storage,
        writer_id="w_res",
        session_id="s_res",
        plan=plan,
        config=dcfg,
        clock=clock1,
        wall_clock=clock1,
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=True,
    )
    _record_clean_sample_hold_space(rec1, clock1, fps=30.0, stroke_frames=10)
    _record_clean_sample_hold_space(rec1, clock1, fps=30.0, stroke_frames=10)
    rec1.close()  # Simulate graceful kill/stop after 2 saved samples

    # Simulate process restart with brand-new clock starting at 0.0 (< 500.0)
    clock2 = FakeClock(0.0)
    rec2 = DatasetRecorder.resume(storage, "w_res", "s_res", clock=clock2, wall_clock=clock2, async_save=False)
    assert rec2.state()["prompt_index"] == 2
    assert rec2.state()["saved_samples"] == 2
    assert rec2.current_prompt.prompt_id == plan.prompts[2].prompt_id

    _record_clean_sample_hold_space(rec2, clock2, fps=30.0, stroke_frames=10)
    rec2.flush()

    loaded = storage.load_session("w_res", "s_res")
    assert len(loaded.samples) == 3
    assert [s.prompt_id for s in loaded.samples] == [p.prompt_id for p in plan.prompts[:3]]
    assert np.all(np.diff(loaded.t) > 0)
    rec2.close()


def test_seconds_since_rest_resets_after_rest(tmp_path):
    storage = DatasetStorage(tmp_path / "ds")
    storage.save_consent("w_rest", accepted=True, timestamp=100.0)
    clock = FakeClock(10.0)
    dcfg = DatasetConfig(block_length_s=2.0, rest_s=1.0, idle_timeout_s=0.3)
    rec = DatasetRecorder(
        storage,
        writer_id="w_rest",
        session_id="s_rest",
        plan=build_session_plan("PILOT", seed=4, config=dcfg),
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )

    # Record > 2.0s inside Block 0 -> triggers break reminder & enters REST after sample
    st = _record_clean_sample_hold_space(rec, clock, fps=15.0, stroke_frames=35)
    assert st["phase"] == RecorderPhase.REST.value
    assert st["block_id"] == 0
    assert st["seconds_since_rest"] >= 2.0
    assert st["rest_remaining_s"] > 0.0

    # Advance through rest duration -> REST finishes automatically, block 1 begins, seconds_since_rest resets to 0.0
    for _ in range(12):
        st = _feed_step(rec, clock, 0.1, 0.5, 0.5, valid=True, space_held=False)
    assert st["phase"] == RecorderPhase.PROMPT_READY.value
    assert st["block_id"] == 1
    assert st["seconds_since_rest"] < 0.3

    rec.flush()
    loaded = storage.load_session("w_rest", "s_rest")
    ev_types = [e.event_type for e in loaded.events]
    assert EventType.REST_START.value in ev_types and EventType.REST_END.value in ev_types
    rest_end_ev = next(e for e in loaded.events if e.event_type == EventType.REST_END.value)
    idx_reset = rest_end_ev.frame_idx
    assert loaded.seconds_since_rest[idx_reset - 1] >= 2.0
    assert loaded.seconds_since_rest[idx_reset] == pytest.approx(0.0, abs=1e-5)
    rec.close()


def test_collect_mode_blocked_without_consent_or_live_camera(tmp_path):
    clock = FakeClock(100.0)
    cap = FakeCapture(clock)
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("CollectUser")
    folder = lib.folder(entry["id"])
    prof = ProfileStorage(folder / PROFILE_FILENAME).load()
    prof = replace(prof, short_calibration={
        "passed": True,
        "timestamp": 100.0,
        "level": "BASIC",
        "steps_completed": ["ACQUIRE", "HOLD", "REACH"],
        "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "mode": "HAND"},
    })
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)

    class EmptyDetector:
        def detect(self, frame, ts):
            return []
        def close(self):
            pass

    ds_root = tmp_path / "ds"
    runtime = WebRuntime(
        Config(dataset_data_root=str(ds_root)),
        clock=clock,
        wall_clock=clock,
        detector_factory=lambda _c: EmptyDetector(),
        capture_factory=lambda _idx: cap,
        profile_library=lib,
        dataset_root=ds_root,
    )
    runtime.start()
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"

    def _post(action, extra=None):
        payload = {"action": action, "client": "c1", **(extra or {})}
        req = Request(
            f"{url}/api/command",
            data=json.dumps(payload).encode("utf-8"),
            headers={"X-Airwrite": "1", "Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=3) as res:
                return res.status, json.load(res)
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        # 1. Calibrated READY, missing consent -> HTTP 403 CONSENT_REQUIRED
        st, body = _post("collect_start", {"protocol_id": "PILOT"})
        assert st == 403 and body["code"] == "CONSENT_REQUIRED"

        # 2. Accept consent, camera still OFF -> HTTP 400 CAMERA_NOT_LIVE
        st, body = _post("dataset_consent_accept", {"accepted": True})
        assert st == 200
        st, body = _post("collect_start", {"protocol_id": "PILOT"})
        assert st == 400 and body["code"] == "CAMERA_NOT_LIVE"

        # 3. Start camera + push frame -> Collect Data starts (HTTP 200)
        st, _ = _post("start")
        assert st == 200
        cap.push_frame()
        for _ in range(40):
            with urlopen(f"{url}/api/state?client=c1", timeout=3) as res:
                state = json.load(res)
            if state["camera_ready"]:
                break
            time.sleep(0.03)
        assert state["camera_ready"] is True

        st, body = _post("collect_start", {"protocol_id": "PILOT", "seed": 7})
        assert st == 200 and body["ok"] is True
        with urlopen(f"{url}/api/state?client=c1", timeout=3) as res:
            state_active = json.load(res)
        assert state_active["collect"]["active"] is True
        assert state_active["collect"]["protocol_id"] == "PILOT"

        st, _ = _post("collect_exit")
        assert st == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_tracking_and_rendering_never_block_on_dataset_and_no_frames_written(tmp_path):
    """Compare baseline tracking+canvas payload latency vs active DatasetRecorder + async storage saves."""
    app_cfg = Config(trigger_mode="space")
    clock_base = FakeClock(10.0)
    tracker_b = HandTracker(app_cfg)
    sess_b = InkSession(app_cfg, VectorCanvas(app_cfg, clock_base))
    dt = 1.0 / 30.0

    # Warm-up 5 frames, then measure 120 baseline frames
    baseline_times_ms = []
    for i in range(125):
        now = clock_base.advance(dt)
        det = _synthetic_detection(0.3 + 0.4 * ((i % 20) / 20.0), 0.5)
        t0 = time.perf_counter()
        tr = tracker_b.update([det], now, now + 0.002)
        sess_b.update(tr, space_held=(i % 15 < 10))
        _ = sess_b.canvas.payload()
        ms = (time.perf_counter() - t0) * 1000.0
        if i >= 5:
            baseline_times_ms.append(ms)
    baseline_max_ms = max(baseline_times_ms)

    # Active dataset collection with repeated async saves
    ds_root = tmp_path / "ds_perf"
    storage = DatasetStorage(ds_root)
    storage.save_consent("w_perf", accepted=True, timestamp=100.0)
    clock_c = FakeClock(10.0)
    dcfg = DatasetConfig(idle_timeout_s=0.25)
    recorder = DatasetRecorder(
        storage,
        writer_id="w_perf",
        session_id="s_perf",
        plan=build_session_plan("PILOT", seed=1, config=dcfg),
        config=dcfg,
        app_config=app_cfg,
        clock=clock_c,
        wall_clock=clock_c,
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=True,
    )
    tracker_c = HandTracker(app_cfg)
    sess_c = InkSession(app_cfg, VectorCanvas(app_cfg, clock_c, practice=True))
    sess_c.resume()

    collect_times_ms = []
    for i in range(125):
        now = clock_c.advance(dt)
        det = _synthetic_detection(0.3 + 0.4 * ((i % 20) / 20.0), 0.5)
        down = (i % 20) < 10
        t0 = time.perf_counter()
        tr = tracker_c.update([det], now, now + 0.002)
        sess_c.update(tr, space_held=down)
        recorder.observe_frame(tr, tracker_c.last_detection, space_held=down, frame_age_ms=2.0, measured_fps=30.0)
        _ = sess_c.canvas.payload()
        ms = (time.perf_counter() - t0) * 1000.0
        if i >= 5:
            collect_times_ms.append(ms)
    recorder.close()

    collect_max_ms = max(collect_times_ms)
    # Tracking+render max frame gap must stay bounded near baseline (no blocking NPZ/JSON I/O on frame loop)
    assert collect_max_ms <= max(baseline_max_ms * 10.0, 20.0), (
        f"collect_max_ms={collect_max_ms:.3f}ms exceeded bound vs baseline_max_ms={baseline_max_ms:.3f}ms"
    )
    # Confirm multiple samples persisted without frames/images/videos
    loaded = storage.load_session("w_perf", "s_perf")
    assert len(loaded.samples) >= 2
    media_files = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS]
    assert media_files == []
