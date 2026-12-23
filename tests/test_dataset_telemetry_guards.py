"""Regression tests for FPS overflow guards, card outlier filtering, and active-ink visibility."""
from __future__ import annotations

from dataclasses import asdict
import math
import numpy as np

from airwrite.config import Config
from airwrite.tracker import Detection, Reason, TrackResult
from core.dataset.card import compute_dataset_card
from core.dataset.config import DatasetConfig
from core.dataset.protocol import build_session_plan
from core.dataset.recorder import DatasetRecorder
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSession,
    DatasetSessionMetadata,
    MAX_VALID_FPS,
    PenStateLabel,
    PenStateQuality,
)
from core.dataset.storage import DatasetStorage


def _make_det(x: float = 0.5, y: float = 0.5) -> Detection:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [x, y + 0.14, 0.0]
    lm[5] = [x - 0.02, y, 0.0]
    lm[9] = [x, y, 0.0]
    lm[13] = [x + 0.03, y, 0.0]
    lm[17] = [x + 0.06, y, 0.0]
    lm[6] = [x, y - 0.09, 0.0]
    lm[7] = [x, y - 0.11, 0.0]
    lm[8] = [x, y - 0.13, 0.0]
    lm[4] = [x - 0.12, y + 0.04, 0.0]
    return Detection(landmarks=lm, confidence=0.95, handedness="Right")


def test_recorder_fps_guards_duplicate_and_float_epsilon_dt(tmp_path):
    dcfg = DatasetConfig(min_fps_gate=15.0, min_visible_hand_pct=90.0, idle_timeout_s=0.3)
    storage = DatasetStorage(data_root=tmp_path / "ds", config=dcfg)
    storage.save_consent("w_fps", accepted=True, timestamp=1.0)
    t_box = {"now": 10.0}
    rec = DatasetRecorder(
        storage,
        writer_id="w_fps",
        session_id="s_fps",
        plan=build_session_plan("PILOT", seed=1, config=dcfg),
        config=dcfg,
        clock=lambda: t_box["now"],
        wall_clock=lambda: t_box["now"],
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    det = _make_det()
    # Normal frame, duplicate timestamp (dt=0.0), float epsilon (2.22e-16), and absurd external measured_fps
    timestamps = [10.0, 10.0, 10.0 + 2.22e-16, 10.033, 10.066, 10.099]
    bad_ext = [None, None, None, float(2**52), float("inf"), float("nan")]
    for i, (ts, ext_fps) in enumerate(zip(timestamps, bad_ext)):
        t_box["now"] = ts
        tr = TrackResult(True, Reason.OK, (0.5 + 0.01 * i, 0.5), 0.14, 1.0, ts)
        rec.observe_frame(tr, det, space_held=True, frame_age_ms=2.0, measured_fps=ext_fps)

    assert len(rec._measured_fps) == len(timestamps)
    for val in rec._measured_fps:
        assert math.isfinite(val)
        assert 0.0 < val <= MAX_VALID_FPS


def test_dataset_card_ignores_legacy_fps_outliers(tmp_path):
    dcfg = DatasetConfig()
    storage = DatasetStorage(data_root=tmp_path / "ds", config=dcfg)
    consent = ConsentMetadata(version="1.0", timestamp=1.0, writer_id="w_card")
    storage.save_consent("w_card", accepted=True, timestamp=1.0)

    n = 6
    t = np.linspace(0.0, 0.2, n, dtype=np.float64)
    fps = np.array([30.0, float(2**52), 25.0, float("inf"), 0.0, 28.0], dtype=np.float32)
    lm = np.zeros((n, 21, 3), dtype=np.float32)
    meta = DatasetSessionMetadata(
        writer_id="w_card",
        session_id="s_legacy_fps",
        protocol_id="PILOT",
        hand="Right",
        mirror_state=True,
        trigger_type="HOLD_SPACE",
        pen_state_quality=PenStateQuality.EXACT.value,
        distance_tag="normal",
        lighting_tag="normal",
        consent=consent,
        camera_fingerprint=CameraFingerprint(device_name="Synthetic", actual_width=640, actual_height=480, actual_fps=30.0),
        software_version="test",
        config_hash="0" * 64,
        data_origin=DataOrigin.SYNTHETIC.value,
        filter_config=asdict(Config()),
    )
    sess = DatasetSession(
        metadata=meta,
        t=t,
        frame_age_ms=np.zeros(n, dtype=np.float32),
        measured_fps=fps,
        seconds_since_rest=t.astype(np.float32),
        landmarks_raw=lm,
        handedness=np.array(["Right"] * n),
        confidence=np.ones(n, dtype=np.float32),
        tracking_valid=np.ones(n, dtype=bool),
        invalid_reason=np.array(["OK"] * n),
        trigger_signal=np.ones(n, dtype=np.float32),
        pen_state=np.array([PenStateLabel.INK.value] * n),
    )
    storage.save_session(sess)

    card = compute_dataset_card(data_root=tmp_path / "ds", config=dcfg)
    assert card["measured_fps"]["max"] <= MAX_VALID_FPS
    assert card["measured_fps"]["max"] == 30.0
    assert card["measured_fps"]["count"] == 3
    assert card["fps_outliers_ignored"] == 3


def test_active_ink_visibility_ignores_preroll_and_trailing_idle_drop(tmp_path):
    dcfg = DatasetConfig(min_fps_gate=15.0, min_visible_hand_pct=90.0, idle_timeout_s=0.3, pre_roll_s=0.25)
    storage = DatasetStorage(data_root=tmp_path / "ds", config=dcfg)
    storage.save_consent("w_vis", accepted=True, timestamp=1.0)
    t_box = {"now": 10.0}
    rec = DatasetRecorder(
        storage,
        writer_id="w_vis",
        session_id="s_vis",
        plan=build_session_plan("PILOT", seed=2, config=dcfg),
        config=dcfg,
        clock=lambda: t_box["now"],
        wall_clock=lambda: t_box["now"],
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    dt = 1.0 / 30.0
    det = _make_det()
    # Pre-roll with hand absent
    for _ in range(4):
        t_box["now"] += dt
        rec.observe_frame(TrackResult(False, Reason.NO_HAND, None, 0.0, math.inf, t_box["now"]), None, space_held=False, measured_fps=30.0)
    # Clean 100%-tracked INK stroke
    for i in range(10):
        t_box["now"] += dt
        rec.observe_frame(TrackResult(True, Reason.OK, (0.4 + 0.02 * i, 0.5), 0.14, 1.0, t_box["now"]), det, space_held=True, measured_fps=30.0)
    # Trailing idle after Space release where user drops hand
    st = None
    for _ in range(12):
        t_box["now"] += dt
        st = rec.observe_frame(TrackResult(False, Reason.NO_HAND, None, 0.0, math.inf, t_box["now"]), None, space_held=False, measured_fps=30.0)
    rec.flush()
    loaded = storage.load_session("w_vis", "s_vis")
    assert len(loaded.samples) == 1
    assert loaded.samples[0].visible_hand_pct == 100.0
    assert loaded.samples[0].visibility_flag is False
    assert loaded.samples[0].fps_flag is False
    assert st["phase"] == "PROMPT_READY"
