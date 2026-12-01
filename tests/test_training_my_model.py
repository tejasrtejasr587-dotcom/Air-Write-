"""Tests for Phase 3 'Train My Model': cleaner, dual-stream combined model, coach & HTTP studio."""
from __future__ import annotations

import json
import math
from pathlib import Path
import urllib.request

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Detection, HandTracker, Reason, TrackResult
from airwrite.web import WebRuntime, make_server
from core.dataset import (
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    DualStreamLetterModel,
    ModelCheckpointStore,
    TrainingStudioManager,
    TriggerType,
    build_session_plan,
    clean_strokes,
    cleaner_config_for_strength,
    extract_ink_features,
    extract_kinematic_sequence,
    generate_coach_questions,
    train_and_evaluate_writer_model,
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


def _det(tip_x: float, tip_y: float, scale: float = 0.20) -> Detection:
    pts = []
    for i in range(21):
        if i == 0:
            pts.append((tip_x, tip_y + scale, 0.0))
        elif i == 5:
            pts.append((tip_x - scale * 0.25, tip_y + scale * 0.4, 0.0))
        elif i == 17:
            pts.append((tip_x + scale * 0.25, tip_y + scale * 0.4, 0.0))
        elif i == 8:
            pts.append((tip_x, tip_y, 0.0))
        elif i == 7:
            pts.append((tip_x, tip_y + scale * 0.12, 0.0))
        elif i == 6:
            pts.append((tip_x, tip_y + scale * 0.24, 0.0))
        else:
            pts.append((tip_x - 0.02 + 0.002 * i, tip_y + scale * 0.35, 0.0))
    return Detection(landmarks=tuple(pts), confidence=0.96, handedness="Right", world_landmarks=None)


def _record_circle_direction_sample(
    recorder: DatasetRecorder,
    clock: FakeClock,
    *,
    clockwise: bool,
    cx: float = 0.50,
    cy: float = 0.50,
    r: float = 0.12,
    n_pts: int = 24,
    cap_only: bool = False,
) -> None:
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    if not clockwise:
        angles = angles[::-1]
    for a in angles:
        t = clock.advance(1.0 / 30.0)
        x = cx + r * math.cos(float(a))
        y = cy + r * math.sin(float(a))
        tr = TrackResult(
            True,
            Reason.OK,
            (x, y),
            0.20,
            math.inf,
            t,
            tracking_mode="COLOR_CAP_FINGER" if cap_only else "LOCKED_HAND",
            tracking_source="CAP_ONLY" if cap_only else "MEDIAPIPE",
            cap_xy=(x, y) if cap_only else None,
            cap_conf=0.90 if cap_only else 0.0,
        )
        det = None if cap_only else _det(x, y)
        recorder.observe_frame(
            tr,
            det,
            space_held=True,
            raw_2d_xy=(x * 960.0, y * 640.0),
            display_2d_xy=(x * 960.0, y * 640.0),
        )
    recorder.observe_frame(TrackResult(True, Reason.OK, (cx + r, cy), 0.20, math.inf, clock.advance(0.03)), None, space_held=False)
    recorder.observe_frame(TrackResult(True, Reason.OK, (cx + r, cy), 0.20, math.inf, clock.advance(0.20)), None, space_held=False)


def test_stroke_cleaner_spike_hook_blip_and_diacritic_corner_protection():
    # 1) Isolated teleport spike + exit retraction hook + raw_strokes immutability
    raw = [[[100.0, 100.0], [120.0, 102.0], [450.0, 480.0], [140.0, 104.0], [160.0, 106.0], [180.0, 108.0]]]
    ts = [[0.0, 0.03, 0.06, 0.09, 0.12, 0.15]]
    raw_copy = json.loads(json.dumps(raw))
    res = clean_strokes(raw, timestamps=ts, config=cleaner_config_for_strength("balanced"))
    assert raw == raw_copy  # raw_strokes NEVER mutated
    assert res["raw_strokes"] == raw_copy
    assert len(res["cleaned_strokes"]) == 1
    assert [450.0, 480.0] not in res["cleaned_strokes"][0]
    assert any(seg.get("reason") == "SPIKE" for seg in res["removed_segments"])

    # 2) 'off' preset preserves everything identically
    off_res = clean_strokes(raw, timestamps=ts, config=cleaner_config_for_strength("off"))
    assert off_res["cleaned_strokes"] == raw_copy
    assert off_res["removed_segments"] == []

    # 3) Sharp M / Z corners (>= 60 deg) remain sharp without rounding away vertices
    sharp_z = [[[100.0, 100.0], [200.0, 100.0], [100.0, 220.0], [200.0, 220.0]]]
    z_clean = clean_strokes(sharp_z, config=cleaner_config_for_strength("balanced"))
    assert z_clean["cleaned_strokes"][0] == sharp_z[0]

    # 4) Diacritic protection keeps dot on 'i' directly above vertical stem while removing distant stray blip
    i_with_blip = [
        [[200.0, 180.0], [200.0, 220.0], [200.0, 260.0], [200.0, 300.0]],  # stem
        [[200.0, 130.0], [202.0, 132.0]],  # i dot directly above stem X-span
        [[520.0, 500.0], [523.0, 502.0]],  # distant accidental stray blip
    ]
    i_res = clean_strokes(i_with_blip, config=cleaner_config_for_strength("balanced"))
    assert len(i_res["cleaned_strokes"]) == 2
    assert any(seg.get("reason") == "STRAY_BLIP" for seg in i_res["removed_segments"])


def test_dual_stream_combined_model_kinematic_disambiguation_and_honest_eval(tmp_path):
    cfg = DatasetConfig(anchor_hold_seconds=0.1, idle_timeout_s=0.12, trigger=TriggerType.HOLD_SPACE.value)
    storage = DatasetStorage(tmp_path / "ds", config=cfg)
    clock = FakeClock(200.0)
    storage.save_consent("w_ml", accepted=True, consent_version=cfg.consent_version, timestamp=clock())

    # Before >= 2 classes: NOT_ENOUGH_DATA
    not_ready = train_and_evaluate_writer_model(storage, "w_ml", now_ts=clock())
    assert not_ready["status"] == "NOT_ENOUGH_DATA"

    # Session 1: clockwise 'cw' vs counter-clockwise 'ccw' circles (identical static shape, opposite kinematics!)
    plan = build_session_plan("PILOT", seed=0, session_index=0, config=cfg)
    rec1 = DatasetRecorder(storage, writer_id="w_ml", session_id="sess_1", plan=plan, config=cfg, hand="Right", clock=clock, wall_clock=clock, skip_anchor=True, async_save=False)
    rec1.set_custom_targets(["cw", "ccw"], stay_on_target=False, guide_mode="ghost")
    for rep in range(3):
        rec1.set_custom_target("cw", stay_on_target=True)
        _record_circle_direction_sample(rec1, clock, clockwise=True)
        rec1.set_custom_target("ccw", stay_on_target=True)
        _record_circle_direction_sample(rec1, clock, clockwise=False)
    rec1.close()

    # Single-session training uses honest SINGLE_SESSION_ESTIMATE
    eval_single = train_and_evaluate_writer_model(storage, "w_ml", alpha=0.75, now_ts=clock.advance(1.0))
    assert eval_single["status"] == "OK"
    assert eval_single["evaluation_mode"] == "SINGLE_SESSION_ESTIMATE"
    assert eval_single["promoted"] is True
    assert eval_single["after_top1"] >= 0.9

    # Session 2: held-out cross-session (mix in CAP_ONLY sample to prove graceful fallback)
    rec2 = DatasetRecorder(storage, writer_id="w_ml", session_id="sess_2", plan=plan, config=cfg, hand="Auto", app_config=Config(tracking_mode="COLOR_CAP_FINGER", cap_mode=True, cap_assist_strategy="CAP_ONLY", trigger_mode="space"), clock=clock, wall_clock=clock, skip_anchor=True, async_save=False)
    rec2.set_custom_target("cw", stay_on_target=True)
    _record_circle_direction_sample(rec2, clock, clockwise=True, cap_only=True)
    rec2.set_custom_target("ccw", stay_on_target=True)
    _record_circle_direction_sample(rec2, clock, clockwise=False, cap_only=True)
    rec2.close()

    eval_cross = train_and_evaluate_writer_model(storage, "w_ml", alpha=0.80, now_ts=clock.advance(1.0))
    assert eval_cross["status"] == "OK"
    assert eval_cross["evaluation_mode"] == "CROSS_SESSION"
    assert eval_cross["before_top1"] is not None
    assert eval_cross["after_top1"] >= 0.9

    # Check live prediction margin beats ink-only on direction-only contrast
    sess2 = storage.load_session("w_ml", "sess_2")
    s_cw = sess2.samples[0]
    a, b = s_cw.start_frame, s_cw.end_frame
    kin = extract_kinematic_sequence(sess2.landmarks_raw[a:b], sess2.tracking_valid[a:b], sess2.pen_state[a:b], sess2.cap_xy[a:b] if sess2.cap_xy is not None else None)
    assert len(kin) > 0
    ink = extract_ink_features(s_cw.cleaned_strokes or s_cw.strokes_2d)
    model = ModelCheckpointStore(storage.root).load_active("w_ml")
    assert model is not None
    pred_dual = model.predict(kin, ink, alpha_override=0.85)
    assert pred_dual["status"] == "OK"
    assert pred_dual["predictions"][0]["label"] == "cw"
    assert pred_dual["predictions"][0]["finger_match_pct"] > pred_dual["predictions"][1]["finger_match_pct"]

    # Rollback returns cleanly to v1
    store = ModelCheckpointStore(storage.root)
    reg = store.rollback("w_ml", target_version=1)
    assert reg["active_version"] == 1


def test_coach_evidence_questions_and_feedback_persistence(tmp_path):
    cfg = DatasetConfig()
    storage = DatasetStorage(tmp_path / "ds", config=cfg)
    studio = TrainingStudioManager(storage)
    qs = generate_coach_questions(
        model_metrics={"confusion_pairs": [{"pair": ["a", "d"], "errors": 2, "error_rate": 0.4}]},
        dataset_stats={"flagged_pct": 30.0, "flagged_samples": 3, "total_non_discarded": 10},
        counts_by_target={"a": 2, "d": 5},
        studio_config={"cleaner_keep_count": 1, "cleaner_restore_count": 4, "noise_filter_strength": "balanced", "protect_diacritics": True},
    )
    ids = {q["id"] for q in qs}
    assert "confusion_a_d" in ids
    assert "cleaner_check" in ids
    assert "weak_letters" in ids
    assert "quality_alert" in ids

    ans = studio.answer_coach(
        "w_coach",
        question_id="confusion_a_d",
        choice_id="prioritize_finger",
        option={"action": "tune_config", "delta": {"alpha": 0.78}},
    )
    assert ans["ok"] is True
    assert abs(ans["studio_config"]["alpha"] - 0.78) < 1e-6
    fb_path = tmp_path / "ds" / "models" / "w_coach" / "coach_feedback.jsonl"
    assert fb_path.is_file() and "confusion_a_d" in fb_path.read_text(encoding="utf-8")


def test_training_studio_http_api_unlocked_without_calibration(tmp_path):
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("WriterHTTP")
    lib.select(entry["id"])
    cfg = Config(dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        profile_library=lib,
        dataset_root=tmp_path / "ds",
        capture_factory=lambda _idx: None,
        detector_factory=lambda _c: None,
    )
    server = make_server(runtime, 0)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1) Completely unlocked WITHOUT calibration
        with urllib.request.urlopen(base + "/api/training/state") as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
        assert st["ok"] is True
        assert st["unlocked"] is True
        assert st["calibration_required"] is False

        with urllib.request.urlopen(base + "/training_studio_ui.js") as resp:
            assert resp.status == 200
            assert b"AirwriteTrainingUI" in resp.read()

        # 2) Update cleaner setting via POST /api/training/settings
        req = urllib.request.Request(
            base + "/api/training/settings",
            data=json.dumps({"noise_filter_strength": "gentle", "alpha": 0.65}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Airwrite": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["ok"] is True
        assert res["studio_config"]["noise_filter_strength"] == "gentle"
        assert abs(res["studio_config"]["alpha"] - 0.65) < 1e-6
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()
