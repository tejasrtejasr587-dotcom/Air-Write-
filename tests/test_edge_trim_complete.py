"""Complete regression tests for Step 9B edge trimming and canonical re-exports."""
from __future__ import annotations

import airwrite.pen_controller as pc
import core.transit.edge_trim as et
from airwrite.config import Config


def test_canonical_trim_types_reexported_from_pen_controller():
    assert pc.TrimReason is et.TrimReason
    assert pc.TrimOp is et.TrimOp
    assert pc.TrimResult is et.TrimResult


def test_release_tail_keeps_trimmed_start_zero_and_measures_canvas_px():
    cfg = Config(trigger_mode="pinch", canvas_width=1001, canvas_height=601)
    n = 20
    pts = [(i * 0.05, 0.5) for i in range(n)]
    ts = [i * (1.0 / 30.0) for i in range(n)]
    trig = [True] * 15 + [False] * 5

    res = et.trim_stroke(pts, ts, trig, [], cfg, et.TrimReason.RELEASE_TAIL, user_lag_ms=0.0)
    assert res.trimmed_start_idx == 0
    assert res.kept_start_idx == 0
    assert res.kept_end_idx == 15
    assert abs(res.path_removed_px - 250.0) < 1e-3
    assert res.removed_length_px == res.path_removed_px
    assert res.raw_points_unchanged is True

    # With user_lag_ms compensation, cuts further back into the release lag window
    res_lag = et.trim_stroke(pts, ts, trig, [], cfg, et.TrimReason.RELEASE_TAIL, user_lag_ms=100.0)
    assert res_lag.trimmed_start_idx == 0
    assert 1 <= res_lag.kept_end_idx < 15
    assert res_lag.path_removed_px > res.path_removed_px


def test_no_trim_release_tail_reports_zero_trimmed_start_and_zero_removed():
    cfg = Config(trigger_mode="space", canvas_width=1001, canvas_height=601)
    pts = [(i * 0.05, 0.5) for i in range(10)]
    ts = [i * 0.033 for i in range(10)]
    res = et.trim_stroke(pts, ts, [True] * 10, [], cfg, et.TrimReason.RELEASE_TAIL, user_lag_ms=0.0)
    assert res.trimmed_start_idx == 0
    assert res.kept_start_idx == 0
    assert res.kept_end_idx == 10
    assert res.path_removed_px == 0.0


def test_onset_lead_in_trims_leading_untriggered_samples():
    cfg = Config(trigger_mode="space", canvas_width=1001, canvas_height=601)
    pts = [(i * 0.05, 0.5) for i in range(10)]
    ts = [i * 0.033 for i in range(10)]
    trig = [False, False, False] + [True] * 7
    res = et.trim_stroke(pts, ts, trig, [], cfg, et.TrimReason.ONSET_LEAD_IN, user_lag_ms=0.0)
    assert res.trimmed_start_idx == 0
    assert res.kept_start_idx == 3
    assert res.kept_end_idx == 10
    assert abs(res.path_removed_px - 150.0) < 1e-3


def test_tracking_spike_trims_flagged_leading_and_trailing_frames():
    cfg = Config(trigger_mode="space", canvas_width=1001, canvas_height=601)
    pts = [(i * 0.05, 0.5) for i in range(10)]
    ts = [i * 0.033 for i in range(10)]
    flags = [True, "TIP_JUMP", False, False, "OK", None, False, False, "ANATOMY", True]
    res = et.trim_stroke(pts, ts, [True] * 10, flags, cfg, et.TrimReason.TRACKING_SPIKE)
    assert res.trimmed_start_idx == 0
    assert res.kept_start_idx == 2
    assert res.kept_end_idx == 8
    # Removed: 2 leading segments (100px) + 2 trailing segments (100px) = 200px
    assert abs(res.path_removed_px - 200.0) < 1e-3


def test_single_point_dot_and_all_flagged_stroke_never_empty():
    cfg = Config(trigger_mode="pinch", canvas_width=1001, canvas_height=601)
    res_dot = et.trim_stroke([(0.5, 0.5)], [0.0], [False], [True], cfg, et.TrimReason.TRACKING_SPIKE)
    assert res_dot.kept_start_idx == 0
    assert res_dot.kept_end_idx == 1
    assert res_dot.path_removed_px == 0.0

    pts = [(i * 0.1, 0.5) for i in range(4)]
    res_all = et.trim_stroke(pts, [0.0, 0.1, 0.2, 0.3], [True] * 4, [True] * 4, cfg, et.TrimReason.TRACKING_SPIKE)
    assert res_all.kept_end_idx - res_all.kept_start_idx >= 1
    assert res_all.raw_points_unchanged is True
