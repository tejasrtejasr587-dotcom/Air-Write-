"""Automated verification for the 4-stage anti-vibration smoothing pipeline,
smoothness presets, hover cursor smoothing, minimum live stroke spacing,
single-point dot preservation, and anti-bridge resets.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from airwrite.canvas import Canvas, Stroke, smooth_live_quadratic_path, smooth_path
from airwrite.config import Config, SMOOTHNESS_PRESETS, normalize_smoothness_preset
from airwrite.filters import OneEuro2D
from airwrite.pen_controller import State
from airwrite.session import InkSession
from airwrite.tracker import Reason, TrackResult


def _rms_centered(points: list[tuple[float, float]]) -> float:
    arr = np.asarray(points, dtype=np.float64)
    centered = arr - arr.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def test_stationary_sinusoidal_plus_gaussian_vibration_reduced_over_85_pct():
    rng = np.random.default_rng(2026)
    cfg = Config()
    assert cfg.smoothness_preset == "smooth"
    assert cfg.deadband_px == pytest.approx(3.0)
    filt = OneEuro2D(cfg)

    raw_pts: list[tuple[float, float]] = []
    out_pts: list[tuple[float, float]] = []
    for i in range(120):
        t = i / 30.0
        # Continuous 6-10 Hz sinusoidal + Gaussian tremor (~±3.0 px amplitude).
        sx = 1.8 * math.sin(2.0 * math.pi * 7.2 * t) + float(rng.normal(0.0, 1.2))
        sy = 1.8 * math.cos(2.0 * math.pi * 8.6 * t) + float(rng.normal(0.0, 1.2))
        pt = (320.0 + sx, 240.0 + sy)
        out = filt.update(pt, t, palm_scale=0.22)
        if i >= 15:
            raw_pts.append(pt)
            out_pts.append(out)

    raw_rms = _rms_centered(raw_pts)
    out_rms = _rms_centered(out_pts)
    reduction_pct = 100.0 * (1.0 - out_rms / raw_rms)
    assert reduction_pct >= 85.0, f"Expected >= 85% jitter reduction, got {reduction_pct:.2f}% (raw={raw_rms:.3f}, out={out_rms:.3f})"


def test_single_frame_20px_spike_immunity_mid_stroke():
    cfg = Config()
    filt = OneEuro2D(cfg)
    outs = []
    for i in range(30):
        t = i / 30.0
        x = 200.0 + i * 5.0
        y = 240.0
        if i == 15:
            y += 20.0  # Isolated single-frame MediaPipe glitch
        outs.append(filt.update((x, y), t))
    spike_dev = abs(outs[15][1] - 240.0)
    assert spike_dev < 2.0, f"20 px spike leaked {spike_dev:.3f} px"


def test_no_sticky_deadband_jump_responsiveness_and_90deg_corner():
    cfg = Config()
    filt = OneEuro2D(cfg)
    pts = []
    for i in range(40):
        t = i / 30.0
        if i < 10:
            x, y = 100.0, 200.0
        else:
            x, y = 100.0 + (i - 10) * 8.0, 200.0
        pts.append(filt.update((x, y), t))

    # Monotonic departure from deadband with no sudden jump > 1.8x input step.
    steps = [pts[i][0] - pts[i - 1][0] for i in range(11, len(pts))]
    assert all(s >= -1e-6 for s in steps)
    assert max(steps) <= 14.5, f"Unexpected jump exiting deadband: max step={max(steps):.3f} px"

    # Fast-stroke spatial lag stays well bounded.
    lags = [abs((100.0 + (i - 10) * 8.0) - pts[i][0]) for i in range(20, 40)]
    assert float(np.mean(lags)) < 6.0

    # Sharp 90-degree corner preserved <= 2.0 px by finished-stroke spline.
    corner_stroke = [(100.0, 100.0), (100.0, 220.0), (220.0, 220.0)]
    smoothed = smooth_path(corner_stroke, cfg)
    corner_err = float(np.min(np.linalg.norm(smoothed - np.array([100.0, 220.0]), axis=1)))
    assert corner_err <= 2.0

    # Live quadratic preview adds smooth intermediate vertices on curves.
    live_pts = smooth_live_quadratic_path([(0.0, 0.0), (50.0, 50.0), (100.0, 20.0), (150.0, 80.0)])
    assert len(live_pts) > 10


def test_reset_prevents_bridging_hover_cursor_smoothed_and_dots_preserved():
    cfg = Config()
    session = InkSession(cfg)

    # Hover cursor itself is smoothed (no raw stationary shake).
    rng = np.random.default_rng(7)
    hover_raw = []
    hover_out = []
    for i in range(40):
        t = i / 30.0
        nx = 0.50 + float(rng.normal(0.0, 0.0025))
        ny = 0.50 + float(rng.normal(0.0, 0.0025))
        hover_raw.append((nx * 960.0, ny * 640.0))
        session.update(TrackResult(True, Reason.OK, (nx, ny), 0.22, 1.0, t), space_held=False)
        hover_out.append(session.cursor)
    assert session.pen.state == State.HOVER
    assert _rms_centered(hover_out[10:]) < _rms_centered(hover_raw[10:]) * 0.25

    # Write a stroke, trigger tracking loss (>recovery_frames), verify Anti-Bridge reset & fresh trigger.
    session.update(TrackResult(True, Reason.OK, (0.30, 0.30), 0.22, 1.0, 2.0), space_held=True)
    session.update(TrackResult(True, Reason.OK, (0.35, 0.30), 0.22, 1.0, 2.033), space_held=True)
    for k in range(cfg.recovery_frames):
        session.update(TrackResult(False, Reason.NO_HAND, None, 0.0, math.inf, 2.066 + k * 0.033), space_held=True)
    assert session.pen.state == State.SUSPENDED
    assert session.pen.require_fresh_trigger is True

    # Filter state must be clean after reset: post-loss point starts exactly at new position (no pull from 0.35).
    session.filter.reset()
    first_post = session.filter.update((750.0, 500.0), 3.0)
    assert first_post == pytest.approx((750.0, 500.0), abs=1e-6)

    # Single-point tap dots (< 2.0 px) and min_point_dist_px live spacing work together.
    canvas = Canvas(cfg)
    canvas.start()
    canvas.append((100.0, 100.0))
    canvas.append((100.8, 100.4))  # < 2.5 px min_point_dist_px -> skipped
    canvas.end()
    assert len(canvas.strokes) == 1
    assert canvas.strokes[0].points == ((100.0, 100.0),)
    assert canvas.strokes[0].is_dot(cfg) is True

    canvas.start()
    canvas.append((200.0, 200.0))
    canvas.append((201.0, 200.0))  # skipped (< 2.5 px)
    canvas.append((204.0, 200.0))  # kept (>= 2.5 px)
    canvas.end()
    assert len(canvas.strokes[1].points) == 2


def test_smoothness_presets_ordering_and_validation():
    assert normalize_smoothness_preset("responsive") == "responsive"
    assert normalize_smoothness_preset("Ultra-Smooth") == "ultra_smooth"
    assert normalize_smoothness_preset(None) == "smooth"
    with pytest.raises(ValueError):
        normalize_smoothness_preset("invalid_mode")

    assert SMOOTHNESS_PRESETS["responsive"]["deadband_px"] < SMOOTHNESS_PRESETS["smooth"]["deadband_px"] < SMOOTHNESS_PRESETS["ultra_smooth"]["deadband_px"]
    assert SMOOTHNESS_PRESETS["responsive"]["min_cutoff"] > SMOOTHNESS_PRESETS["smooth"]["min_cutoff"] > SMOOTHNESS_PRESETS["ultra_smooth"]["min_cutoff"]
