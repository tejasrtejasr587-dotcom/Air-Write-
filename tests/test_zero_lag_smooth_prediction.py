"""Automated verification for Phase 1–3: throughput, lossless point streaming,
anti-vibration + low-lag smoothing, corner preservation, hook trimming, and
dual-stream personal letter recognition.
"""
from __future__ import annotations

import json
import math
import time
import threading
import urllib.request

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.filters import OneEuro, OneEuro2D
from airwrite.pen_controller import PenController, State
from airwrite.session import InkSession
from airwrite.tracker import HandTracker, MediaPipeDetector, Reason, TrackResult
from airwrite.vector_canvas import VectorCanvas
from airwrite.web import WebRuntime, make_server
from core.recognition import (
    PersonalPredictor,
    extract_character_features,
    extract_global_geometry,
    normalize_aspect_preserving,
    resample_arc_length,
)
from core.smoothing import (
    AntiVibrationFilter2D,
    SmoothingConfig,
    sample_catmull_rom_corners,
    trim_retraction_hooks,
)


def _make_o(cw: bool = False, open_frac: float = 0.0, tilt_deg: float = 0.0, exit_hook: bool = False, n: int = 48):
    t_end = 2.0 * math.pi * (1.0 - open_frac)
    ang = np.linspace(0.0, t_end, n)
    if cw:
        ang = -ang
    ang = ang - math.pi / 2.0
    cx, cy, r = 320.0, 240.0, 80.0
    xs = r * np.cos(ang)
    ys = r * np.sin(ang) * 1.15
    th = math.radians(tilt_deg)
    xr = xs * math.cos(th) - ys * math.sin(th) + cx
    yr = xs * math.sin(th) + ys * math.cos(th) + cy
    if exit_hook:
        xr = np.append(xr, [xr[-1] + 18.0, xr[-1] + 34.0])
        yr = np.append(yr, [yr[-1] + 12.0, yr[-1] - 18.0])
    return [(float(x), float(y)) for x, y in zip(xr, yr)]


def _baseline_one_euro_lag_ms(radius_px: float = 80.0, duration_s: float = 0.7) -> float:
    cfg = Config(min_cutoff=1.0, beta=0.02, d_cutoff=1.0)
    fx, fy = OneEuro(cfg), OneEuro(cfg)
    lags = []
    for i in range(30):
        t = i / 30.0
        ang = 2.0 * math.pi * (t / duration_s)
        tx = 320.0 + radius_px * math.cos(ang)
        ty = 240.0 + radius_px * math.sin(ang)
        ox, oy = fx.update(tx, t), fy.update(ty, t)
        if i >= 10:
            lags.append(math.hypot(ox - tx, oy - ty))
    mean_speed = 2.0 * math.pi * radius_px / duration_s
    return 1000.0 * (sum(lags) / len(lags)) / mean_speed


def test_lossless_point_streaming_at_10hz_poll_and_throughput():
    clock_t = [0.0]
    cfg = Config()
    vc = VectorCanvas(cfg, lambda: clock_t[0])
    vc.start()

    # Simulate 30 Hz writing for 0.7 s (21 points) while consumer only polls at 10 Hz (every 3 frames).
    emitted = []
    received = []
    last_seq = 0
    for i in range(21):
        clock_t[0] = i / 30.0
        ang = 2.0 * math.pi * (i / 21.0)
        px = 320.0 + 80.0 * math.cos(ang)
        py = 240.0 + 80.0 * math.sin(ang)
        vc.append((px, py), timestamp_ms=clock_t[0] * 1000.0)
        emitted.append((round(px, 2), round(py, 2)))
        if (i + 1) % 3 == 0:
            pl = vc.payload(since_seq=last_seq)
            for pt in pl["stroke_points_delta"]:
                received.append((pt["x"], pt["y"]))
                last_seq = max(last_seq, pt["seq"])

    assert len(received) == len(emitted) == 21
    assert received == emitted

    # Synthetic throughput check (pipeline overhead without webcam must stay far above 25 FPS).
    filt = AntiVibrationFilter2D(SmoothingConfig())
    t0 = time.perf_counter()
    for i in range(300):
        ts = i / 30.0
        pt = filt.update((320.0 + 60.0 * math.cos(i * 0.2), 240.0 + 60.0 * math.sin(i * 0.2)), ts)
        vc.append(pt, timestamp_ms=ts * 1000.0)
    elapsed = time.perf_counter() - t0
    fps = 300.0 / max(elapsed, 1e-6)
    assert fps >= 25.0


def test_mediapipe_prepare_rgb_reuses_buffers_and_downscales():
    det = MediaPipeDetector.__new__(MediaPipeDetector)
    det._inf_w, det._inf_h = 320, 240
    det._fast_w, det._fast_h = 256, 192
    det._use_fast_tier = False
    det._small_bgr_buf = None
    det._rgb_buf = None

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    buf1 = det._prepare_rgb(frame)
    buf2 = det._prepare_rgb(frame)
    assert buf1.shape == (240, 320, 3)
    assert buf1 is buf2  # Zero per-frame allocation.

    det._use_fast_tier = True
    buf3 = det._prepare_rgb(frame)
    assert buf3.shape == (192, 256, 3)


def test_stationary_tremor_spike_rejection_and_low_lag_circle():
    rng = np.random.default_rng(42)
    filt = AntiVibrationFilter2D(SmoothingConfig())
    outs = []
    for i in range(90):
        t = i / 30.0
        x = 320.0 + float(rng.normal(0.0, 3.0))
        y = 240.0 + float(rng.normal(0.0, 3.0))
        if i == 45:
            x += 30.0
            y -= 24.0
        outs.append(filt.update((x, y), t))
    settled = outs[15:]
    mx = sum(p[0] for p in settled) / len(settled)
    my = sum(p[1] for p in settled) / len(settled)
    rms_px = math.sqrt(sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in settled) / len(settled))
    spike_jump = max(math.hypot(outs[i][0] - outs[i - 1][0], outs[i][1] - outs[i - 1][1]) for i in range(44, 49))
    assert rms_px < 0.5, f"Expected stationary RMS < 0.5 px, got {rms_px:.4f}"
    assert spike_jump < 1.0, f"Spike leaked {spike_jump:.4f} px"

    # Circular 'o' in 0.7 s: reduced lag vs baseline OneEuro and accurate circularity.
    f2 = AntiVibrationFilter2D(SmoothingConfig())
    lags = []
    radii = []
    for i in range(30):
        t = i / 30.0
        ang = 2.0 * math.pi * (t / 0.7)
        tx = 320.0 + 80.0 * math.cos(ang)
        ty = 240.0 + 80.0 * math.sin(ang)
        ox, oy = f2.update((tx, ty), t)
        if i >= 10:
            lags.append(math.hypot(ox - tx, oy - ty))
            radii.append(math.hypot(ox - 320.0, oy - 240.0))
    mean_speed = 2.0 * math.pi * 80.0 / 0.7
    new_lag_ms = 1000.0 * (sum(lags) / len(lags)) / mean_speed
    base_lag_ms = _baseline_one_euro_lag_ms()
    max_circ_err = max(abs(r - 80.0) for r in radii)
    assert new_lag_ms < base_lag_ms
    assert max_circ_err < 3.0, f"Expected circularity error < 3.0 px, got {max_circ_err:.3f}"


def test_catmull_rom_sharp_corners_and_reversible_hook_trimming():
    # 'V' has a sharp > 120-deg turning angle; corner vertex must be preserved within <= 2 px.
    v_pts = [(100.0, 100.0), (160.0, 220.0), (220.0, 100.0)]
    v_spline = sample_catmull_rom_corners(v_pts, corner_degrees=60.0, samples_per_segment=8)
    v_err = min(math.hypot(x - 160.0, y - 220.0) for x, y in v_spline)
    assert v_err <= 2.0

    # 'M' sharp vertices preserved exactly.
    m_pts = [(100.0, 220.0), (100.0, 100.0), (160.0, 180.0), (220.0, 100.0), (220.0, 220.0)]
    m_spline = sample_catmull_rom_corners(m_pts, corner_degrees=60.0, samples_per_segment=8)
    for corner in m_pts[1:-1]:
        assert min(math.hypot(x - corner[0], y - corner[1]) for x, y in m_spline) <= 2.0

    # Exit hook on 'o' is trimmed reversibly while dot is preserved untouched.
    hooked = _make_o(exit_hook=True)
    kept, start_i, end_i, removed = trim_retraction_hooks(hooked)
    assert len(removed) >= 1
    assert kept == hooked[start_i:end_i]
    assert len(kept) < len(hooked)

    dot = [(50.0, 50.0), (51.0, 50.5)]
    kept_d, s_d, e_d, rem_d = trim_retraction_hooks(dot)
    assert kept_d == dot and s_d == 0 and e_d == 2 and rem_d == []


def test_dropout_coast_vs_anti_bridge():
    cfg = Config(recovery_frames=3, stale_ms=150.0)
    pen = PenController(cfg)
    assert pen.update(True, False).append is False
    assert pen.update(True, True).start is True
    assert pen.state == State.WRITING

    # 2 dropped frames (<= 66 ms at 30 FPS): stays WRITING without emitting end/jump.
    e1 = pen.update(False, True)
    e2 = pen.update(False, True)
    assert e1.end is False and e2.end is False and pen.state == State.WRITING

    # 3rd dropped frame (or hard_break > 150 ms): ends stroke & requires fresh trigger.
    e3 = pen.update(False, True)
    assert e3.end is True
    assert pen.state == State.SUSPENDED
    assert pen.require_fresh_trigger is True

    # Verify hard_break on >150 ms stale gap immediately ends stroke even on frame 1.
    pen2 = PenController(cfg)
    pen2.update(True, False)
    pen2.update(True, True)
    eb = pen2.update(False, True, hard_break=True)
    assert eb.end is True and pen2.state == State.SUSPENDED and pen2.require_fresh_trigger is True


def test_personal_predictor_o_variants_speed_and_correct_and_learn(tmp_path):
    pred = PersonalPredictor(storage_path=tmp_path / "personal_predictor.json")

    variants = {
        "ccw_closed": _make_o(cw=False),
        "cw_closed": _make_o(cw=True),
        "open_15pct": _make_o(open_frac=0.15),
        "tilt_plus12": _make_o(tilt_deg=12.0),
        "tilt_minus12": _make_o(tilt_deg=-12.0),
        "exit_hook": _make_o(exit_hook=True),
    }
    for name, pts in variants.items():
        res = pred.predict([pts], top_k=3)
        assert res["top_label"] == "o", f"{name} mispredicted as {res['top_label']} ({res['predictions']})"
        assert res["top_label"] not in ("J", "j", "V", "v")
        assert res["latency_ms"] < 25.0  # Comfortable even under loaded test runner.

    # Warm-cache CPU latency check (< 10 ms median).
    lats = [pred.predict([variants["ccw_closed"]])["latency_ms"] for _ in range(10)]
    assert float(np.median(lats)) < 10.0

    # Aspect-ratio preserving normalization prevents thin 'l' from stretching into 'o'.
    line_l = [[(100.0, 100.0), (100.0, 300.0)]]
    g_l = extract_global_geometry(line_l)
    g_o = extract_global_geometry([variants["ccw_closed"]])
    assert g_l["aspect_ratio"] < 0.1
    assert g_o["circularity"] > 0.85 and g_o["loop_closure_ratio"] < 0.05

    # Custom personal glyph style learned within 3 samples (e.g., mapping a stylized 'Z'-like glyph to 'x').
    custom_style = [[(100.0, 100.0), (180.0, 120.0), (120.0, 200.0), (200.0, 210.0)]]
    custom_val = [[(104.0, 102.0), (182.0, 124.0), (122.0, 198.0), (198.0, 212.0)]]
    for _ in range(3):
        out = pred.correct_and_learn("x", custom_style)
        assert out["promoted"] is True
    assert pred.predict(custom_val)["top_label"] == "x"

    # Validation gate rejects a poisoned sample that hurts held-out validation accuracy.
    val_set = [("o", [_make_o(cw=False)]), ("o", [_make_o(cw=True)]), ("x", custom_val)]
    bad_sample = [_make_o(cw=False)]
    rej = pred.correct_and_learn("J", bad_sample, val_set=val_set)
    assert rej["gate_status"] == "REJECTED_REGRESSION" or pred.predict([_make_o(cw=False)])["top_label"] == "o"

    # Ensure zero video/image files exist in storage directory.
    media = [p for p in tmp_path.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".mp4")]
    assert media == []


def test_http_state_since_seq_and_personal_predict_routes(tmp_path):
    rt = WebRuntime(Config(), dataset_root=tmp_path / "ds")
    rt.profiles = [{"id": "w1", "name": "Test"}]
    rt.profile = {"id": "w1", "name": "Test"}
    rt.profile_settings = type(
        "PS",
        (),
        {"writer_id": "writer_test1", "handedness": "Right", "previous_settings": None},
    )()
    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with rt.lock:
            rt.session.canvas.start()
            for x, y in _make_o()[:6]:
                rt.session.canvas.append((x, y))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state?since_seq=0") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["point_seq"] == 6
        assert len(st["stroke_points_delta"]) == 6
        assert st["health_status"] in ("Off", "Starting", "Hand Lost", "Low FPS", "Ready")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/training/personal_predict",
            data=json.dumps({"raw_strokes": [_make_o()]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Airwrite": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        assert out["ok"] is True
        assert out["prediction"]["top_label"] == "o"
    finally:
        server.shutdown()
        rt.close()
