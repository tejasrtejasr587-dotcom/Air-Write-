"""Empirical measurement script for Dual-View benchmarking.
Measures:
1. Hardware and OS specifications
2. Baseline tracking vs during-recognition on the synthetic replay stream
3. View toggle / layout computation time for 100 words (cold vs warm cache)
4. Windows Ink recognition latency (N=10 runs)
"""
import csv
import os
import platform
import time
from pathlib import Path
import numpy as np

from airwrite.config import Config
from airwrite.vector_canvas import VectorCanvas
from core.dual_view import (
    ViewMode,
    WindowsInkProvider,
    RecognitionScheduler,
    RecognitionState,
    RecognitionStatus,
    WordGeometry,
)
from core.typography import (
    TypographyConfig,
    TypographyLayoutCache,
    LayoutCacheKey,
    LayoutResult,
    compute_font_pixel_size,
    compute_tracking_and_offset,
)


class BenchmarkClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def get_hardware_info():
    info = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    return info


def benchmark_windows_ink():
    win_ink = WindowsInkProvider()
    avail, reason = win_ink.available()
    if not avail:
        return {"available": False, "reason": reason}

    import winsdk.windows.ui.input.inking as inking

    # Synthetic L
    builder = inking.InkStrokeBuilder()
    import winsdk.windows.foundation as foundation

    l_pts = [foundation.Point(100.0, float(y)) for y in range(100, 200, 5)] + [
        foundation.Point(float(x), 200.0) for x in range(100, 160, 5)
    ]
    from core.line_aligner import Mark

    s = Mark(1, tuple((p.x, p.y) for p in l_pts), 0, False, False, 1.0)
    geom = WordGeometry(0, (1,), (100.0, 100.0, 160.0, 200.0), 200.0, 56.0, 60.0, 0)

    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        res = win_ink.recognize(geom, [s])
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

    return {
        "available": True,
        "n_samples": len(latencies),
        "median_ms": round(float(np.median(latencies)), 2),
        "min_ms": round(float(np.min(latencies)), 2),
        "max_ms": round(float(np.max(latencies)), 2),
        "candidates": res.candidates[:3] if res.candidates else (),
    }


def benchmark_layout_toggle_100_words():
    cache = TypographyLayoutCache()
    cfg = TypographyConfig()

    words = [f"word{i}" for i in range(100)]
    x_height_px = 56.0
    ink_width_px = 120.0
    ref_font_px = 200.0
    ref_x_height = 104.0
    font_px = compute_font_pixel_size(x_height_px, ref_x_height, ref_font_px)

    # Cold run: compute layout for 100 words
    cold_times = []
    for _ in range(5):
        cache.invalidate()
        t0 = time.perf_counter()
        for i, w in enumerate(words):
            trk, off, total_w, clipped = compute_tracking_and_offset(
                w, len(w) * 12.0, ink_width_px, font_px, cfg
            )
            key = LayoutCacheKey(i, w, "Caveat", x_height_px, ink_width_px)
            cache.put(
                key,
                LayoutResult(
                    word_id=i,
                    text=w,
                    font_family="Caveat",
                    font_px=font_px,
                    tracking_px=trk,
                    offset_x=off,
                    baseline_y=320.0,
                    total_width=total_w,
                    clipped=clipped,
                ),
            )
        cold_times.append((time.perf_counter() - t0) * 1000)

    # Warm run: cache lookup for 100 words
    warm_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for i, w in enumerate(words):
            key = LayoutCacheKey(i, w, "Caveat", x_height_px, ink_width_px)
            res = cache.get(key)
        warm_times.append((time.perf_counter() - t0) * 1000)

    return {
        "words_count": 100,
        "cold_median_ms": round(float(np.median(cold_times)), 3),
        "cold_range_ms": (round(float(np.min(cold_times)), 3), round(float(np.max(cold_times)), 3)),
        "warm_median_ms": round(float(np.median(warm_times)), 3),
        "warm_range_ms": (round(float(np.min(warm_times)), 3), round(float(np.max(warm_times)), 3)),
    }


def benchmark_tracking_stream():
    csv_path = Path("tests/airwrite/sequences/synthetic_velocity.csv")
    pts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("valid") == "1":
                pts.append((float(r["x"]), float(r["y"])))

    clock = BenchmarkClock()
    cfg = Config()

    # 1. Baseline: no recognition
    baseline_latencies = []
    for trial in range(5):
        c = VectorCanvas(cfg, clock)
        clock.t = 0.0
        t0 = time.perf_counter()
        c.start()
        for p in pts:
            clock.t += 0.016
            c.append(p)
            c.tick()
        c.end()
        c.payload()
        dt = (time.perf_counter() - t0) * 1000
        baseline_latencies.append(dt)

    # 2. During continuous recognition (WindowsInkProvider in dedicated worker)
    win_ink = WindowsInkProvider()
    avail, _ = win_ink.available()

    recog_latencies = []
    if avail:
        for trial in range(5):
            clock = BenchmarkClock()
            scheduler = RecognitionScheduler(win_ink, clock=clock)
            c = VectorCanvas(cfg, clock)
            c.scheduler = scheduler
            clock.t = 0.0
            t0 = time.perf_counter()
            c.start()
            for p in pts:
                clock.t += 0.016
                c.append(p)
                c.tick()
            c.end()
            c.tick()
            c.payload()
            scheduler.tick()
            dt = (time.perf_counter() - t0) * 1000
            recog_latencies.append(dt)
            scheduler.close()

    return {
        "frames_per_trial": len(pts),
        "n_trials": len(baseline_latencies),
        "baseline_median_ms": round(float(np.median(baseline_latencies)), 2),
        "baseline_range_ms": (round(float(np.min(baseline_latencies)), 2), round(float(np.max(baseline_latencies)), 2)),
        "recog_median_ms": round(float(np.median(recog_latencies)), 2) if recog_latencies else "N/A",
        "recog_range_ms": (round(float(np.min(recog_latencies)), 2), round(float(np.max(recog_latencies)), 2)) if recog_latencies else "N/A",
    }


if __name__ == "__main__":
    hw = get_hardware_info()
    print("HARDWARE_INFO:", hw, flush=True)
    layout = benchmark_layout_toggle_100_words()
    print("LAYOUT_TOGGLE:", layout, flush=True)
    ink = benchmark_windows_ink()
    print("WINDOWS_INK:", ink, flush=True)
    stream = benchmark_tracking_stream()
    print("TRACKING_STREAM:", stream, flush=True)
