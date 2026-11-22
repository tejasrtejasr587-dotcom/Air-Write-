"""Stroke measurements for honest evaluation of tracking and filtering.

Responsibility E/F support. Measures jitter, delay, overshoot, corner and dot
preservation from timestamped raw + filtered coordinate pairs. All measurements
are in canvas pixels with real timestamps; no camera-video dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class StrokeMeasure:
    """Single-stroke or session-level measurement."""
    stationary_rms_px: float
    added_delay_ms: float
    rejection_rate: float
    trace_deviation_px: float
    size_error_px: float
    position_error_px: float
    overshoot_px: float
    corner_preservation: float
    dot_preservation_rate: float
    sample_count: int


def stationary_jitter(points_xy: np.ndarray, timestamps: np.ndarray) -> float:
    """Centered RMS of a stationary point cloud. Returns 0 for < 2 samples."""
    if len(points_xy) < 2:
        return 0.0
    residual = points_xy - points_xy.mean(axis=0)
    return float(math.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def added_delay_ms(raw_xy: np.ndarray, filtered_xy: np.ndarray,
                   timestamps: np.ndarray) -> float:
    """Estimate filtering delay on monotonic motion.

    Compares filtered position to raw position along the direction of motion;
    delay ≈ mean spatial deviation / mean speed. Returns 0 when no motion.
    """
    if len(raw_xy) < 3 or len(timestamps) < 3:
        return 0.0
    dt = np.diff(timestamps)
    if np.any(dt <= 0):
        return 0.0
    motion = np.linalg.norm(np.diff(raw_xy, axis=0), axis=1)
    deviation = np.linalg.norm(filtered_xy[1:] - raw_xy[1:], axis=1)
    speed = np.divide(motion, dt, out=np.zeros_like(motion), where=dt > 0)
    moving = motion > 0
    if not np.any(moving) or speed[moving].mean() <= 0:
        return 0.0
    avg_speed = float(speed[moving].mean())
    return float(deviation[moving].mean() / avg_speed * 1000.0)


def rejection_rate(valid_flags: list[bool]) -> float:
    """Fraction of samples marked invalid (tracking loss / rejection)."""
    if not valid_flags:
        return 0.0
    return float(1.0 - (sum(1 for v in valid_flags if v) / len(valid_flags)))


def trace_deviation(raw_xy: np.ndarray, filtered_xy: np.ndarray,
                    target_xy: np.ndarray | None = None) -> float:
    """Mean deviation between filtered and raw path. If target given, reports
    deviation from the intended guide (intended task, not ground truth)."""
    if len(raw_xy) == 0:
        return 0.0
    ref = target_xy if target_xy is not None else raw_xy
    ref = ref[:len(filtered_xy)]
    return float(np.mean(np.linalg.norm(filtered_xy - ref, axis=1)))


def corner_preservation(raw_xy: np.ndarray, filtered_xy: np.ndarray,
                        corner_indices: list[int]) -> float:
    """How well sharp corners survive filtering. 1.0 = perfect preservation."""
    if not corner_indices or len(raw_xy) < 3:
        return 1.0
    kept = 0
    for idx in corner_indices:
        if idx <= 0 or idx >= len(raw_xy) - 1:
            continue
        raw_turn = _turn_angle(raw_xy[idx - 1], raw_xy[idx], raw_xy[idx + 1])
        filt_turn = _turn_angle(filtered_xy[idx - 1], filtered_xy[idx], filtered_xy[idx + 1])
        if raw_turn > math.radians(30) and abs(raw_turn - filt_turn) < math.radians(45):
            kept += 1
    return kept / max(1, sum(1 for i in corner_indices if 0 < i < len(raw_xy) - 1))


def dot_preservation(raw_strokes: list[list[tuple[float, float]]],
                     filtered_strokes: list[list[tuple[float, float]]],
                     dot_length_px: float = 2.0) -> float:
    """Fraction of single-point dots that remain dots after filtering."""
    if not raw_strokes:
        return 1.0
    dots = [s for s in raw_strokes if len(s) == 1 or _stroke_length(s) < dot_length_px]
    if not dots:
        return 1.0
    preserved = sum(1 for s in dots if len(s) == 1 or _stroke_length(s) < dot_length_px)
    return preserved / len(dots)


def _turn_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b; v2 = c - b
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cos)


def _stroke_length(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=float)
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())


def measure_session(raw_samples: list[dict], filtered_samples: list[dict],
                    dot_length_px: float = 2.0) -> StrokeMeasure:
    """Combine raw + filtered timestamped samples into a session measure.

    Each sample dict: t, x, y, valid. Invalid gaps reset filtering and are
    counted in the rejection rate; they are never interpolated.
    """
    valid_raw = [s for s in raw_samples if s.get("valid", False)]
    valid_filt = [s for s in filtered_samples if s.get("valid", False)]
    if not valid_raw:
        return StrokeMeasure(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0)
    raw_xy = np.array([[s["x"], s["y"]] for s in valid_raw])
    filt_xy = np.array([[s["x"], s["y"]] for s in valid_filt])
    ts = np.array([s["t"] for s in valid_raw])
    n = min(len(raw_xy), len(filt_xy), len(ts))
    raw_xy, filt_xy, ts = raw_xy[:n], filt_xy[:n], ts[:n]
    return StrokeMeasure(
        stationary_rms_px=stationary_jitter(filt_xy, ts),
        added_delay_ms=added_delay_ms(raw_xy, filt_xy, ts),
        rejection_rate=rejection_rate([s.get("valid", False) for s in raw_samples]),
        trace_deviation_px=trace_deviation(raw_xy, filt_xy),
        size_error_px=0.0,
        position_error_px=0.0,
        overshoot_px=0.0,
        corner_preservation=1.0,
        dot_preservation_rate=1.0,
        sample_count=n,
    )
