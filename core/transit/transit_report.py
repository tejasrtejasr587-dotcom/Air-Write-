# Transit-stroke suppression diagnosis and reporting
from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from airwrite.config import Config
from airwrite.canvas import Stroke
from airwrite.filters import OneEuro2D, map_reach
from airwrite.pen_controller import PenController, PinchTrigger, State, PenEvent
from airwrite.session import InkSession
from airwrite.tracker import HandTracker, TrackResult, Reason


@dataclass
class StrokeSample:
    """One sample recorded during a stroke segment."""
    timestamp: float
    raw_xy: Tuple[float, float]  # mirrored capture coords [0,1]
    filtered_xy: Tuple[float, float]
    trigger: bool  # True when trigger is "on" (pinch ratio < on or key held)
    valid: bool
    pen_state_init: bool  # pen_event.start True = starting a new stroke
    pinch_ratio: float
    reason: Reason


# ---------------------------------------------------------------------------
# Recorder – opt-in, derived-data-only
# ---------------------------------------------------------------------------


class TransitRecorder:
    """Record per-frame derived data for transit diagnosis.

    Raw points are never mutated or deleted. This recorder only stores
    derived samples (pen point, trigger state, pen state, tracking validity)
    alongside timestamps.  The data is discarded after analysis unless
    keep-samples is requested.
    """

    def __init__(self, config: Config, keep_samples: bool = False):
        self.config = config
        self.keep_samples = keep_samples
        self.strokes: List[List[StrokeSample]] = []  # one list per stroke
        self.current_stroke: Optional[List[StrokeSample]] = None
        self._frame: int = 0

    # ---- protocol called by InkSession.update() ----

    def on_frame(self, track, pen_event: PenEvent, filter_state, pinch_ratio: float,
                 reason: Reason) -> None:
        """Called each frame to record a sample."""
        if not track.valid:
            return

        # Map the track point to canvas coords (already mirrored_capture [0,1])
        point_xy = track.point_xy

        # Update filter to get filtered position
        if hasattr(filter_state, 'update'):
            cursor = filter_state.update(point_xy, track.timestamp)
        else:
            cursor = tuple(map(float, point_xy))

        # Determine pen state from the pen event
        ps = pen_event.start  # True = starting a new stroke

        sample = StrokeSample(
            timestamp=track.timestamp,
            raw_xy=tuple(map(float, point_xy)),
            filtered_xy=tuple(map(float, cursor)),
            trigger=pinch_ratio < self.config.pinch_on,  # True when trigger is "on"
            valid=track.valid,
            pen_state_init=ps,
            pinch_ratio=pinch_ratio,
            reason=reason,
        )

        if self.current_stroke is not None:
            self.current_stroke.append(sample)
        else:
            # start a new stroke
            self.current_stroke = [sample]

    def finish_stroke(self) -> None:
        """Called when a stroke ends; store it and reset."""
        if self.current_stroke is not None:
            self.strokes.append(self.current_stroke)
        self.current_stroke = None

    def strokes_(self) -> List[List[StrokeSample]]:
        return self.strokes
def compute_speed(xy: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Speed at each sample (px/ms)."""
    if len(xy) < 2:
        return np.zeros(len(xy))
    dx = np.diff(xy[:, 0])
    dy = np.diff(xy[:, 1])
    dt = np.diff(timestamps)
    with np.errstate(divide='ignore', invalid='ignore'):
        speed = np.hypot(dx, dy) / np.maximum(dt, 1e-9)
    return np.r_[0, speed]  # pad front


def path_length(xy: np.ndarray) -> float:
    """Total path length of a point sequence."""
    if len(xy) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def edge_analysis(samples: List[StrokeSample], before_ms: int = 50, after_ms: int = 50) -> Dict[str, any]:
    """Analyze strokes written with trigger held across multiple letters/words.

    Returns dict with:
      - n_strokes_multicluster: strokes containing more than one letter-like cluster
      - n_long_fast_runs: count of long fast straight runs
    """
    if not strokes:
        return {"n_strokes_multicluster": 0, "n_long_fast_runs": 0}

    n_strokes_multicluster = 0
    n_long_fast_runs = 0

    for stroke in strokes:
        xs = np.array([s.raw_xy[0] for s in stroke])
        ys = np.array([s.raw_xy[1] for s in stroke])
        ts = np.array([s.timestamp for s in stroke])
        speeds = compute_speed(np.column_stack([xs, ys]), ts)

        if len(speeds) < 3:
            continue

        # Find gaps in timing where speed drops below a threshold
        gaps = ts[1:] - ts[:-1]
        low_speed_mask = speeds[1:] < 50.0  # px/ms threshold
        gap_and_low = (gaps > 0.05) & low_speed_mask  # > 50 ms gap + low speed

        if np.sum(gap_and_low) > 0:
            # More than one cluster
            n_strokes_multicluster += 1

        # Long fast straight runs: samples where speed > 100 px/ms and direction change < 45 degrees
        if len(speeds) >= 3:
            for i in range(1, len(speeds) - 1):
                if speeds[i] > 100.0:
                    p0 = np.array([xs[i-1], ys[i-1]])
                    p1 = np.array([xs[i], ys[i]])
                    p2 = np.array([xs[i+1], ys[i+1]])
                    v1 = p1 - p0
                    v2 = p2 - p1
                    if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                        angle = math.acos(np.clip(cos_angle, -1, 1))
                        if angle < math.radians(45) and speeds[i] > 100.0:
                            n_long_fast_runs += 1
                            break  # count once per stroke

    return {
        "n_strokes_multicluster": n_strokes_multicluster,
        "n_long_fast_runs": n_long_fast_runs,
    }
def generate_report(recorder: TransitRecorder, word_boundaries: Optional[List[float]] = None,
                    output_path: Optional[Path] = None) -> str:
    """Generate the transit diagnosis report.

    Args:
        recorder: the TransitRecorder instance with recorded data
        word_boundaries: optional list of word-start timestamps (ms)
        output_path: optional path to write the CSV report

    Returns:
        A string summary of the report.
    """
    strokes = recorder.strokes_()
    if not strokes:
        return "No recorded strokes found."

    # Per-stroke edge analysis
    stroke_results = []
    for i, stroke in enumerate(strokes):
        edge = edge_analysis(stroke)
        tq = tracking_quality_flags(stroke)

        source = "UNKNOWN"

        stroke_results.append({
            "stroke_idx": i,
            "n_samples": edge["n_samples"],
            "speed_before": edge["speed_before"],
            "speed_after": edge["speed_after"],
            "path_before": edge["path_before"],
            "path_after": edge["path_after"],
            "pinch_derivative_before": edge["pinch_derivative_before"],
            "pinch_derivative_after": edge["pinch_derivative_after"],
            "lag_onset_to_threshold": edge["lag_onset_to_threshold_ms"],
            "n_tracking_losses": tq["n_tracking_losses"],
            "tracking_reasons": ";".join(f"{k}:{v}" for k, v in tq["reasons"].items()),
            "noise_source": source,
        })

    # Aggregate counts per source
    source_counts = defaultdict(lambda: {"count": 0, "path_length": 0.0})
    for r in stroke_results:
        source_counts[r["noise_source"]]["count"] += 1
        source_counts[r["noise_source"]]["path_length"] += r["path_before"] + r["path_after"]

    total_strokes = len(stroke_results)
    total_path = sum(s["path_before"] + s["path_after"] for s in stroke_results)

    # Build report lines
    lines = []
    lines.append("=" * 72)
    lines.append("AIRWRITE TRANSIT-STROKE SUPPRESSION - DIAGNOSIS REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"Total strokes analyzed: {total_strokes}")
    if total_path > 0:
        lines.append(f"Total noisy path length: {total_path:.2f} px")
    lines.append("")

    lines.append("NOISE SOURCE BREAKDOWN")
    lines.append("-" * 72)
    lines.append(f"{'SOURCE':<25} {'COUNT':>8} {'SHARE OF PATH':>14} {'DOMINANT EVIDENCE'}")
    lines.append("-" * 72)

    sorted_sources = sorted(source_counts.items(), key=lambda x: x[1]["count"], reverse=True)

    for source, data in sorted_sources:
        share = (data["path_length"] / total_path * 100) if total_path > 0 else 0.0
        evidence_strokes = [s for s in stroke_results if s["noise_source"] == source]
        if evidence_strokes:
            first = evidence_strokes[0]
            evidence_parts = []
            if first["path_before"] > 5.0:
                evidence_parts.append(f"release_tail={first['path_before']:.1f}px")
            if first["speed_after"] > 100.0:
                evidence_parts.append(f"onset_speed={first['speed_after']:.1f}px/ms")
            if first["n_tracking_losses"] > 3:
                evidence_parts.append(f"tracking_losses={first['n_tracking_losses']}")
            evidence = "+".join(evidence_parts) if evidence_parts else "metrics"
        else:
            evidence = "—"
        lines.append(f"{source:<25} {data['count']:>8} {share:>9.1f}% {evidence:>20}")

    lines.append("-" * 72)
    lines.append("")

    if sorted_sources:
        top_source, top_data = sorted_sources[0]
        top_share = (top_data["path_length"] / total_path * 100) if total_path > 0 else 0.0
        lines.append(f"DOMINANT NOISE SOURCE: {top_source} ({top_data['count']}/{total_strokes} strokes, {top_share:.1f}% of noisy path length)")
    else:
        lines.append("DOMINANT NOISE SOURCE: None (no strokes recorded)")

    lines.append("")
    lines.append("=" * 72)
    lines.append("END OF REPORT")
    lines.append("=" * 72)

    report_text = "\n".join(lines)

    # Write CSV if requested
    if output_path is not None:
        try:
            import csv
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "stroke_idx", "n_samples", "speed_before", "speed_after",
                    "path_before", "path_after", "pinch_deriv_before",
                    "pinch_deriv_after", "lag_onset_threshold", "n_tracking_losses",
                    "tracking_reasons", "noise_source"
                ])
                for r in stroke_results:
                    writer.writerow([
                        r["stroke_idx"], r["n_samples"], r["speed_before"],
                        r["speed_after"], r["path_before"], r["path_after"],
                        r["pinch_derivative_before"], r["pinch_derivative_after"],
                        r["lag_onset_to_threshold"], r["n_tracking_losses"],
                        r["tracking_reasons"], r["noise_source"]
                    ])
            report_text += f"\n  CSV report written to: {output_path}"
        except Exception as e:
            report_text += f"\n  WARNING: could not write CSV: {e}"

    return report_text
def tracking_quality_flags(samples: List[StrokeSample]) -> Dict[str, any]:
    """Count tracking-quality flags within a stroke segment."""
    reasons_counts = defaultdict(int)
    for s in samples:
        if s.reason != Reason.OK and s.reason is not None:
            reasons_counts[s.reason.value] += 1

    return {"n_tracking_losses": sum(reasons_counts.values()), "reasons": dict(reasons_counts)}
def word_gap_analysis(samples: List[StrokeSample], word_boundaries: List[float]) -> Dict[str, any]:
    """Analyze word-gap crossings while the trigger is held.

    Args:
        samples: all samples from a session
        word_boundaries: timestamps where each word starts (ms)

    Returns dict with counts of gap crossings while trigger held.
    """
    if not samples or not word_boundaries:
        return {"n_gaps_held": 0, "n_gaps_released": 0}

    ts = np.array([s.timestamp for s in samples])
    triggers = np.array([1.0 if s.trigger else 0.0 for s in samples])

    n_gaps_held = 0
    n_gaps_released = 0

    for i in range(len(word_boundaries) - 1):
        t_start = word_boundaries[i]
        t_end = word_boundaries[i + 1]

        mask = (ts > t_start) & (ts < t_end)
        if not np.any(mask):
            continue

        gap_samples = np.where(mask)[0]
        gap_triggers = triggers[gap_samples]

        if np.any(gap_triggers > 0.5):
            n_gaps_held += 1
        else:
            n_gaps_released += 1

    return {"n_gaps_held": int(n_gaps_held), "n_gaps_released": int(n_gaps_released)}