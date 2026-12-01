"""Four-step calibration in normalized, mirrored-capture XY coordinates.

RMS measures image-position variation, including detector noise; it is not a
medical tremor assessment. Timestamps, validity and points are supplied by the
caller so the analysis is deterministic and independently testable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from enum import Enum
import json
from pathlib import Path
import numpy as np


class CalibrationStep(str, Enum):
    ACQUIRE = "Acquire"
    HOLD = "Steady hold"
    REACH = "Trace reach box"
    SAVE = "Review and save"
    DONE = "Saved"


class CalibrationWizard:
    def __init__(self, config):
        self.config = config
        self.step = CalibrationStep.ACQUIRE
        self.samples = deque(maxlen=config.calibration_samples)
        self.hold_start = None
        self.anchor = None
        self.last_timestamp = None
        self.jitter = None
        self.rms_xy = None
        self.hold_duration = None
        self.trace_min = None
        self.trace_max = None
        self.trace_count = 0
        self.trace_points = []
        self.reach_box = None
        self.reach_quad = None
        self.message = "Step 1/4: Select your fingertip and place it inside the green guide."

    def reset_hold(self, message):
        self.samples.clear()
        self.anchor = None
        self.hold_start = None
        self.message = message

    def update(self, track):
        if self.step in (CalibrationStep.SAVE, CalibrationStep.DONE):
            return
        t = track.timestamp
        fresh = (np.isfinite(t) and (self.last_timestamp is None or
                 0 < t - self.last_timestamp <= self.config.stale_ms / 1000))
        if np.isfinite(t) and (self.last_timestamp is None or t > self.last_timestamp):
            self.last_timestamp = t
        if not track.valid or not fresh or track.point_xy is None:
            if self.step == CalibrationStep.HOLD:
                self.reset_hold("Step 2/4: Tracking interrupted. Hold steady again for 2 seconds.")
            elif self.step == CalibrationStep.REACH:
                self.message = "Step 3/4: Tracking interrupted. Reacquire your hand, then continue tracing."
            return
        p = np.asarray(track.point_xy, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            self.reset_hold("Keep the selected fingertip inside the camera frame.")
            return
        x0, y0, x1, y1 = self.config.calibration_guide
        inside = x0 <= p[0] <= x1 and y0 <= p[1] <= y1
        if self.step == CalibrationStep.ACQUIRE:
            if inside:
                self.step = CalibrationStep.HOLD
                self.hold_start, self.anchor = t, p.copy()
                self.message = "Step 2/4: Hold steady for 2 seconds."
            return
        if self.step == CalibrationStep.HOLD:
            if not inside:
                self.reset_hold("Step 2/4: Return to the green guide and hold steady.")
                return
            if self.hold_start is None:
                self.hold_start, self.anchor = t, p.copy()
            if np.linalg.norm(p - self.anchor) > self.config.calibration_hold_radius:
                self.reset_hold("Step 2/4: Slow down. Hold your fingertip still to restart the measurement.")
                return
            self.samples.append((t, tuple(p)))
            duration = t - self.hold_start
            self.message = f"Step 2/4: Hold steady — {min(duration, self.config.calibration_hold_seconds):.1f}s / {self.config.calibration_hold_seconds:.1f}s, {len(self.samples)}/{self.config.calibration_samples} samples."
            if duration + 1e-9 >= self.config.calibration_hold_seconds and len(self.samples) == self.config.calibration_samples:
                xy = np.asarray([point for _, point in self.samples])
                residual = xy - xy.mean(axis=0)
                self.rms_xy = np.sqrt(np.mean(residual ** 2, axis=0))
                self.jitter = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
                self.hold_duration = duration
                self.step = CalibrationStep.REACH
                self.message = f"Step 3/4: RMS jitter {self.jitter:.6f}. Trace all four edges of your comfortable writing rectangle, then click Finish trace."
        elif self.step == CalibrationStep.REACH:
            self.trace_min = p.copy() if self.trace_min is None else np.minimum(self.trace_min, p)
            self.trace_max = p.copy() if self.trace_max is None else np.maximum(self.trace_max, p)
            self.trace_points.append((float(p[0]), float(p[1])))
            self.trace_count += 1
            self.message = f"Step 3/4: Trace your comfortable rectangle ({self.trace_count} samples), then click Finish trace."

    def finish_trace(self):
        if self.step != CalibrationStep.REACH:
            raise ValueError("Complete the steady hold before tracing")
        if self.trace_count < self.config.calibration_min_trace_samples or self.trace_min is None:
            raise ValueError("Trace the rectangle for more frames before continuing")
        if np.any(self.trace_max - self.trace_min < self.config.calibration_min_reach):
            raise ValueError("Trace a rectangle spanning at least 10% of the frame in both directions")
        self.reach_box = tuple(map(float, (*self.trace_min, *self.trace_max)))
        from airwrite.filters import extract_quad_from_points
        self.reach_quad = extract_quad_from_points(
            self.trace_points,
            min_span=max(0.20, float(self.config.calibration_min_reach)),
        )
        replace(self.config, reach_box=self.reach_box, reach_quad=self.reach_quad).validate()
        self.step = CalibrationStep.SAVE
        self.message = f"Step 4/4: RMS {self.jitter:.6f}; reach box {tuple(round(v, 3) for v in self.reach_box)}. Click Save setup."

    def save(self, path=None):
        if self.step != CalibrationStep.SAVE:
            raise ValueError("Complete all calibration steps before saving")
        target = Path(path or self.config.setup_file)
        settings = tuned_config(self.config, self.jitter, self.reach_box)
        payload = {"version": 1, "coordinate_space": "mirrored_capture",
                   "pen_finger": settings.pen_finger, "trigger_mode": settings.trigger_mode,
                   "reach_box": self.reach_box, "rms_jitter": self.jitter,
                   "rms_x": float(self.rms_xy[0]), "rms_y": float(self.rms_xy[1]),
                   "sample_count": len(self.samples), "hold_duration_seconds": self.hold_duration,
                   "samples": [{"timestamp": t, "x": p[0], "y": p[1]} for t, p in self.samples],
                   "min_cutoff": settings.min_cutoff, "beta": settings.beta,
                   "d_cutoff": settings.d_cutoff}
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(target)
        self.step = CalibrationStep.DONE
        self.message = f"Saved {target}. Release the trigger before writing."
        return settings


def tuned_config(config, rms_jitter, reach_box):
    """Normalized 2D RMS controls the base cutoff; speed gain stays explicit."""
    if not np.isfinite(rms_jitter) or rms_jitter < 0:
        raise ValueError("RMS jitter must be a finite nonnegative value")
    if rms_jitter > config.tremor_high:
        cutoff = config.cutoff_stabilized
    elif rms_jitter <= config.tremor_steady:
        cutoff = config.cutoff_responsive
    else:
        fraction = (rms_jitter - config.tremor_steady) / (config.tremor_high - config.tremor_steady)
        cutoff = config.cutoff_responsive + fraction * (config.cutoff_stabilized - config.cutoff_responsive)
    return replace(config, reach_box=tuple(reach_box), min_cutoff=cutoff).validate()


def load_setup(config, path=None):
    """Read a measured setup; invalid files fail explicitly instead of silently applying."""
    data = json.loads(Path(path or config.setup_file).read_text(encoding="utf-8"))
    if data.get("version") != 1 or data.get("coordinate_space") != "mirrored_capture":
        raise ValueError("Unsupported calibration version or coordinate convention")
    if data.get("sample_count") != config.calibration_samples or data.get("hold_duration_seconds", 0) + 1e-9 < config.calibration_hold_seconds:
        raise ValueError("Setup lacks the required steady-hold measurement")
    configured = replace(config, pen_finger=data["pen_finger"], trigger_mode=data["trigger_mode"],
                         beta=float(data["beta"]), d_cutoff=float(data["d_cutoff"]))
    return tuned_config(configured, float(data["rms_jitter"]), data["reach_box"])
