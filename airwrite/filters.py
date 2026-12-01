"""Timestamp-driven One-Euro filters, planar 4-point homography & depth compensation."""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from .config import Config


def validate_homography_quad(
    quad: Any,
    *,
    min_span: float = 0.20,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Validate convex 4-corner quad ordered (TL, TR, BR, BL) inside [0, 1]^2."""
    if quad is None or len(quad) != 4:
        raise ValueError("reach_quad must contain exactly 4 corners (TL, TR, BR, BL)")
    pts: list[tuple[float, float]] = []
    for p in quad:
        if len(p) != 2:
            raise ValueError("Each reach_quad corner must be a (x, y) pair")
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)) or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"reach_quad corner out of [0,1] bounds: {p!r}")
        pts.append((x, y))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if (max(xs) - min(xs)) < min_span or (max(ys) - min(ys)) < min_span:
        raise ValueError(f"reach_quad must span >= {min_span:.2f} in both axes")

    tl, tr, br, bl = pts
    if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        raise ValueError("reach_quad corners must follow (TL, TR, BR, BL) ordering")

    # Verify strict convexity & non-degenerate area via cross-product sign consistency
    signs: list[int] = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= 1e-6:
            raise ValueError("reach_quad corners are collinear / degenerate")
        signs.append(1 if cross > 0 else -1)
    if len(set(signs)) != 1:
        raise ValueError("reach_quad must form a convex quadrilateral")
    return tl, tr, br, bl


def extract_quad_from_points(
    points: list[tuple[float, float]] | np.ndarray,
    *,
    min_span: float = 0.20,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """Derive extreme (TL, TR, BR, BL) corners from reach trace points; return None if non-convex."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 2:
        return None
    s = arr[:, 0] + arr[:, 1]
    d = arr[:, 0] - arr[:, 1]
    tl = tuple(map(float, arr[int(np.argmin(s)), :2]))
    tr = tuple(map(float, arr[int(np.argmax(d)), :2]))
    br = tuple(map(float, arr[int(np.argmax(s)), :2]))
    bl = tuple(map(float, arr[int(np.argmin(d)), :2]))
    try:
        return validate_homography_quad((tl, tr, br, bl), min_span=min_span)
    except ValueError:
        return None


def compute_homography_matrix(
    quad: Any,
    canvas_width: int,
    canvas_height: int,
) -> np.ndarray:
    """Compute 3x3 planar perspective matrix mapping normalized quad onto canvas pixels."""
    import cv2

    tl, tr, br, bl = validate_homography_quad(quad, min_span=0.05)
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    w = max(1.0, float(canvas_width - 1))
    h = max(1.0, float(canvas_height - 1))
    dst = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def depth_gain_scale(
    palm_scale: float | None,
    baseline_palm_scale: float,
    bounds: tuple[float, float] = (0.75, 1.35),
) -> float:
    """Bounded gentle depth gain compensation from ||p9 - p0|| relative to calibration baseline."""
    if baseline_palm_scale <= 0.0 or palm_scale is None or not math.isfinite(palm_scale) or palm_scale <= 1e-6:
        return 1.0
    lo, hi = float(bounds[0]), float(bounds[1])
    raw = float(baseline_palm_scale) / float(palm_scale)
    return max(lo, min(hi, raw))


class OneEuro:
    def __init__(self, config: Config):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.timestamp = None
        self.raw = self.value = self.derivative = 0.0

    @staticmethod
    def alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def update(self, value: float, timestamp: float) -> float:
        if not math.isfinite(value) or not math.isfinite(timestamp):
            raise ValueError("Filter samples must be finite")
        if self.timestamp is None:
            self.timestamp, self.raw, self.value = timestamp, value, value
            return value
        dt = timestamp - self.timestamp
        if dt <= 0:
            raise ValueError("Filter timestamps must strictly increase")
        derivative = (value - self.raw) / dt
        ad = self.alpha(self.config.d_cutoff, dt)
        self.derivative += ad * (derivative - self.derivative)
        cutoff = self.config.min_cutoff + self.config.beta * abs(self.derivative)
        self.value += self.alpha(cutoff, dt) * (value - self.value)
        self.raw, self.timestamp = value, timestamp
        return self.value


class OneEuro2D:
    """2D One-Euro filter with causal spike dampening and velocity-gated predictive lead."""

    def __init__(self, config: Config):
        self.config = config
        self.x, self.y = OneEuro(config), OneEuro(config)
        self._raw_hist: deque[tuple[float, float]] = deque(maxlen=3)
        self._last_step_norm: float = 0.0

    def reset(self) -> None:
        self.x.reset()
        self.y.reset()
        self._raw_hist.clear()
        self._last_step_norm = 0.0

    def update(self, point, timestamp: float) -> tuple[float, float]:
        px, py = float(point[0]), float(point[1])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(timestamp)):
            raise ValueError("Filter samples must be finite")

        # Causal 3-sample median spike guard: only dampens extreme isolated outliers (> 25 px & > 4x last step)
        in_x, in_y = px, py
        if getattr(self.config, "spike_guard_enabled", True) and len(self._raw_hist) >= 2:
            p_prev = self._raw_hist[-1]
            p_prev2 = self._raw_hist[-2]
            step_now = math.hypot(px - p_prev[0], py - p_prev[1])
            step_prev = math.hypot(p_prev[0] - p_prev2[0], p_prev[1] - p_prev2[1])
            floor_step = max(step_prev, self._last_step_norm, 6.0)
            if step_now > 25.0 and step_now > 4.5 * floor_step:
                # Causal outlier clamp: limit single-frame spike impulse toward previous trajectory
                in_x = 0.75 * p_prev[0] + 0.25 * px
                in_y = 0.75 * p_prev[1] + 0.25 * py
            self._last_step_norm = min(max(step_prev, 1.0), 120.0)
        self._raw_hist.append((px, py))

        fx = self.x.update(in_x, timestamp)
        fy = self.y.update(in_y, timestamp)

        # Velocity-gated predictive lead (0–25 ms, strictly 0 ms during stationary hold or beta==0)
        max_lead_ms = float(getattr(self.config, "predictive_lead_max_ms", 0.0) or 0.0)
        stat_speed = float(getattr(self.config, "stationary_lead_speed_px_s", 35.0) or 35.0)
        if max_lead_ms > 0.0 and len(self._raw_hist) >= 3 and self.config.beta > 0.0:
            vx = float(self.x.derivative)
            vy = float(self.y.derivative)
            speed = math.hypot(vx, vy)
            if speed > stat_speed:
                gain = min(1.0, (speed - stat_speed) / max(1.0, 450.0 - stat_speed))
                lead_s = (max_lead_ms * 0.001) * gain
                return fx + vx * lead_s, fy + vy * lead_s
        return fx, fy


def map_reach(point, config: Config, *, palm_scale: float | None = None) -> tuple[float, float]:
    """Map mirrored capture XY onto canvas pixels via 4-pt homography or legacy reach_box."""
    px, py = float(point[0]), float(point[1])
    gx = config.gain_x
    gy = config.gain_y if not config.linked_gain else config.gain_x
    d_scale = (
        depth_gain_scale(
            palm_scale,
            float(getattr(config, "baseline_palm_scale", 0.0) or 0.0),
            tuple(getattr(config, "depth_scale_bounds", (0.75, 1.35))),
        )
        if getattr(config, "depth_compensation_enabled", True)
        else 1.0
    )

    quad = getattr(config, "reach_quad", None)
    if quad is not None:
        mat = compute_homography_matrix(quad, config.canvas_width, config.canvas_height)
        vec = mat @ np.array([px, py, 1.0], dtype=np.float64)
        denom = vec[2] if abs(vec[2]) > 1e-9 else 1e-9
        cx = max(0.0, min(float(config.canvas_width - 1), float(vec[0] / denom)))
        cy = max(0.0, min(float(config.canvas_height - 1), float(vec[1] / denom)))
    else:
        x0, y0, x1, y1 = config.reach_box
        x = min(max(px, x0), x1)
        y = min(max(py, y0), y1)
        cx = (x - x0) / (x1 - x0) * (config.canvas_width - 1)
        cy = (y - y0) / (y1 - y0) * (config.canvas_height - 1)

    cx_mid = (config.canvas_width - 1) / 2.0
    cy_mid = (config.canvas_height - 1) / 2.0
    return (
        cx_mid + (cx - cx_mid) * gx * d_scale,
        cy_mid + (cy - cy_mid) * gy * d_scale,
    )


def preview_point(point, mirror: bool) -> tuple[float, float]:
    """Compatibility helper: preview and detection now share capture coordinates."""
    return float(point[0]), float(point[1])
