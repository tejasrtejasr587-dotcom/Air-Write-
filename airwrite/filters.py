"""Timestamp-driven One-Euro filters in mirrored-capture canvas coordinates."""
from __future__ import annotations

import math
from .config import Config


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
    def __init__(self, config: Config):
        self.x, self.y = OneEuro(config), OneEuro(config)

    def reset(self) -> None:
        self.x.reset()
        self.y.reset()

    def update(self, point, timestamp: float) -> tuple[float, float]:
        return self.x.update(float(point[0]), timestamp), self.y.update(float(point[1]), timestamp)


def map_reach(point, config: Config) -> tuple[float, float]:
    """Map already-mirrored capture coordinates; never invert x here.

    Applies X/Y gain (sensitivity) after clamping to the reach box. Higher
    gain makes a smaller hand movement cover more canvas distance. Gains are
    linked by default (gain_y follows gain_x).
    """
    x0, y0, x1, y1 = config.reach_box
    x = min(max(float(point[0]), x0), x1)
    y = min(max(float(point[1]), y0), y1)
    gx = config.gain_x
    gy = config.gain_y if not config.linked_gain else config.gain_x
    cx = (x - x0) / (x1 - x0) * (config.canvas_width - 1)
    cy = (y - y0) / (y1 - y0) * (config.canvas_height - 1)
    # Apply gain around the center of the canvas so the mapping stays centered.
    cx_mid = (config.canvas_width - 1) / 2.0
    cy_mid = (config.canvas_height - 1) / 2.0
    return (cx_mid + (cx - cx_mid) * gx,
            cy_mid + (cy - cy_mid) * gy)


def preview_point(point, mirror: bool) -> tuple[float, float]:
    """Compatibility helper: preview and detection now share capture coordinates."""
    return float(point[0]), float(point[1])
