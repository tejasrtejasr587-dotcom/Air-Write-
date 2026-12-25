"""Filtered samples remain immutable; only finished-stroke rendering is smoothed."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .config import Config


def smooth_path(points, config: Config) -> np.ndarray:
    raw = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(raw) < 3:
        return raw.copy()
    # Remove consecutive duplicates only from the rendering copy (zero knot spans).
    p = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > np.finfo(float).eps]]
    if len(p) < 3:
        return p
    segments = np.diff(p, axis=0)
    cosines = np.sum(segments[:-1] * segments[1:], axis=1) / (
        np.linalg.norm(segments[:-1], axis=1) * np.linalg.norm(segments[1:], axis=1))
    turns = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    corners = np.flatnonzero(turns >= config.corner_degrees) + 1
    cuts = [0, *corners, len(p) - 1]
    output = []
    for first, last in zip(cuts, cuts[1:]):
        run = p[first:last + 1]
        padded = np.vstack((2 * run[0] - run[1], run, 2 * run[-1] - run[-2]))
        for i in range(len(run) - 1):
            p0, p1, p2, p3 = padded[i:i + 4]
            # Centripetal Catmull-Rom: knots advance by sqrt(Euclidean distance).
            knots = np.r_[0.0, np.cumsum(np.sqrt(np.linalg.norm(
                np.diff(padded[i:i + 4], axis=0), axis=1)))]
            t0, t1, t2, t3 = knots
            u = np.linspace(0, 1, config.spline_samples + 1)[:, None]
            t = t1 + u * (t2 - t1)
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            curve = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
            chord = (1 - u) * p1 + u * p2
            delta = curve - chord
            lengths = np.linalg.norm(delta, axis=1, keepdims=True)
            # Limit against the SAME source segment, not an arbitrary nearby part
            # of the glyph. Linear interpolation of these offsets stays bounded too.
            scale = np.minimum(1, config.max_deviation_px / np.maximum(lengths, np.finfo(float).eps))
            curve = chord + delta * scale
            curve[0], curve[-1] = p1, p2  # exact original vertices, including corners
            output.extend(curve[:-1])
    output.append(p[-1])
    return np.asarray(output)


@dataclass(frozen=True)
class Stroke:
    points: tuple[tuple[float, float], ...]

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(np.asarray(self.points), axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0

    def is_dot(self, config: Config) -> bool:
        return len(self.points) == 1 or self.length < config.dot_length_px


def smooth_live_quadratic_path(points, samples_per_segment: int = 6) -> np.ndarray:
    """Smooth active in-progress stroke via midpoint quadratic Bezier curves."""
    raw = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(raw)
    if n < 3:
        return raw.copy()
    out = [raw[0]]
    segs = max(2, int(samples_per_segment))
    for i in range(1, n - 1):
        p0 = out[-1] if i == 1 else 0.5 * (raw[i - 1] + raw[i])
        ctrl = raw[i]
        p2 = 0.5 * (raw[i] + raw[i + 1])
        for k in range(1, segs + 1):
            t = k / segs
            inv = 1.0 - t
            pt = (inv * inv) * p0 + (2.0 * inv * t) * ctrl + (t * t) * p2
            out.append(pt)
    out.append(raw[-1])
    return np.asarray(out)


def draw_stroke(image: np.ndarray, stroke: Stroke, config: Config, finished=True):
    if not stroke.points:
        return
    # Fixed-point OpenCV coordinates preserve subpixel centers and half-pixel radii.
    shift = 8
    unit = 1 << shift
    if stroke.is_dot(config):
        center = tuple(np.rint(np.asarray(stroke.points[0]) * unit).astype(int))
        cv2.circle(image, center, round(config.pen_width / 2 * unit), config.ink_bgr,
                   -1, cv2.LINE_AA, shift=shift)
        return
    points = smooth_path(stroke.points, config) if finished else smooth_live_quadratic_path(stroke.points)
    fixed = np.rint(points * unit).astype(np.int32).reshape(-1, 1, 2)
    width = max(1, round(config.pen_width))
    cv2.polylines(image, [fixed], False, config.ink_bgr, width, cv2.LINE_AA, shift=shift)


class Canvas:
    def __init__(self, config: Config):
        self.config = config
        self.strokes: list[Stroke] = []
        self.redo_strokes: list[Stroke] = []
        self.active: list[tuple[float, float]] | None = None
        self._rebuild()

    def _rebuild(self):
        self.committed = np.full((self.config.canvas_height, self.config.canvas_width, 3),
                                 self.config.background_bgr, dtype=np.uint8)
        for stroke in self.strokes:
            draw_stroke(self.committed, stroke, self.config)

    def start(self):
        self.end()
        self.active = []

    def append(self, point):
        if self.active is None:
            raise RuntimeError("No active stroke")
        px, py = float(point[0]), float(point[1])
        if self.active:
            min_d = float(getattr(self.config, "min_point_dist_px", 0.0) or 0.0)
            if min_d > 0.0:
                lx, ly = self.active[-1]
                if float(np.hypot(px - lx, py - ly)) < min_d:
                    return
        self.active.append((px, py))

    def end(self):
        if self.active:
            stroke = Stroke(tuple(self.active))
            self.strokes.append(stroke)
            self.redo_strokes.clear()
            draw_stroke(self.committed, stroke, self.config)
        self.active = None

    def undo(self):
        self.end()
        if self.strokes:
            self.redo_strokes.append(self.strokes.pop())
            self._rebuild()

    def redo(self):
        self.end()
        if self.redo_strokes:
            stroke = self.redo_strokes.pop()
            self.strokes.append(stroke)
            draw_stroke(self.committed, stroke, self.config)

    def clear(self):
        self.active = None
        self.strokes.clear()
        self.redo_strokes.clear()
        self._rebuild()

    def render(self):
        image = self.committed.copy()
        if self.active:
            draw_stroke(image, Stroke(tuple(self.active)), self.config, finished=False)
        return image

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), self.render()):
            raise OSError(f"Could not save {path}")
