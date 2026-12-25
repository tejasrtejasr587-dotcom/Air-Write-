"""Aspect-preserving uniform arc-length kinematic + 2D ink feature extraction.

Pure NumPy + stdlib ONLY (zero GUI/OpenCV deps) so headless training and
real-time CPU inference both run comfortably under a few milliseconds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from core.smoothing import trim_retraction_hooks


DEFAULT_RESAMPLE_N = 48
RASTER_SIZE = 32
GEOMETRY_KEYS: tuple[str, ...] = (
    "aspect_ratio",
    "stroke_count",
    "loop_closure_ratio",
    "enclosed_area_norm",
    "circularity",
    "angular_sweep_abs",
    "net_winding",
    "h_crossings",
    "v_crossings",
    "start_quad_x",
    "start_quad_y",
    "end_quad_x",
    "end_quad_y",
    "max_sharp_turn",
)

StrokePoints = list[tuple[float, float]]


def _as_strokes(raw_strokes: Sequence[Any]) -> list[StrokePoints]:
    """Accept either list[stroke] or a single flat list of (x, y) points."""
    if not raw_strokes:
        return []
    first = raw_strokes[0]
    if isinstance(first, (tuple, list, np.ndarray)) and len(first) >= 2 and isinstance(first[0], (int, float, np.number)):
        pts = [(float(p[0]), float(p[1])) for p in raw_strokes if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))]
        return [pts] if pts else []
    out: list[StrokePoints] = []
    for s in raw_strokes:
        if not s:
            continue
        pts = [(float(p[0]), float(p[1])) for p in s if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))]
        if pts:
            out.append(pts)
    return out


def _stroke_arc_lengths(pts: Sequence[tuple[float, float]]) -> np.ndarray:
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg)))


def _resample_single(pts: StrokePoints, m: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] == 1 or m <= 1:
        return np.repeat(arr[:1], max(1, m), axis=0)
    cum = _stroke_arc_lengths(pts)
    total = float(cum[-1])
    if total <= 1e-8:
        return np.repeat(arr[:1], m, axis=0)
    targets = np.linspace(0.0, total, m)
    xs = np.interp(targets, cum, arr[:, 0])
    ys = np.interp(targets, cum, arr[:, 1])
    return np.column_stack((xs, ys))


def resample_arc_length(raw_strokes: Sequence[Any], n: int = DEFAULT_RESAMPLE_N) -> tuple[np.ndarray, np.ndarray]:
    """Resample multi-stroke input to exactly ``n`` points by uniform arc length.

    Returns ``(points_xy [n, 2], pen_state [n])`` where ``pen_state`` is 1.0 on
    drawn points and 0.0 at stroke-transition boundaries.
    """
    strokes = _as_strokes(raw_strokes)
    if not strokes:
        return np.zeros((n, 2), dtype=np.float64), np.zeros(n, dtype=np.float64)

    lengths = [float(_stroke_arc_lengths(s)[-1]) for s in strokes]
    total_len = sum(lengths)
    k = len(strokes)
    if total_len <= 1e-8:
        p0 = np.asarray(strokes[0][0], dtype=np.float64)
        return np.repeat(p0[None, :], n, axis=0), np.ones(n, dtype=np.float64)

    if k == 1:
        return _resample_single(strokes[0], n), np.ones(n, dtype=np.float64)

    # Allocate samples proportionally to arc length (minimum 2 points per stroke if room).
    alloc = [max(2 if n >= 2 * k else 1, int(round(n * (ln / total_len)))) for ln in lengths]
    while sum(alloc) > n:
        idx = int(np.argmax(alloc))
        if alloc[idx] <= 1:
            break
        alloc[idx] -= 1
    while sum(alloc) < n:
        idx = int(np.argmax(lengths))
        alloc[idx] += 1

    pts_list: list[np.ndarray] = []
    pen_list: list[np.ndarray] = []
    for s_idx, (s, m) in enumerate(zip(strokes, alloc)):
        pts_list.append(_resample_single(s, m))
        pen = np.ones(m, dtype=np.float64)
        if s_idx > 0 and m > 0:
            pen[0] = 0.0
        pen_list.append(pen)
    return np.vstack(pts_list)[:n], np.concatenate(pen_list)[:n]


def normalize_aspect_preserving(raw_strokes: Sequence[Any]) -> tuple[list[StrokePoints], dict[str, float]]:
    """Center and scale by max(width, height) so thin letters keep true aspect ratio."""
    strokes = _as_strokes(raw_strokes)
    if not strokes:
        return [], {"cx": 0.0, "cy": 0.0, "w": 0.0, "h": 0.0, "scale": 1.0}
    all_pts = np.vstack([np.asarray(s, dtype=np.float64) for s in strokes])
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    w = float(hi[0] - lo[0])
    h = float(hi[1] - lo[1])
    cx = float((lo[0] + hi[0]) * 0.5)
    cy = float((lo[1] + hi[1]) * 0.5)
    scale = max(w, h, 1e-6)
    norm_strokes = [[((p[0] - cx) / scale, (p[1] - cy) / scale) for p in s] for s in strokes]
    return norm_strokes, {"cx": cx, "cy": cy, "w": w, "h": h, "scale": scale}


def _compute_kinematic_array(pts: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Build (N, 9): [x, y, dx, dy, sin(theta), cos(theta), turning_angle, curvature, pen_state]."""
    n = pts.shape[0]
    out = np.zeros((n, 9), dtype=np.float32)
    out[:, 0:2] = pts.astype(np.float32)
    out[:, 8] = pen.astype(np.float32)
    if n < 2:
        return out

    diffs = np.zeros_like(pts)
    diffs[1:] = pts[1:] - pts[:-1]
    diffs[0] = diffs[1]
    # Zero tangent jumps across pen-up transitions.
    diffs[pen < 0.5] = 0.0
    norms = np.hypot(diffs[:, 0], diffs[:, 1])
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    ux = np.where(norms > 1e-8, diffs[:, 0] / safe_norms, 0.0)
    uy = np.where(norms > 1e-8, diffs[:, 1] / safe_norms, 0.0)

    out[:, 2] = diffs[:, 0].astype(np.float32)
    out[:, 3] = diffs[:, 1].astype(np.float32)
    out[:, 4] = uy.astype(np.float32)  # sin(theta)
    out[:, 5] = ux.astype(np.float32)  # cos(theta)

    # Signed turning angle in [-pi, pi] normalized to [-1, 1] and curvature proxy.
    turns = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        if pen[i] < 0.5 or pen[i + 1] < 0.5 or norms[i] <= 1e-8 or norms[i + 1] <= 1e-8:
            continue
        cross = ux[i] * uy[i + 1] - uy[i] * ux[i + 1]
        dot = ux[i] * ux[i + 1] + uy[i] * uy[i + 1]
        turns[i] = math.atan2(cross, dot)
    out[:, 6] = (turns / math.pi).astype(np.float32)
    seg_len = np.where(norms > 1e-4, norms, 1e-4)
    out[:, 7] = np.clip(turns / (seg_len * 20.0 + 1e-3), -1.5, 1.5).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_kinematic_sequence(raw_strokes: Sequence[Any], n: int = DEFAULT_RESAMPLE_N) -> np.ndarray:
    """Return normalized (n, 9) kinematic sequence preserving true aspect ratio."""
    norm_strokes, _ = normalize_aspect_preserving(raw_strokes)
    pts, pen = resample_arc_length(norm_strokes, n=n)
    return _compute_kinematic_array(pts, pen)


def _count_crossings(norm_strokes: list[StrokePoints], axis: int, levels: tuple[float, ...]) -> float:
    total = 0.0
    for lv in levels:
        c = 0
        for s in norm_strokes:
            for i in range(1, len(s)):
                a = s[i - 1][axis] - lv
                b = s[i][axis] - lv
                if (a <= 0.0 < b) or (b <= 0.0 < a):
                    c += 1
        total += c
    return total / max(1, len(levels))


def extract_global_geometry(raw_strokes: Sequence[Any]) -> dict[str, float]:
    """Compute closure, circularity, aspect ratio, winding, crossings & start/end descriptors."""
    norm_strokes, meta = normalize_aspect_preserving(raw_strokes)
    if not norm_strokes:
        return {k: 0.0 for k in GEOMETRY_KEYS}

    primary = max(norm_strokes, key=lambda s: float(_stroke_arc_lengths(s)[-1]))
    prim_len = float(_stroke_arc_lengths(primary)[-1])
    w, h = meta["w"], meta["h"]
    aspect_ratio = min(5.0, w / max(h, 1e-6)) if h > 1e-6 else (5.0 if w > 1e-6 else 1.0)

    if prim_len > 1e-6 and len(primary) >= 2:
        end_start = math.hypot(primary[-1][0] - primary[0][0], primary[-1][1] - primary[0][1])
        closure_ratio = min(1.0, end_start / prim_len)
    else:
        closure_ratio = 0.0

    # Shoelace area + isoperimetric circularity (4*pi*A / P^2) on closed primary path.
    area_abs = 0.0
    circularity = 0.0
    if len(primary) >= 3 and prim_len > 1e-6:
        arr = np.asarray(primary, dtype=np.float64)
        x, y = arr[:, 0], arr[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        area_abs = abs(signed_area)
        # Compensate perimeter with closing chord when slightly open (e.g. 15%-open 'o').
        close_chord = math.hypot(primary[-1][0] - primary[0][0], primary[-1][1] - primary[0][1])
        eff_perim = prim_len + (close_chord if closure_ratio <= 0.28 else 0.0)
        circularity = min(1.0, (4.0 * math.pi * area_abs) / max(eff_perim * eff_perim, 1e-8))
        # Dampen fake area on widely open curves (c, U, V, J).
        if closure_ratio > 0.30:
            circularity *= max(0.0, 1.0 - (closure_ratio - 0.30) / 0.45)

    # Heading sweep & signed winding on resampled primary stroke (handles CW vs CCW).
    sweep_abs = 0.0
    net_winding = 0.0
    max_turn = 0.0
    if len(primary) >= 3 and prim_len > 1e-6:
        p_res = _resample_single(primary, 32)
        d = np.diff(p_res, axis=0)
        ln = np.hypot(d[:, 0], d[:, 1])
        valid = ln > 1e-6
        if np.sum(valid) >= 2:
            ux = d[valid, 0] / ln[valid]
            uy = d[valid, 1] / ln[valid]
            turns = np.arctan2(ux[:-1] * uy[1:] - uy[:-1] * ux[1:], ux[:-1] * ux[1:] + uy[:-1] * uy[1:])
            sweep_abs = float(np.sum(np.abs(turns))) / (2.0 * math.pi)
            net_winding = float(np.sum(turns)) / (2.0 * math.pi)
            max_turn = float(np.max(np.abs(turns))) / math.pi

    levels = (-0.25, 0.0, 0.25)
    h_cross = _count_crossings(norm_strokes, axis=1, levels=levels)
    v_cross = _count_crossings(norm_strokes, axis=0, levels=levels)

    start_pt = norm_strokes[0][0]
    end_pt = norm_strokes[-1][-1]

    return {
        "aspect_ratio": round(float(aspect_ratio), 5),
        "stroke_count": float(len(norm_strokes)),
        "loop_closure_ratio": round(float(closure_ratio), 5),
        "enclosed_area_norm": round(float(min(1.0, area_abs * 4.0)), 5),
        "circularity": round(float(circularity), 5),
        "angular_sweep_abs": round(float(min(3.0, sweep_abs)), 5),
        "net_winding": round(float(max(-2.0, min(2.0, net_winding))), 5),
        "h_crossings": round(float(min(4.0, h_cross)), 5),
        "v_crossings": round(float(min(4.0, v_cross)), 5),
        "start_quad_x": round(float(start_pt[0]), 5),
        "start_quad_y": round(float(start_pt[1]), 5),
        "end_quad_x": round(float(end_pt[0]), 5),
        "end_quad_y": round(float(end_pt[1]), 5),
        "max_sharp_turn": round(float(max_turn), 5),
    }


def geometry_vector(geom: dict[str, float]) -> np.ndarray:
    return np.asarray([float(geom.get(k, 0.0)) for k in GEOMETRY_KEYS], dtype=np.float32)


def rasterize_ink_32x32(raw_strokes: Sequence[Any], size: int = RASTER_SIZE) -> np.ndarray:
    """Pure-NumPy antialiased aspect-preserving 32x32 ink raster in [0, 1] (<0.4 ms)."""
    norm_strokes, _ = normalize_aspect_preserving(raw_strokes)
    canvas = np.zeros((size, size), dtype=np.float32)
    if not norm_strokes:
        return canvas

    pad = 4.0
    span = float(size - 1) - 2.0 * pad
    sigma2 = 2.0 * (1.25 ** 2)
    r_pad = 4

    for s in norm_strokes:
        # Downsample very dense strokes for fast bbox rasterization with identical visual density.
        pts = _resample_single(s, min(len(s), 28)) if len(s) > 28 else np.asarray(s, dtype=np.float64)
        px = (pts[:, 0] + 0.5) * span + pad
        py = (pts[:, 1] + 0.5) * span + pad
        if len(px) == 1:
            ix0 = max(0, int(math.floor(px[0])) - r_pad)
            ix1 = min(size, int(math.ceil(px[0])) + r_pad + 1)
            iy0 = max(0, int(math.floor(py[0])) - r_pad)
            iy1 = min(size, int(math.ceil(py[0])) + r_pad + 1)
            if ix0 < ix1 and iy0 < iy1:
                yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
                d2 = (xx - float(px[0])) ** 2 + (yy - float(py[0])) ** 2
                canvas[iy0:iy1, ix0:ix1] = np.maximum(canvas[iy0:iy1, ix0:ix1], np.exp(-d2 / sigma2))
            continue
        for i in range(len(px) - 1):
            x0, y0, x1, y1 = float(px[i]), float(py[i]), float(px[i + 1]), float(py[i + 1])
            ix0 = max(0, int(math.floor(min(x0, x1))) - r_pad)
            ix1 = min(size, int(math.ceil(max(x0, x1))) + r_pad + 1)
            iy0 = max(0, int(math.floor(min(y0, y1))) - r_pad)
            iy1 = min(size, int(math.ceil(max(y0, y1))) + r_pad + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            if l2 <= 1e-6:
                d2 = (xx - x0) ** 2 + (yy - y0) ** 2
            else:
                t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / l2, 0.0, 1.0)
                d2 = (xx - (x0 + t * dx)) ** 2 + (yy - (y0 + t * dy)) ** 2
            canvas[iy0:iy1, ix0:ix1] = np.maximum(canvas[iy0:iy1, ix0:ix1], np.exp(-d2 / sigma2))

    canvas[canvas < 0.03] = 0.0
    mx = float(canvas.max())
    if mx > 1e-6:
        canvas /= mx
    return canvas


@dataclass(frozen=True)
class CharacterFeatures:
    kinematics: np.ndarray
    kinematics_reversed: np.ndarray
    geometry: dict[str, float]
    geom_vec: np.ndarray
    raster: np.ndarray
    raw_strokes: list[StrokePoints]
    cleaned_strokes: list[StrokePoints]
    removed_hooks: list[dict[str, Any]]


def extract_character_features(
    raw_strokes: Sequence[Any],
    *,
    n: int = DEFAULT_RESAMPLE_N,
    trim_hooks: bool = True,
) -> CharacterFeatures:
    """Clean optional onset/exit retraction hooks and extract full dual-stream features."""
    strokes = _as_strokes(raw_strokes)
    cleaned: list[StrokePoints] = []
    removed_all: list[dict[str, Any]] = []
    for idx, s in enumerate(strokes):
        if trim_hooks and len(s) >= 5:
            kept, _st, _en, rem = trim_retraction_hooks(s)
            cleaned.append(kept)
            for r in rem:
                removed_all.append({**r, "stroke_index": idx})
        else:
            cleaned.append(s)

    norm_strokes, _ = normalize_aspect_preserving(cleaned)
    pts, pen = resample_arc_length(norm_strokes, n=n)
    kin = _compute_kinematic_array(pts, pen)

    rev_strokes = [list(reversed(s)) for s in reversed(norm_strokes)]
    r_pts, r_pen = resample_arc_length(rev_strokes, n=n)
    kin_rev = _compute_kinematic_array(r_pts, r_pen)

    geom = extract_global_geometry(cleaned)
    gvec = geometry_vector(geom)
    raster = rasterize_ink_32x32(cleaned, size=RASTER_SIZE)
    return CharacterFeatures(
        kinematics=kin,
        kinematics_reversed=kin_rev,
        geometry=geom,
        geom_vec=gvec,
        raster=raster,
        raw_strokes=strokes,
        cleaned_strokes=cleaned,
        removed_hooks=removed_all,
    )
