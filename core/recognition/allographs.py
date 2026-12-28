"""Allograph handling, sub-ms topology/kinematic DNA, 2-stage lookalike router & micro-judges.

Pure NumPy + stdlib ONLY (zero OpenCV/PyTorch/GUI dependencies). Designed for
Intel Core i3 CPU headroom (< 0.5 ms per glyph) and graceful CAP_ONLY degradation
(all kinematic cues derive strictly from 2D trajectory without requiring 21 landmarks).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import time
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. Allograph Sub-Class Registry & Offline Literacy Prompt Guides
# ---------------------------------------------------------------------------
ALLOGRAPH_CANONICAL_MAP: dict[str, str] = {
    "a__single_storey": "a",
    "a__double_storey": "a",
    "a__cursive_open": "a",
    "g__single_storey": "g",
    "g__double_storey": "g",
    "7__plain": "7",
    "7__crossed": "7",
    "z__plain": "z",
    "z__crossed": "z",
    "0__plain": "0",
    "0__slashed": "0",
    "I__serif": "I",
    "I__stick": "I",
}


def canonical_label(label: str | None) -> str:
    """Collapse internal allograph sub-class labels (e.g. 'a__single_storey') to canonical char."""
    txt = str(label or "").strip()
    if not txt:
        return ""
    if txt in ALLOGRAPH_CANONICAL_MAP:
        return ALLOGRAPH_CANONICAL_MAP[txt]
    if "__" in txt:
        return txt.split("__", 1)[0]
    return txt


# Offline accepted-shape hints, stroke cues, and single-line SVG paths (viewBox 0 0 100 100).
ALLOGRAPH_GUIDES: dict[str, dict[str, Any]] = {
    "a": {
        "display": "ɑ",
        "accepted": "ɑ | a",
        "hint": "Loop CCW, then straight down on the right edge.",
        "svg_paths": ["M66,34 C30,22 22,74 58,72 C68,70 68,42 66,32 L72,78"],
    },
    "g": {
        "display": "ɡ",
        "accepted": "ɡ | g",
        "hint": "Closed loop on line, drop below, curl tail left.",
        "svg_paths": ["M66,30 C32,20 26,64 60,60 C70,58 70,38 68,28 L68,78 C66,92 42,92 32,82"],
    },
    "d": {
        "display": "d",
        "accepted": "d",
        "hint": "Loop on baseline with tall right stem rising above x-height.",
        "svg_paths": ["M64,46 C30,36 24,80 58,78 C68,76 68,54 68,14 L68,80"],
    },
    "b": {
        "display": "b",
        "accepted": "b",
        "hint": "Tall left stem down first, then loop rightward on baseline.",
        "svg_paths": ["M30,14 L30,80 C50,42 78,52 68,74 C60,84 40,84 30,72"],
    },
    "q": {
        "display": "q",
        "accepted": "q",
        "hint": "Loop on line, drop stem straight down, optional kick right.",
        "svg_paths": ["M64,34 C30,24 24,66 58,62 C68,60 68,40 66,30 L68,88 L80,82"],
    },
    "p": {
        "display": "p",
        "accepted": "p",
        "hint": "Drop stem below baseline, loop rightward on x-height.",
        "svg_paths": ["M30,90 L30,26 C52,20 76,34 68,54 C60,66 40,66 30,56"],
    },
    "o": {
        "display": "o",
        "accepted": "o",
        "hint": "Round closed oval sitting between baseline and x-height.",
        "svg_paths": ["M50,28 C24,28 24,78 50,78 C76,78 76,28 50,28"],
    },
    "0": {
        "display": "0",
        "accepted": "0 | Ø",
        "hint": "Tall oval; optional diagonal slash prevents confusion with O.",
        "svg_paths": ["M50,16 C28,16 28,84 50,84 C72,84 72,16 50,16", "M30,76 L70,24"],
    },
    "O": {
        "display": "O",
        "accepted": "O",
        "hint": "Tall round capital oval reaching cap height.",
        "svg_paths": ["M50,16 C22,16 22,84 50,84 C78,84 78,16 50,16"],
    },
    "9": {
        "display": "9",
        "accepted": "9",
        "hint": "High upper loop, straight stem down to baseline.",
        "svg_paths": ["M66,34 C66,14 34,14 34,34 C34,54 66,54 66,34 L66,84"],
    },
    "7": {
        "display": "7",
        "accepted": "7 | 7̶",
        "hint": "Flat top bar, sharp diagonal down; optional middle crossbar.",
        "svg_paths": ["M24,20 L76,20 L38,84", "M36,52 L68,52"],
    },
    "z": {
        "display": "z",
        "accepted": "z | z̶",
        "hint": "Sharp top/bottom zig-zag; optional crossbar.",
        "svg_paths": ["M24,28 L76,28 L24,78 L76,78", "M34,53 L66,53"],
    },
    "Z": {
        "display": "Z",
        "accepted": "Z | Z̶",
        "hint": "Tall crisp corners top-right and bottom-left.",
        "svg_paths": ["M22,18 L78,18 L22,82 L78,82"],
    },
    "I": {
        "display": "I",
        "accepted": "I | |",
        "hint": "Vertical bar with optional top & bottom serifs.",
        "svg_paths": ["M50,16 L50,84", "M30,16 L70,16", "M30,84 L70,84"],
    },
    "l": {
        "display": "l",
        "accepted": "l",
        "hint": "Simple tall single vertical stroke down.",
        "svg_paths": ["M50,14 L50,86"],
    },
    "1": {
        "display": "1",
        "accepted": "1",
        "hint": "Short upward-right entry tick, then straight down.",
        "svg_paths": ["M36,28 L52,16 L52,84"],
    },
    "t": {
        "display": "t",
        "accepted": "t",
        "hint": "Tall down stroke, then horizontal crossbar near upper third.",
        "svg_paths": ["M50,14 L50,84", "M28,36 L72,36"],
    },
    "u": {
        "display": "u",
        "accepted": "u",
        "hint": "Rounded smooth valley opening upward.",
        "svg_paths": ["M26,28 L26,62 C26,84 74,84 74,62 L74,28"],
    },
    "v": {
        "display": "v",
        "accepted": "v",
        "hint": "Sharp bottom vertex pointing down.",
        "svg_paths": ["M22,26 L50,82 L78,26"],
    },
    "c": {
        "display": "c",
        "accepted": "c",
        "hint": "Open curved arc facing right.",
        "svg_paths": ["M72,32 C32,16 20,82 72,72"],
    },
    "e": {
        "display": "e",
        "accepted": "e",
        "hint": "Short horizontal bar rightward, then loop back around left.",
        "svg_paths": ["M24,52 L78,48 C74,18 22,24 24,58 C26,82 62,84 76,72"],
    },
    "2": {
        "display": "2",
        "accepted": "2",
        "hint": "Top arch down diagonally left, sharp base turn rightward.",
        "svg_paths": ["M26,32 C32,12 74,14 70,38 L24,84 L78,84"],
    },
    "5": {
        "display": "5",
        "accepted": "5",
        "hint": "Top bar left, sharp drop down, rounded lower belly.",
        "svg_paths": ["M74,20 L30,20 L28,48 C68,36 80,68 56,82 C42,88 28,80 24,72"],
    },
    "S": {
        "display": "S",
        "accepted": "S",
        "hint": "Continuous rounded curves with no sharp corners.",
        "svg_paths": ["M70,26 C42,10 18,36 50,50 C82,64 58,90 26,74"],
    },
}


def get_allograph_guide(target: str | None) -> dict[str, Any]:
    """Return offline single-storey prompt metadata for any target string."""
    ch = str(target or "").strip()
    if ch in ALLOGRAPH_GUIDES:
        g = ALLOGRAPH_GUIDES[ch]
        return {"target": ch, "display": g["display"], "accepted": g["accepted"], "hint": g["hint"], "svg_paths": list(g["svg_paths"])}
    return {"target": ch, "display": ch, "accepted": ch, "hint": "Write naturally in your own handwriting.", "svg_paths": []}


# ---------------------------------------------------------------------------
# 2. Stroke Utilities
# ---------------------------------------------------------------------------
def _to_stroke_arrays(raw_strokes: Sequence[Any]) -> list[np.ndarray]:
    if not raw_strokes:
        return []
    first = raw_strokes[0]
    if isinstance(first, dict):
        items = [s.get("display_points") or s.get("raw_points") or s.get("points") or [] for s in raw_strokes]
    elif isinstance(first, (tuple, list, np.ndarray)) and len(first) >= 2 and isinstance(first[0], (int, float, np.number)):
        items = [raw_strokes]
    else:
        items = raw_strokes

    out: list[np.ndarray] = []
    for st in items:
        if not st:
            continue
        pts: list[tuple[float, float]] = []
        for p in st:
            if isinstance(p, dict):
                try:
                    px, py = float(p.get("x")), float(p.get("y"))
                except (TypeError, ValueError):
                    continue
            elif hasattr(p, "__len__") and len(p) >= 2:
                try:
                    px, py = float(p[0]), float(p[1])
                except (TypeError, ValueError):
                    continue
            else:
                continue
            if math.isfinite(px) and math.isfinite(py):
                pts.append((px, py))
        if pts:
            out.append(np.asarray(pts, dtype=np.float64))
    return out


def _shoelace_area(pts: np.ndarray) -> float:
    if pts.shape[0] < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + 0.5 * (x[-1] * y[0] - x[0] * y[-1]))


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def _ccw(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        return float((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]))

    d1 = _ccw(a, b, c)
    d2 = _ccw(a, b, d)
    d3 = _ccw(c, d, a)
    d4 = _ccw(c, d, b)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _subsample_stride(arr: np.ndarray, max_pts: int = 28) -> np.ndarray:
    n = arr.shape[0]
    if n <= max_pts:
        return arr
    idxs = np.linspace(0, n - 1, max_pts).round().astype(int)
    return arr[idxs]


def _detect_loops(norm_strokes: list[np.ndarray], bw: float, bh: float) -> list[dict[str, float]]:
    """Detect distinct closed loops (tolerant to air-writing closure gaps)."""
    bbox_area = max(bw * bh, 1e-4)
    span = max(bw, bh, 1e-4)
    found: list[dict[str, float]] = []

    def _add_loop(sub: np.ndarray) -> None:
        if sub.shape[0] < 4:
            return
        area = abs(_shoelace_area(sub))
        l_w = float(np.max(sub[:, 0]) - np.min(sub[:, 0]))
        l_h = float(np.max(sub[:, 1]) - np.min(sub[:, 1]))
        if area < 0.022 * bbox_area or max(l_w, l_h) < 0.16 * span:
            return
        # Ensure loop is reasonably compact rather than a sliver retracing itself.
        if l_w * l_h > 1e-5 and area / max(l_w * l_h, 1e-5) < 0.22:
            return
        cx = float(np.mean(sub[:, 0]))
        cy = float(np.mean(sub[:, 1]))
        for ex in found:
            if math.hypot(cx - ex["cx"], cy - ex["cy"]) < 0.20 * span:
                if area > ex["area"]:
                    ex.update({
                        "cx": cx,
                        "cy": cy,
                        "min_y": float(np.min(sub[:, 1])),
                        "max_y": float(np.max(sub[:, 1])),
                        "min_x": float(np.min(sub[:, 0])),
                        "max_x": float(np.max(sub[:, 0])),
                        "area": area,
                        "signed_area": _shoelace_area(sub),
                    })
                return
        found.append({
            "cx": cx,
            "cy": cy,
            "min_y": float(np.min(sub[:, 1])),
            "max_y": float(np.max(sub[:, 1])),
            "min_x": float(np.min(sub[:, 0])),
            "max_x": float(np.max(sub[:, 0])),
            "area": area,
            "signed_area": _shoelace_area(sub),
        })

    for st in norm_strokes:
        s = _subsample_stride(st, 20)
        n = s.shape[0]
        if n < 5:
            continue
        # 1) Direct full-stroke closure check (tolerant gap <= 0.28 * span)
        if math.hypot(float(s[-1, 0] - s[0, 0]), float(s[-1, 1] - s[0, 1])) <= 0.28 * span:
            _add_loop(s)
        # 2) Vectorized sub-loop proximity + segment-crossing detection (a, d, b, p, q, g, 9, 6, 8, B)
        dx = s[:, 0:1] - s[None, :, 0]
        dy = s[:, 1:2] - s[None, :, 1]
        close_mat = (dx * dx + dy * dy) <= (0.14 * span) ** 2
        ii, jj = np.where(np.triu(close_mat, k=4))
        for i_val, j_val in zip(ii.tolist(), jj.tolist()):
            if j_val < n:
                _add_loop(s[i_val : j_val + 1])
        # Fast vectorized segment-intersection check for exact crossings on non-adjacent edges.
        if n >= 6:
            p1, p2 = s[:-1], s[1:]
            m = p1.shape[0]
            # Vectorized orientation test for all pairs (i, j) with j >= i + 4
            a_x, a_y = p1[:, 0:1], p1[:, 1:2]
            b_x, b_y = p2[:, 0:1], p2[:, 1:2]
            c_x, c_y = p1[None, :, 0], p1[None, :, 1]
            d_x, d_y = p2[None, :, 0], p2[None, :, 1]
            d1 = (b_x - a_x) * (c_y - a_y) - (b_y - a_y) * (c_x - a_x)
            d2 = (b_x - a_x) * (d_y - a_y) - (b_y - a_y) * (d_x - a_x)
            d3 = (d_x - c_x) * (a_y - c_y) - (d_y - c_y) * (a_x - c_x)
            d4 = (d_x - c_x) * (b_y - c_y) - (d_y - c_y) * (b_x - c_x)
            inter = np.triu(((d1 * d2) < 0.0) & ((d3 * d4) < 0.0), k=4)
            ci, cj = np.where(inter)
            for i_val, j_val in zip(ci.tolist(), cj.tolist()):
                if j_val + 2 <= n:
                    _add_loop(s[i_val : j_val + 2])
    found.sort(key=lambda l: -l["area"])
    return found


# ---------------------------------------------------------------------------
# 3. Sub-Millisecond Topological Fingerprint
# ---------------------------------------------------------------------------
def extract_topology_fingerprint(
    raw_strokes: Sequence[Any],
    *,
    baseline_y: float | None = None,
    x_height: float | None = None,
) -> dict[str, Any]:
    """Compute structure-invariant topology features (< 0.5 ms CPU)."""
    strokes = _to_stroke_arrays(raw_strokes)
    if not strokes:
        return {
            "hole_count": 0,
            "loop_center_y": 0.5,
            "loop_side": "none",
            "ascender_overhang_ratio": 0.0,
            "descender_drop_ratio": 0.0,
            "tail_exit_curl_sign": 0,
            "stroke_count": 0,
            "has_crossbar_or_slash": False,
            "has_protected_dot": False,
            "has_serif_bars": False,
            "upper_entry_bar": False,
            "open_dir": "closed",
            "hump_count": 0,
            "sharp_bottom_ratio": 0.0,
            "aspect_ratio": 1.0,
            "cap_height_ratio": 1.0,
        }

    all_pts = np.vstack(strokes)
    min_x, max_x = float(np.min(all_pts[:, 0])), float(np.max(all_pts[:, 0]))
    min_y, max_y = float(np.min(all_pts[:, 1])), float(np.max(all_pts[:, 1]))
    bw = max(max_x - min_x, 1e-4)
    bh = max(max_y - min_y, 1e-4)
    span = max(bw, bh, 1e-4)
    aspect_ratio = bw / bh

    # Normalize into [0..1] along glyph height, keeping aspect ratio intact.
    norm_strokes = [np.column_stack(((st[:, 0] - min_x) / span, (st[:, 1] - min_y) / span)) for st in strokes]
    nbw = bw / span
    nbh = bh / span

    loops = _detect_loops(norm_strokes, nbw, nbh)
    hole_count = min(2, len(loops))
    primary_loop = loops[0] if loops else None
    loop_center_y = (primary_loop["cy"] / nbh) if primary_loop is not None else 0.5

    # Ascender overhang & descender drop (line-relative when baseline/x_height locked, else loop-relative).
    if baseline_y is not None and x_height is not None and x_height > 1e-4:
        x_top = float(baseline_y) - float(x_height)
        asc_ratio = max(0.0, (x_top - min_y) / float(x_height))
        desc_ratio = max(0.0, (max_y - float(baseline_y)) / float(x_height))
        cap_height_ratio = bh / float(x_height)
    elif primary_loop is not None:
        l_h = max(0.25 * nbh, primary_loop["max_y"] - primary_loop["min_y"])
        asc_ratio = max(0.0, primary_loop["min_y"] / l_h)
        desc_ratio = max(0.0, (nbh - primary_loop["max_y"]) / l_h)
        cap_height_ratio = 1.0
    else:
        asc_ratio = 0.0
        desc_ratio = 0.0
        cap_height_ratio = 1.0

    # Loop side relative to overall glyph horizontal center (or vertical stem).
    loop_side = "none"
    if primary_loop is not None:
        rel_cx = primary_loop["cx"] / max(nbw, 1e-4)
        if rel_cx < 0.44:
            loop_side = "left"
        elif rel_cx > 0.56:
            loop_side = "right"
        else:
            loop_side = "center"

    # Secondary strokes: dots, crossbars/slashes, serif bars.
    lengths = [float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) if s.shape[0] > 1 else 0.0 for s in norm_strokes]
    prim_idx = int(np.argmax(lengths)) if lengths else 0
    prim = norm_strokes[prim_idx]

    has_dot = False
    has_cross = False
    top_bar = False
    bot_bar = False
    for idx, s in enumerate(norm_strokes):
        if idx == prim_idx:
            continue
        sx0, sx1 = float(np.min(s[:, 0])), float(np.max(s[:, 0]))
        sy0, sy1 = float(np.min(s[:, 1])), float(np.max(s[:, 1]))
        sw, sh = sx1 - sx0, sy1 - sy0
        scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
        # Protected diacritic dot inside horizontal x-span and above main body.
        if max(sw, sh) <= 0.22 * nbh and scy <= 0.45 * nbh and -0.15 * nbw <= scx <= 1.15 * nbw:
            has_dot = True
            continue
        # Horizontal crossbar / serif bars / diagonal slash.
        if sw >= 0.20 and sw >= 1.6 * max(sh, 1e-4):
            has_cross = True
            if scy <= 0.28 * nbh:
                top_bar = True
            elif scy >= 0.72 * nbh:
                bot_bar = True
        elif sw >= 0.20 and sh >= 0.20:
            # Diagonal slash (e.g. slashed '0') crossing near bbox center.
            if abs(scx - 0.5 * nbw) <= 0.30 and abs(scy - 0.5 * nbh) <= 0.30:
                has_cross = True

    has_serif_bars = bool(len(norm_strokes) >= 3 and top_bar and bot_bar)

    # Tail exit curl sign from last 25% of primary stroke.
    tail_curl = 0
    if prim.shape[0] >= 4:
        tail_start = max(0, int(prim.shape[0] * 0.72))
        dx_tail = float(prim[-1, 0] - prim[tail_start, 0])
        if dx_tail <= -0.09:
            tail_curl = -1
        elif dx_tail >= 0.09:
            tail_curl = 1

    # Upper entry horizontal bar (e vs c).
    upper_entry_bar = False
    if prim.shape[0] >= 5:
        head = prim[: max(4, int(prim.shape[0] * 0.38))]
        h_dx = float(head[-1, 0] - head[0, 0])
        h_dy = float(abs(head[-1, 1] - head[0, 1]))
        h_mid_y = float(np.mean(head[:, 1])) / nbh
        if h_dx >= 0.22 * nbw and h_dx >= 1.6 * max(h_dy, 1e-4) and 0.24 <= h_mid_y <= 0.68:
            upper_entry_bar = True

    # Open direction & sharp bottom vertex (u/v/w vs n/m/h vs c/e).
    open_dir = "closed"
    if hole_count == 0 and prim.shape[0] >= 4:
        y_pts = prim[:, 1] / nbh
        x_pts = prim[:, 0] / max(nbw, 1e-4)
        top_x_spread = float(np.ptp(x_pts[y_pts < 0.35])) if np.any(y_pts < 0.35) else 0.0
        bot_x_spread = float(np.ptp(x_pts[y_pts > 0.65])) if np.any(y_pts > 0.65) else 0.0
        end_right = float(prim[0, 0] + prim[-1, 0]) * 0.5 / max(nbw, 1e-4) > 0.62
        if end_right and abs(float(prim[-1, 1] - prim[0, 1])) > 0.30 * nbh and float(np.min(x_pts)) < 0.25:
            open_dir = "right"
        elif float(y_pts[0]) < 0.42 and float(y_pts[-1]) < 0.42:
            open_dir = "up"
        elif float(y_pts[0]) > 0.58 and float(y_pts[-1]) > 0.58:
            open_dir = "down"
        elif top_x_spread > bot_x_spread + 0.18:
            open_dir = "up"
        elif bot_x_spread > top_x_spread + 0.18:
            open_dir = "down"

    # Sharp bottom vertex ratio (v sharp ~1.2-1.8 vs u rounded ~0.1-0.6).
    sharp_bottom = 0.0
    if prim.shape[0] >= 5:
        ps = _subsample_stride(prim, 20)
        b_idx = int(np.argmax(ps[:, 1]))
        lo = max(0, b_idx - 3)
        hi = min(ps.shape[0] - 1, b_idx + 3)
        if lo < b_idx < hi:
            v1 = ps[b_idx] - ps[lo]
            v2 = ps[hi] - ps[b_idx]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_ang = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
                sharp_bottom = 1.0 - cos_ang  # 0=straight, 1=90 deg, 2=180 deg U-turn

    # Hump / valley count for u/n (1) vs w/m (2+).
    hump_count = 0
    if prim.shape[0] >= 7:
        ys = _subsample_stride(prim, 24)[:, 1]
        dy = np.diff(ys)
        signs = np.sign(dy[np.abs(dy) > 0.03 * nbh])
        if signs.size >= 2:
            hump_count = int(np.sum(signs[1:] != signs[:-1]))

    return {
        "hole_count": hole_count,
        "loop_center_y": round(float(loop_center_y), 4),
        "loop_side": loop_side,
        "ascender_overhang_ratio": round(float(asc_ratio), 4),
        "descender_drop_ratio": round(float(desc_ratio), 4),
        "tail_exit_curl_sign": int(tail_curl),
        "stroke_count": int(len(strokes)),
        "has_crossbar_or_slash": bool(has_cross),
        "has_protected_dot": bool(has_dot),
        "has_serif_bars": bool(has_serif_bars),
        "upper_entry_bar": bool(upper_entry_bar),
        "open_dir": open_dir,
        "hump_count": int(hump_count),
        "sharp_bottom_ratio": round(float(sharp_bottom), 4),
        "aspect_ratio": round(float(aspect_ratio), 4),
        "cap_height_ratio": round(float(cap_height_ratio), 4),
    }


# ---------------------------------------------------------------------------
# 4. AirWrite Kinematic DNA (Trajectory-Only, CAP_ONLY Compatible)
# ---------------------------------------------------------------------------
def extract_kinematic_dna(
    raw_strokes: Sequence[Any],
    *,
    timestamps: Sequence[Sequence[float]] | None = None,
    cap_only: bool = False,
) -> dict[str, Any]:
    """Extract motion-order, winding, entry-tick, and corner velocity-dip DNA."""
    strokes = _to_stroke_arrays(raw_strokes)
    if not strokes:
        return {
            "right_edge_down_reversal": False,
            "winding_area_signed": 0.0,
            "entry_tick_up_diag": False,
            "sharp_corner_count": 0,
            "corner_velocity_dip_ratio": 1.0,
            "start_to_end_drift_diag": [0.0, 0.0],
            "exit_point_quad": [0.5, 0.5],
            "cap_only_compatible": True,
            "cap_only_mode": bool(cap_only),
        }

    all_pts = np.vstack(strokes)
    min_x, max_x = float(np.min(all_pts[:, 0])), float(np.max(all_pts[:, 0]))
    min_y, max_y = float(np.min(all_pts[:, 1])), float(np.max(all_pts[:, 1]))
    bw = max(max_x - min_x, 1e-4)
    bh = max(max_y - min_y, 1e-4)
    span = max(bw, bh, 1e-4)

    lengths = [float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) if s.shape[0] > 1 else 0.0 for s in strokes]
    prim_idx = int(np.argmax(lengths))
    prim = strokes[prim_idx]
    pn = np.column_stack(((prim[:, 0] - min_x) / bw, (prim[:, 1] - min_y) / bh))

    # Signed shoelace winding area (normalized by bbox area).
    winding = _shoelace_area(pn)

    # Right-edge downward reversal (single-storey 'a' hits upper-right then drops to lower-right).
    right_rev = False
    if pn.shape[0] >= 6:
        # Look for peak near right edge followed by sustained downward motion ending bottom-right.
        mid_lo = int(pn.shape[0] * 0.45)
        tail = pn[mid_lo:]
        hit_upper_right = bool(np.any((tail[:, 0] >= 0.58) & (tail[:, 1] <= 0.48)))
        end_bottom_right = bool(pn[-1, 0] >= 0.55 and pn[-1, 1] >= 0.68)
        dy_last = float(pn[-1, 1] - np.min(tail[:, 1]))
        if hit_upper_right and end_bottom_right and dy_last >= 0.30:
            right_rev = True

    # Entry tick upward-right diagonal (separates '1' from plain 'l'/'I').
    entry_tick = False
    if pn.shape[0] >= 4:
        k = max(2, int(pn.shape[0] * 0.25))
        d0 = pn[k] - pn[0]
        if float(d0[0]) >= 0.14 and float(d0[1]) <= -0.10:
            # Verify primary stroke subsequently goes down substantially.
            if float(np.max(pn[k:, 1]) - pn[k, 1]) >= 0.45:
                entry_tick = True

    # Sharp corners (>= 58 deg turns) & velocity dip ratio.
    # Deduplicate consecutive near-identical points so joined segments don't drop vertices.
    raw_pn = np.column_stack(((prim[:, 0] - min_x) / span, (prim[:, 1] - min_y) / span))
    dedup = [raw_pn[0]]
    for pt in raw_pn[1:]:
        if math.hypot(float(pt[0] - dedup[-1][0]), float(pt[1] - dedup[-1][1])) > 1e-3:
            dedup.append(pt)
    dedup_arr = np.asarray(dedup, dtype=np.float64)
    ps = _subsample_stride(dedup_arr, 24)
    sharp_corners = 0
    turn_angles: list[float] = []
    corner_speeds: list[float] = []
    seg_speeds: list[float] = []

    ts_arr = None
    if timestamps and prim_idx < len(timestamps) and len(timestamps[prim_idx]) == prim.shape[0]:
        raw_t = np.asarray(timestamps[prim_idx], dtype=np.float64)
        idxs = np.linspace(0, prim.shape[0] - 1, ps.shape[0]).round().astype(int)
        ts_arr = raw_t[idxs]

    if ps.shape[0] >= 3:
        stride = 2 if ps.shape[0] >= 10 else 1
        last_corner_i = -99
        for i in range(stride, ps.shape[0] - stride):
            v1 = ps[i] - ps[i - stride]
            v2 = ps[i + stride] - ps[i]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 <= 1e-4 or n2 <= 1e-4:
                continue
            cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            ang_deg = math.degrees(math.acos(cos_a))
            if ts_arr is not None:
                dt = max(1e-3, float(ts_arr[i + stride] - ts_arr[i]))
                sp = n2 / dt
            else:
                sp = 1.0 / (1.0 + 0.04 * ang_deg)
            seg_speeds.append(sp)
            if ang_deg >= 58.0 and (i - last_corner_i) >= max(2, stride):
                sharp_corners += 1
                last_corner_i = i
                turn_angles.append(ang_deg)
                corner_speeds.append(sp)

    if corner_speeds and seg_speeds:
        dip_ratio = float(min(corner_speeds) / max(float(np.mean(seg_speeds)), 1e-5))
    else:
        dip_ratio = 1.0

    drift = [round(float(pn[-1, 0] - pn[0, 0]), 4), round(float(pn[-1, 1] - pn[0, 1]), 4)]
    exit_quad = [round(float(pn[-1, 0]), 4), round(float(pn[-1, 1]), 4)]
    return {
        "right_edge_down_reversal": bool(right_rev),
        "winding_area_signed": round(float(winding), 4),
        "entry_tick_up_diag": bool(entry_tick),
        "sharp_corner_count": int(sharp_corners),
        "corner_velocity_dip_ratio": round(float(max(0.0, min(1.5, dip_ratio))), 4),
        "start_to_end_drift_diag": drift,
        "exit_point_quad": exit_quad,
        "cap_only_compatible": True,
        "cap_only_mode": bool(cap_only),
    }


# ---------------------------------------------------------------------------
# 5. Auto-Clustering Allograph Sub-Prototypes (k = 1..3)
# ---------------------------------------------------------------------------
def cluster_allographs(
    vectors: Sequence[Sequence[float] | np.ndarray],
    *,
    max_k: int = 3,
    spread_threshold: float = 0.55,
) -> list[dict[str, Any]]:
    """Lightweight deterministic k-means (k=1..3) so conflicting styles stay separate."""
    if not vectors:
        return []
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n = mat.shape[0]
    if n < 3:
        center = np.mean(mat, axis=0)
        return [{"cluster_id": 0, "indices": list(range(n)), "count": n, "centroid": center.tolist()}]

    def _inertia(labels: np.ndarray, centers: np.ndarray) -> float:
        return float(sum(np.sum((mat[i] - centers[labels[i]]) ** 2) for i in range(n)))

    def _kmeans(k: int) -> tuple[np.ndarray, np.ndarray]:
        # Deterministic farthest-point seeding (k-means++ style without randomness).
        seeds = [0]
        while len(seeds) < k:
            dists = [min(float(np.linalg.norm(mat[i] - mat[s])) for s in seeds) for i in range(n)]
            nxt = int(np.argmax(dists))
            if nxt in seeds:
                break
            seeds.append(nxt)
        centers = mat[seeds].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(10):
            dists_mat = np.linalg.norm(mat[:, None, :] - centers[None, :, :], axis=2)
            new_labels = np.argmin(dists_mat, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_idx in range(centers.shape[0]):
                mask = labels == c_idx
                if np.any(mask):
                    centers[c_idx] = np.mean(mat[mask], axis=0)
        return labels, centers

    best_labels, best_centers = np.zeros(n, dtype=int), np.mean(mat, axis=0, keepdims=True)
    # Check mean pairwise spread to decide whether 1 style suffices or splitting is warranted.
    mean_spread = float(np.mean(np.linalg.norm(mat - best_centers[0], axis=1)))
    if mean_spread >= spread_threshold:
        base_inertia = _inertia(best_labels, best_centers)
        for k in range(2, min(max_k, n // 2) + 1):
            cand_l, cand_c = _kmeans(k)
            counts = Counter(cand_l.tolist())
            if len(counts) < k or min(counts.values()) < 2:
                continue
            cand_inertia = _inertia(cand_l, cand_c)
            if base_inertia > 1e-8 and cand_inertia <= base_inertia * 0.58:
                best_labels, best_centers = cand_l, cand_c
                base_inertia = cand_inertia

    clusters: list[dict[str, Any]] = []
    for c_idx in sorted(set(best_labels.tolist())):
        idxs = [int(i) for i in range(n) if int(best_labels[i]) == c_idx]
        clusters.append({
            "cluster_id": int(c_idx),
            "indices": idxs,
            "count": len(idxs),
            "centroid": best_centers[c_idx].tolist(),
        })
    return clusters


# ---------------------------------------------------------------------------
# 6. 2-Stage Lookalike Family Router & Isolated Specialist Micro-Judges
# ---------------------------------------------------------------------------
LOOKALIKE_BUCKETS: dict[str, tuple[str, ...]] = {
    "loop_stem": ("a", "d", "o", "O", "0", "q", "g", "9"),
    "vertical_bar": ("l", "I", "1", "i", "j", "t", "!"),
    "curve_corner": ("2", "Z", "z", "5", "S", "s", "7"),
    "arch_valley": ("u", "v", "n", "h", "r", "m", "w"),
    "left_multi_loop": ("b", "p", "6", "8", "B"),
    "open_closed_arc": ("c", "e"),
}

CHAR_TO_BUCKET: dict[str, str] = {
    ch: b_id for b_id, members in LOOKALIKE_BUCKETS.items() for ch in members
}


def find_bucket_for_pair(a: str, b: str) -> str | None:
    ba = CHAR_TO_BUCKET.get(canonical_label(a))
    bb = CHAR_TO_BUCKET.get(canonical_label(b))
    if ba and ba == bb:
        return ba
    return ba or bb


def _feature_vector_for_judge(topo: dict[str, Any], kin: dict[str, Any]) -> dict[str, float]:
    return {
        "hole_count": float(topo.get("hole_count", 0)),
        "loop_center_y": float(topo.get("loop_center_y", 0.5)),
        "asc": float(topo.get("ascender_overhang_ratio", 0.0)),
        "desc": float(topo.get("descender_drop_ratio", 0.0)),
        "tail_left": 1.0 if int(topo.get("tail_exit_curl_sign", 0)) < 0 else 0.0,
        "tail_right": 1.0 if int(topo.get("tail_exit_curl_sign", 0)) > 0 else 0.0,
        "right_rev": 1.0 if kin.get("right_edge_down_reversal") else 0.0,
        "cap_ratio": float(topo.get("cap_height_ratio", 1.0)),
        "multi_stroke": 1.0 if int(topo.get("stroke_count", 1)) >= 2 else 0.0,
        "serif_bars": 1.0 if topo.get("has_serif_bars") else 0.0,
        "cross": 1.0 if topo.get("has_crossbar_or_slash") else 0.0,
        "dot": 1.0 if topo.get("has_protected_dot") else 0.0,
        "entry_tick": 1.0 if kin.get("entry_tick_up_diag") else 0.0,
        "corners": float(kin.get("sharp_corner_count", 0)),
        "dip_low": 1.0 if float(kin.get("corner_velocity_dip_ratio", 1.0)) <= 0.72 else 0.0,
        "sharp_bot": float(topo.get("sharp_bottom_ratio", 0.0)),
        "open_up": 1.0 if topo.get("open_dir") == "up" else 0.0,
        "open_down": 1.0 if topo.get("open_dir") == "down" else 0.0,
        "open_right": 1.0 if topo.get("open_dir") == "right" else 0.0,
        "humps": float(topo.get("hump_count", 0)),
        "upper_bar": 1.0 if topo.get("upper_entry_bar") else 0.0,
        "loop_left": 1.0 if topo.get("loop_side") == "left" else 0.0,
        "loop_right": 1.0 if topo.get("loop_side") == "right" else 0.0,
    }


def _default_bucket_weights() -> dict[str, dict[str, float]]:
    # Isolated per-bucket additive learned adjustments (label -> feature -> weight).
    return {b_id: {} for b_id in LOOKALIKE_BUCKETS}


class LookalikeFamilyRouter:
    """2-stage coarse bucket router + isolated specialist micro-judges."""

    def __init__(self, bucket_weights: dict[str, dict[str, float]] | None = None) -> None:
        self.bucket_weights: dict[str, dict[str, float]] = _default_bucket_weights()
        if isinstance(bucket_weights, dict):
            for b_id, wmap in bucket_weights.items():
                if b_id in self.bucket_weights and isinstance(wmap, dict):
                    self.bucket_weights[b_id] = {str(k): float(v) for k, v in wmap.items()}

    def export_weights(self) -> dict[str, dict[str, float]]:
        return {b_id: dict(wmap) for b_id, wmap in self.bucket_weights.items()}

    def route(
        self,
        topo: dict[str, Any],
        kin: dict[str, Any],
        base_candidates: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Stage 1: Route aligned glyph into its lookalike bucket."""
        votes: Counter[str] = Counter()
        for raw in (base_candidates or []):
            ch = canonical_label(raw)
            b_id = CHAR_TO_BUCKET.get(ch)
            if b_id:
                votes[b_id] += 2
        if votes:
            chosen = votes.most_common(1)[0][0]
            return {"bucket": chosen, "votes": dict(votes), "candidates": list(LOOKALIKE_BUCKETS[chosen])}

        holes = int(topo.get("hole_count", 0))
        open_dir = str(topo.get("open_dir", "closed"))
        if holes >= 2:
            chosen = "left_multi_loop"
        elif holes == 1:
            if topo.get("loop_side") == "right" and float(topo.get("ascender_overhang_ratio", 0.0)) >= 0.3:
                chosen = "left_multi_loop"
            elif topo.get("loop_side") == "right" and float(topo.get("descender_drop_ratio", 0.0)) >= 0.3:
                chosen = "left_multi_loop"
            else:
                chosen = "loop_stem"
        elif topo.get("has_protected_dot") or topo.get("has_serif_bars") or kin.get("entry_tick_up_diag") or float(topo.get("aspect_ratio", 1.0)) <= 0.42:
            chosen = "vertical_bar"
        elif open_dir == "right" or topo.get("upper_entry_bar"):
            chosen = "open_closed_arc"
        elif open_dir in ("up", "down") or int(topo.get("hump_count", 0)) >= 2:
            chosen = "arch_valley"
        else:
            chosen = "curve_corner"
        return {"bucket": chosen, "votes": dict(votes), "candidates": list(LOOKALIKE_BUCKETS[chosen])}

    def _rule_score(self, bucket: str, ch: str, topo: dict[str, Any], kin: dict[str, Any], input_mode: str = "AUTO") -> tuple[float, list[str]]:
        s = 0.0
        reasons: list[str] = []
        holes = int(topo.get("hole_count", 0))
        lcy = float(topo.get("loop_center_y", 0.5))
        asc = float(topo.get("ascender_overhang_ratio", 0.0))
        desc = float(topo.get("descender_drop_ratio", 0.0))
        curl = int(topo.get("tail_exit_curl_sign", 0))
        cap_r = float(topo.get("cap_height_ratio", 1.0))
        cross = bool(topo.get("has_crossbar_or_slash", False))
        dot = bool(topo.get("has_protected_dot", False))
        serif = bool(topo.get("has_serif_bars", False))
        n_st = int(topo.get("stroke_count", 1))
        right_rev = bool(kin.get("right_edge_down_reversal", False))
        entry_tick = bool(kin.get("entry_tick_up_diag", False))
        corners = int(kin.get("sharp_corner_count", 0))
        dip = float(kin.get("corner_velocity_dip_ratio", 1.0))
        sharp_bot = float(topo.get("sharp_bottom_ratio", 0.0))
        open_dir = str(topo.get("open_dir", "closed"))
        humps = int(topo.get("hump_count", 0))
        upper_bar = bool(topo.get("upper_entry_bar", False))

        if bucket == "loop_stem":
            if holes >= 1:
                s += 0.35
                reasons.append("closed_loop")
            if ch == "a":
                if right_rev:
                    s += 0.58; reasons.append("right_edge_down_reversal")
                if asc < 0.32 and desc < 0.28:
                    s += 0.32; reasons.append("x_height_loop")
                if asc >= 0.40:
                    s -= 0.45
                if desc >= 0.35:
                    s -= 0.42
            elif ch == "o":
                if not right_rev and asc < 0.28 and desc < 0.25 and cap_r < 1.26:
                    s += 0.55; reasons.append("smooth_x_height_oval")
                if right_rev:
                    s -= 0.40
                if asc >= 0.38 or desc >= 0.32:
                    s -= 0.45
            elif ch == "d":
                if asc >= 0.38:
                    s += 0.68; reasons.append("ascender_overhang")
                else:
                    s -= 0.40
                if desc >= 0.35:
                    s -= 0.35
            elif ch == "g":
                if desc >= 0.30 and curl < 0:
                    s += 0.72; reasons.append("descender_left_curl")
                elif desc >= 0.30:
                    s += 0.28; reasons.append("descender_drop")
                else:
                    s -= 0.45
            elif ch == "q":
                if desc >= 0.30 and curl >= 0:
                    s += 0.68; reasons.append("descender_straight_or_right")
                elif desc >= 0.30 and curl < 0:
                    s -= 0.22
                else:
                    s -= 0.45
            elif ch == "9":
                if lcy <= 0.44 and desc < 0.25 and curl == 0:
                    s += 0.58; reasons.append("high_loop_on_baseline")
                elif lcy <= 0.42 and curl == 0 and input_mode == "NUMBERS":
                    s += 0.55; reasons.append("high_loop_numeric")
                if curl < 0:
                    s -= 0.35
                if desc >= 0.45 and input_mode != "NUMBERS":
                    s -= 0.28
            elif ch in ("0", "O"):
                if cross and ch == "0":
                    s += 0.62; reasons.append("slashed_zero")
                if cap_r >= 1.24 and desc < 0.22 and asc < 0.25 and not right_rev:
                    s += 0.52; reasons.append("cap_height_oval")
                if ch == "0" and input_mode == "NUMBERS":
                    s += 0.28
                if ch == "O" and input_mode == "TEXT":
                    s += 0.20

        elif bucket == "vertical_bar":
            if ch == "I":
                if serif or n_st >= 3:
                    s += 0.75; reasons.append("serif_multi_stroke")
                elif n_st == 1 and not entry_tick and not dot:
                    s += 0.20
            elif ch == "1":
                if entry_tick:
                    s += 0.72; reasons.append("up_diag_entry_tick")
                if input_mode == "NUMBERS":
                    s += 0.25
                if dot or n_st >= 3:
                    s -= 0.40
            elif ch == "l":
                if n_st == 1 and not entry_tick and not dot and not cross:
                    s += 0.58; reasons.append("plain_single_bar")
                if entry_tick or cross or dot or serif:
                    s -= 0.38
            elif ch == "i":
                if dot and desc < 0.28:
                    s += 0.78; reasons.append("protected_dot_above")
                else:
                    s -= 0.40
            elif ch == "j":
                if dot and desc >= 0.25:
                    s += 0.80; reasons.append("protected_dot_descender")
                elif curl < 0 and desc >= 0.25:
                    s += 0.38; reasons.append("left_hook_descender")
                else:
                    s -= 0.35
            elif ch == "t":
                if cross and not dot and not serif:
                    s += 0.75; reasons.append("crossbar_present")
                else:
                    s -= 0.35
            elif ch == "!":
                if dot and float(topo.get("aspect_ratio", 1.0)) <= 0.45 and n_st >= 2:
                    s += 0.42; reasons.append("dot_vertical_mark")

        elif bucket == "curve_corner":
            if ch == "7":
                if cross:
                    s += 0.68; reasons.append("crossed_7")
                if corners >= 1 and float(kin.get("start_to_end_drift_diag", [0, 0])[1]) > 0.45:
                    s += 0.38; reasons.append("diag_down_drift")
            elif ch in ("Z", "z"):
                if cross and ch == "z":
                    s += 0.62; reasons.append("crossed_z")
                if corners >= 2 and humps == 0:
                    s += 0.82; reasons.append(f"sharp_zigzag:{corners}")
                elif corners >= 2:
                    s += 0.55; reasons.append(f"sharp_zigzag:{corners}")
                if dip <= 0.75:
                    s += 0.18; reasons.append("corner_velocity_dip")
            elif ch == "2":
                if corners >= 1 and float(kin.get("exit_point_quad", [0, 0])[0]) >= 0.62 and float(kin.get("exit_point_quad", [0, 0])[1]) >= 0.65:
                    s += 0.62; reasons.append("bottom_right_flat_base")
                if humps >= 1:
                    s += 0.26; reasons.append("curved_top_arch")
                if corners >= 1 and dip <= 0.78:
                    s += 0.18; reasons.append("corner_velocity_dip")
            elif ch == "5":
                if corners >= 1 and float(kin.get("start_to_end_drift_diag", [0, 0])[0]) <= -0.10:
                    s += 0.56; reasons.append("top_left_corner_step")
                elif corners >= 1 and dip < 0.60:
                    s += 0.22
            elif ch in ("S", "s"):
                if (corners == 0 or (corners == 1 and dip >= 0.65)) and dip >= 0.65:
                    s += 0.72; reasons.append("smooth_rounded_curve")
                elif corners >= 2:
                    s -= 0.40

        elif bucket == "arch_valley":
            if ch == "v":
                if open_dir == "up" and sharp_bot >= 0.90:
                    s += 0.72; reasons.append("sharp_bottom_vertex")
                elif sharp_bot < 0.60:
                    s -= 0.38
            elif ch == "u":
                if open_dir == "up" and sharp_bot < 0.85 and humps <= 2:
                    s += 0.68; reasons.append("rounded_valley_up")
                elif sharp_bot >= 1.10:
                    s -= 0.40
            elif ch == "w":
                if open_dir == "up" and humps >= 3:
                    s += 0.74; reasons.append("double_valley_w")
            elif ch == "n":
                if open_dir == "down" and asc < 0.30 and humps <= 2:
                    s += 0.64; reasons.append("single_arch_down")
            elif ch == "h":
                if asc >= 0.35 and open_dir == "down":
                    s += 0.72; reasons.append("tall_left_stem_arch")
            elif ch == "m":
                if open_dir == "down" and humps >= 3:
                    s += 0.74; reasons.append("double_arch_m")
            elif ch == "r":
                if float(topo.get("aspect_ratio", 1.0)) <= 0.82 and open_dir != "up":
                    s += 0.36; reasons.append("short_shoulder_r")

        elif bucket == "left_multi_loop":
            if ch in ("8", "B"):
                if holes >= 2:
                    s += 0.78; reasons.append("two_closed_loops")
                else:
                    s -= 0.45
            elif ch == "b":
                if holes == 1 and asc >= 0.35 and desc < 0.25:
                    s += 0.72; reasons.append("ascender_stem_left_loop")
                else:
                    s -= 0.30
            elif ch == "p":
                if holes == 1 and desc >= 0.32 and asc < 0.30:
                    s += 0.72; reasons.append("descender_stem_right_loop")
                else:
                    s -= 0.30
            elif ch == "6":
                if holes == 1 and lcy >= 0.52 and asc >= 0.22 and desc < 0.25:
                    s += 0.66; reasons.append("low_loop_6")

        elif bucket == "open_closed_arc":
            if ch == "e":
                if upper_bar or holes >= 1:
                    s += 0.78; reasons.append("upper_entry_bar_or_loop")
                else:
                    s -= 0.40
            elif ch == "c":
                if not upper_bar and holes == 0 and open_dir == "right":
                    s += 0.72; reasons.append("open_arc_no_bar")
                elif upper_bar or holes >= 1:
                    s -= 0.38

        # Add isolated learned bucket weight contribution.
        wmap = self.bucket_weights.get(bucket) or {}
        if wmap:
            fv = _feature_vector_for_judge(topo, kin)
            learned = 0.0
            for fk, fval in fv.items():
                wk = f"{ch}::{fk}"
                if wk in wmap:
                    learned += wmap[wk] * fval
            if abs(learned) > 1e-6:
                s += max(-1.5, min(1.5, learned))
                reasons.append("learned_bucket_margin")

        return s, reasons

    def score_bucket(
        self,
        bucket: str,
        topo: dict[str, Any],
        kin: dict[str, Any],
        *,
        priors: dict[str, float] | None = None,
        input_mode: str = "AUTO",
        allowed_labels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Stage 2: Score ONLY the specialist bucket's lookalike candidates."""
        members = list(allowed_labels) if allowed_labels else list(LOOKALIKE_BUCKETS.get(bucket, ()))
        if not members:
            return {"bucket": bucket, "ranked_candidates": [], "best_label": "", "confidence": 0.0, "reasons": []}

        rows: list[dict[str, Any]] = []
        prior_map = priors or {}
        for ch in members:
            sc, reasons = self._rule_score(bucket, ch, topo, kin, input_mode=input_mode)
            sc += float(prior_map.get(ch, 0.0))
            rows.append({"label": ch, "score": sc, "reasons": reasons})

        scores = np.asarray([r["score"] for r in rows], dtype=np.float64)
        scaled = (scores - scores.max()) * 3.8
        exps = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = exps / max(float(exps.sum()), 1e-12)
        for r, p in zip(rows, probs):
            r["prob"] = round(float(p), 4)
            r["score"] = round(float(r["score"]), 4)
        rows.sort(key=lambda r: (-r["score"], r["label"]))
        best = rows[0]
        return {
            "bucket": bucket,
            "best_label": best["label"],
            "confidence": best["prob"],
            "reasons": list(best["reasons"]),
            "ranked_candidates": rows,
        }

    def train_bucket_hard_negative(
        self,
        bucket: str,
        samples: Sequence[tuple[dict[str, Any], dict[str, Any], str]],
        *,
        lr: float = 0.25,
        epochs: int = 12,
    ) -> dict[str, Any]:
        """Update ONLY `bucket`'s isolated weight dict using contrastive perceptron margins."""
        if bucket not in self.bucket_weights:
            raise ValueError(f"Unknown lookalike bucket: {bucket!r}")
        if not samples:
            return {"bucket": bucket, "updates": 0}
        wmap = self.bucket_weights[bucket]
        labels = sorted({canonical_label(lbl) for _, _, lbl in samples if lbl})
        if len(labels) < 2:
            return {"bucket": bucket, "updates": 0}

        updates = 0
        for _ in range(max(1, int(epochs))):
            for topo, kin, truth_raw in samples:
                truth = canonical_label(truth_raw)
                res = self.score_bucket(bucket, topo, kin, allowed_labels=labels)
                pred = res["best_label"]
                if pred != truth:
                    fv = _feature_vector_for_judge(topo, kin)
                    for fk, fval in fv.items():
                        if abs(fval) <= 1e-6:
                            continue
                        wmap[f"{truth}::{fk}"] = round(wmap.get(f"{truth}::{fk}", 0.0) + lr * fval, 5)
                        wmap[f"{pred}::{fk}"] = round(wmap.get(f"{pred}::{fk}", 0.0) - lr * fval, 5)
                    updates += 1
        return {"bucket": bucket, "updates": updates, "labels": labels}


def measure_feature_and_router_latency(strokes: Sequence[Any], *, repeats: int = 100) -> dict[str, float]:
    """Measure real CPU latency (ms/glyph) for topology, kinematics, routing, and micro-judge."""
    router = LookalikeFamilyRouter()
    t0 = time.perf_counter()
    for _ in range(repeats):
        topo = extract_topology_fingerprint(strokes)
    t_topo = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        kin = extract_kinematic_dna(strokes)
    t_kin = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        rt = router.route(topo, kin)
    t_route = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        router.score_bucket(rt["bucket"], topo, kin)
    t_judge = (time.perf_counter() - t0) * 1000.0 / repeats

    return {
        "topology_ms": round(t_topo, 4),
        "kinematic_ms": round(t_kin, 4),
        "route_ms": round(t_route, 4),
        "micro_judge_ms": round(t_judge, 4),
        "total_ms": round(t_topo + t_kin + t_route + t_judge, 4),
    }
