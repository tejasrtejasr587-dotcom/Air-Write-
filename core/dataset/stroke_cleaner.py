"""Reversible auto-filter and stray-noise eraser for AirWrite 2D strokes.

Preserves raw_strokes intact while producing cleaned_strokes + removed_segments
with deterministic, auditable, reversible rules:
1. Causal 3-sample teleport spike rejection
2. Entry / Exit "apostrophe" retraction hook trimming (<= 150ms tail)
3. Corner-preserving smoothing (keeps >= 60 deg corners in M/N/V/W/Z)
4. Stray micro-blip removal with strict diacritic (i, j, :, ;, ?, !) and crossbar (t) protection

All numeric thresholds below are UNVALIDATED starting defaults modifiable by Coach feedback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


STRENGTH_PRESETS: dict[str, dict[str, Any]] = {
    "off": {
        "spike_jump_ratio": 999.0,
        "smooth_alpha": 0.0,
        "blip_max_points": 0,
        "blip_max_length_ratio": 0.0,
        "hook_trim_ms": 0.0,
    },
    "gentle": {
        "spike_jump_ratio": 4.2,
        "smooth_alpha": 0.22,
        "blip_max_points": 3,
        "blip_max_length_ratio": 0.10,
        "blip_min_dist_ratio": 0.45,
        "hook_trim_ms": 110.0,
    },
    "balanced": {
        "spike_jump_ratio": 3.2,
        "smooth_alpha": 0.35,
        "blip_max_points": 4,
        "blip_max_length_ratio": 0.14,
        "blip_min_dist_ratio": 0.35,
        "hook_trim_ms": 150.0,
    },
    "strong": {
        "spike_jump_ratio": 2.5,
        "smooth_alpha": 0.48,
        "blip_max_points": 6,
        "blip_max_length_ratio": 0.20,
        "blip_min_dist_ratio": 0.26,
        "hook_trim_ms": 180.0,
    },
}


@dataclass(frozen=True)
class StrokeCleanerConfig:
    """UNVALIDATED defaults for reversible stroke cleanup."""

    strength: str = "balanced"  # off | gentle | balanced | strong
    protect_diacritics: bool = True
    spike_jump_ratio: float = 3.2  # UNVALIDATED
    corner_angle_deg: float = 60.0  # UNVALIDATED: >= 60 deg turns preserved untouched
    smooth_alpha: float = 0.35  # UNVALIDATED
    blip_max_points: int = 4  # UNVALIDATED
    blip_max_length_ratio: float = 0.14  # UNVALIDATED
    blip_min_dist_ratio: float = 0.35  # UNVALIDATED
    diacritic_x_margin_ratio: float = 0.55  # UNVALIDATED
    hook_trim_ms: float = 150.0  # UNVALIDATED
    hook_min_turn_deg: float = 75.0  # UNVALIDATED

    def validate(self) -> "StrokeCleanerConfig":
        if self.strength not in STRENGTH_PRESETS:
            raise ValueError(f"Unsupported noise filter strength: {self.strength!r}")
        return self


def cleaner_config_for_strength(strength: str = "balanced", **overrides: Any) -> StrokeCleanerConfig:
    key = str(strength or "balanced").strip().lower()
    if key not in STRENGTH_PRESETS:
        key = "balanced"
    merged = {"strength": key, **STRENGTH_PRESETS[key], **overrides}
    valid_fields = {k: v for k, v in merged.items() if k in StrokeCleanerConfig.__dataclass_fields__}
    return StrokeCleanerConfig(**valid_fields).validate()


def _dist(a: list[float], b: list[float]) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def _path_len(pts: list[list[float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _bbox(pts: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _turn_angle_deg(p0: list[float], p1: list[float], p2: list[float]) -> float:
    v1x, v1y = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
    v2x, v2y = float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 <= 1e-6 or n2 <= 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _normalize_stroke_inputs(raw_strokes: list[Any]) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    for st in raw_strokes or []:
        pts_raw = st.get("raw_points") if isinstance(st, dict) else st
        if not pts_raw:
            continue
        clean_pts: list[list[float]] = []
        for p in pts_raw:
            if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1])):
                clean_pts.append([round(float(p[0]), 3), round(float(p[1]), 3)])
        if clean_pts:
            out.append(clean_pts)
    return out


def _reject_spikes_causal(
    pts: list[list[float]],
    times: list[float] | None,
    spike_ratio: float,
    stroke_idx: int,
    removed: list[dict[str, Any]],
) -> tuple[list[list[float]], list[float] | None]:
    if len(pts) < 4 or spike_ratio >= 100.0:
        return [list(p) for p in pts], (list(times) if times is not None else None)

    steps = [_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    steps_sorted = sorted(steps)
    med_step = steps_sorted[len(steps_sorted) // 2] if steps_sorted else 1.0
    floor_step = max(med_step, 4.0)

    kept: list[list[float]] = [list(pts[0])]
    kept_t: list[float] | None = [float(times[0])] if times is not None else None

    i = 1
    while i < len(pts) - 1:
        a = kept[-1]
        b = pts[i]
        c = pts[i + 1]
        dab = _dist(a, b)
        dbc = _dist(b, c)
        dac = _dist(a, c)
        mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5]
        detour = _dist(b, mid)
        is_spike = (
            detour > spike_ratio * floor_step
            and dab > 2.0 * floor_step
            and dbc > 2.0 * floor_step
            and dac < 0.45 * (dab + dbc)
        )
        if is_spike:
            removed.append({"reason": "SPIKE", "stroke_index": stroke_idx, "points": [list(b)]})
        else:
            kept.append(list(b))
            if kept_t is not None and times is not None:
                kept_t.append(float(times[i]))
        i += 1

    kept.append(list(pts[-1]))
    if kept_t is not None and times is not None:
        kept_t.append(float(times[-1]))
    return kept, kept_t


def _trim_entry_exit_hooks(
    pts: list[list[float]],
    times: list[float] | None,
    cfg: StrokeCleanerConfig,
    stroke_idx: int,
    removed: list[dict[str, Any]],
) -> list[list[float]]:
    if len(pts) < 5 or cfg.hook_trim_ms <= 0.0:
        return pts

    x0, y0, x1, y1 = _bbox(pts)
    diag = max(1e-6, math.hypot(x1 - x0, y1 - y0))
    total_len = max(1e-6, _path_len(pts))
    work = [list(p) for p in pts]
    w_t = list(times) if (times is not None and len(times) == len(pts)) else None

    # Check entry tail (up to first 2 points within hook_trim_ms or short tail <= 18% of stroke)
    for _ in range(2):
        if len(work) < 5:
            break
        if w_t is not None and (w_t[1] - w_t[0]) * 1000.0 > cfg.hook_trim_ms:
            break
        seg_len = _dist(work[0], work[1])
        turn = _turn_angle_deg(work[0], work[1], work[2])
        if turn >= cfg.hook_min_turn_deg and seg_len <= 0.18 * total_len and seg_len <= 0.22 * diag:
            removed.append({"reason": "ENTRY_HOOK", "stroke_index": stroke_idx, "points": [work[0], work[1]]})
            work.pop(0)
            if w_t is not None:
                w_t.pop(0)
        else:
            break

    # Check exit tail (up to last 2 points within hook_trim_ms or short tail <= 18% of stroke)
    for _ in range(2):
        if len(work) < 5:
            break
        if w_t is not None and (w_t[-1] - w_t[-2]) * 1000.0 > cfg.hook_trim_ms:
            break
        seg_len = _dist(work[-2], work[-1])
        turn = _turn_angle_deg(work[-3], work[-2], work[-1])
        if turn >= cfg.hook_min_turn_deg and seg_len <= 0.18 * total_len and seg_len <= 0.22 * diag:
            removed.append({"reason": "EXIT_HOOK", "stroke_index": stroke_idx, "points": [work[-2], work[-1]]})
            work.pop()
            if w_t is not None:
                w_t.pop()
        else:
            break

    return work


def _smooth_preserving_corners(
    pts: list[list[float]],
    corner_deg: float,
    alpha: float,
) -> tuple[list[list[float]], int]:
    if len(pts) < 3 or alpha <= 0.0:
        return [list(p) for p in pts], 0
    out = [list(pts[0])]
    corners = 0
    for i in range(1, len(pts) - 1):
        turn = _turn_angle_deg(pts[i - 1], pts[i], pts[i + 1])
        if turn >= corner_deg:
            out.append(list(pts[i]))
            corners += 1
        else:
            w_nb = 0.5 * alpha
            w_c = 1.0 - alpha
            nx = w_nb * pts[i - 1][0] + w_c * pts[i][0] + w_nb * pts[i + 1][0]
            ny = w_nb * pts[i - 1][1] + w_c * pts[i][1] + w_nb * pts[i + 1][1]
            out.append([round(nx, 3), round(ny, 3)])
    out.append(list(pts[-1]))
    return out, corners


def _point_to_bbox_distance(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def clean_strokes(
    raw_strokes: list[Any],
    *,
    timestamps: list[list[float]] | None = None,
    config: StrokeCleanerConfig | None = None,
) -> dict[str, Any]:
    """Run reversible multi-stage cleanup on raw 2D strokes with diacritic & corner protection."""
    cfg = (config or StrokeCleanerConfig()).validate()
    norm_raw = _normalize_stroke_inputs(raw_strokes)
    if not norm_raw or cfg.strength == "off":
        return {
            "raw_strokes": norm_raw,
            "cleaned_strokes": [list(list(p) for p in st) for st in norm_raw],
            "removed_segments": [],
            "hook_trimmed_count": 0,
            "diacritics_protected": 0,
            "corners_preserved": 0,
            "config": asdict(cfg),
        }

    removed: list[dict[str, Any]] = []
    stage1: list[list[list[float]]] = []
    corners_total = 0

    for s_idx, st in enumerate(norm_raw):
        st_t = timestamps[s_idx] if (timestamps is not None and s_idx < len(timestamps)) else None
        no_spikes, t_after = _reject_spikes_causal(st, st_t, cfg.spike_jump_ratio, s_idx, removed)
        trimmed = _trim_entry_exit_hooks(no_spikes, t_after, cfg, s_idx, removed)
        smoothed, c_cnt = _smooth_preserving_corners(trimmed, cfg.corner_angle_deg, cfg.smooth_alpha)
        corners_total += c_cnt
        stage1.append(smoothed)

    # Multi-stroke blip filter with strict diacritic + crossbar protection
    diacritics_protected = 0
    if len(stage1) >= 2 and cfg.blip_max_points > 0:
        lengths = [_path_len(s) for s in stage1]
        main_idx = max(range(len(stage1)), key=lambda idx: (lengths[idx], len(stage1[idx])))
        body_pts = stage1[main_idx]
        bx0, by0, bx1, by1 = _bbox(body_pts)
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        bdiag = max(4.0, math.hypot(bw, bh))
        x_margin = max(12.0, cfg.diacritic_x_margin_ratio * max(bw, bdiag * 0.4))

        final_strokes: list[list[list[float]]] = []
        for s_idx, st in enumerate(stage1):
            if s_idx == main_idx:
                final_strokes.append(st)
                continue
            slen = lengths[s_idx]
            mx = sum(p[0] for p in st) / len(st)
            my = sum(p[1] for p in st) / len(st)
            gap = _point_to_bbox_distance(mx, my, (bx0, by0, bx1, by1))

            is_minor_blip = (
                len(st) <= cfg.blip_max_points
                and slen <= cfg.blip_max_length_ratio * bdiag
            )
            if not is_minor_blip:
                final_strokes.append(st)
                continue

            # Strict diacritic protection: marks above or below vertically aligned x-span (i, j, ?, !, :)
            if cfg.protect_diacritics:
                aligned_x = (bx0 - x_margin) <= mx <= (bx1 + x_margin)
                is_upper_diacritic = aligned_x and my <= by0 + 0.35 * bh
                is_punctuation_dot = aligned_x and my >= by1 - 0.25 * bh and gap <= 0.75 * bdiag
                is_intersecting_bar = gap <= cfg.blip_min_dist_ratio * bdiag
                if is_upper_diacritic or is_punctuation_dot or is_intersecting_bar:
                    diacritics_protected += 1
                    final_strokes.append(st)
                    continue

            if gap >= cfg.blip_min_dist_ratio * bdiag:
                removed.append({"reason": "STRAY_BLIP", "stroke_index": s_idx, "points": [list(p) for p in st]})
            else:
                final_strokes.append(st)
        cleaned = final_strokes
    else:
        cleaned = stage1

    hook_trimmed = sum(1 for seg in removed if seg.get("reason") in ("ENTRY_HOOK", "EXIT_HOOK"))
    return {
        "raw_strokes": norm_raw,
        "cleaned_strokes": cleaned,
        "removed_segments": removed,
        "hook_trimmed_count": hook_trimmed,
        "diacritics_protected": diacritics_protected,
        "corners_preserved": corners_total,
        "config": asdict(cfg),
    }
