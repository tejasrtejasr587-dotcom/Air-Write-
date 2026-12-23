# Edge trimming module for transit-stroke suppression
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import List, Optional, Sequence, Tuple

from airwrite.config import Config


class TrimReason(Enum):
    """Reason for trimming a stroke segment."""
    RELEASE_TAIL = "release_tail"        # trailing ink after trigger release
    ONSET_LEAD_IN = "onset_lead_in"      # fast start before full control
    HELD_LETTER_TRANSIT = "held_letter"  # sustained trigger between letters
    WORD_JUMP = "word_jump"              # large jump across word gap
    TRACKING_SPIKE = "tracking_spike"    # tracking loss during stroke


@dataclass
class TrimOp:
    """Operation recording a stroke trim."""
    stroke_id: int            # index into session canvas strokes
    start_idx: int            # first sample index to keep (inclusive)
    end_idx: Optional[int]    # first sample index to remove (exclusive); None = keep all after start
    reason: TrimReason        # why this trim was applied
    user_lag_ms: float = 0.0  # per-user lag from calibration S4, for scaling


@dataclass
class TrimResult:
    """Result of applying a trim to a stroke."""
    stroke_id: int
    trimmed_start_idx: int   # first trimmed sample index, or 0 when no leading samples are trimmed
    kept_start_idx: int      # inclusive start index in original stroke
    kept_end_idx: int        # exclusive end index in original stroke
    reason: TrimReason
    path_removed_px: float   # path length of removed segment(s) in canvas pixels
    raw_points_unchanged: bool = True  # always True by design

    @property
    def removed_length_px(self) -> float:
        """Alias for path_removed_px in canvas pixels."""
        return self.path_removed_px


def path_length_xy(points: Sequence[Tuple[float, float]]) -> float:
    """Compute cumulative Euclidean arc length across consecutive finite XY points."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    prev_x, prev_y = float(points[0][0]), float(points[0][1])
    for pt in points[1:]:
        cur_x, cur_y = float(pt[0]), float(pt[1])
        if (
            math.isfinite(prev_x)
            and math.isfinite(prev_y)
            and math.isfinite(cur_x)
            and math.isfinite(cur_y)
        ):
            total += math.hypot(cur_x - prev_x, cur_y - prev_y)
        prev_x, prev_y = cur_x, cur_y
    return float(total)


def _scale_points_to_canvas_px(
    points: Sequence[Tuple[float, float]],
    config: Config,
) -> List[Tuple[float, float]]:
    """Convert normalized [0..1] capture coordinates to canvas pixels; pass pixel points through."""
    if not points:
        return []
    max_abs = max(
        (max(abs(float(p[0])), abs(float(p[1]))) for p in points if math.isfinite(float(p[0])) and math.isfinite(float(p[1]))),
        default=0.0,
    )
    if max_abs <= 1.5:
        sx = max(1.0, float(getattr(config, "canvas_width", 960)) - 1.0)
        sy = max(1.0, float(getattr(config, "canvas_height", 640)) - 1.0)
        return [(float(p[0]) * sx, float(p[1]) * sy) for p in points]
    return [(float(p[0]), float(p[1])) for p in points]


def _is_spike_flagged(flag: object) -> bool:
    """Interpret tracking_flags entries cleanly (bool, int, str, or None)."""
    if flag is None:
        return False
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, (int, float)):
        return bool(flag)
    txt = str(flag).strip().upper()
    return txt not in ("", "OK", "NONE", "VALID", "FALSE", "0")


def trim_stroke(
    raw_points: Sequence[Tuple[float, float]],
    timestamps: Sequence[float],
    trigger_signal: Sequence[bool],
    tracking_flags: Sequence[object],
    config: Config,
    reason: TrimReason,
    user_lag_ms: float = 0.0,
    *,
    stroke_id: int = 0,
) -> TrimResult:
    """Non-destructively compute kept bounds [kept_start_idx, kept_end_idx) for a stroke."""
    n = len(raw_points)
    if n <= 1:
        return TrimResult(
            stroke_id=stroke_id,
            trimmed_start_idx=0,
            kept_start_idx=0,
            kept_end_idx=n,
            reason=reason,
            path_removed_px=0.0,
            raw_points_unchanged=True,
        )

    scaled = _scale_points_to_canvas_px(raw_points, config)
    kept_start = 0
    kept_end = n
    lag_s = max(0.0, float(user_lag_ms)) / 1000.0 if math.isfinite(float(user_lag_ms)) else 0.0

    if reason == TrimReason.RELEASE_TAIL:
        on_indices = [i for i in range(min(n, len(trigger_signal))) if bool(trigger_signal[i])]
        if on_indices:
            last_on = on_indices[-1]
            kept_end = last_on + 1
            if lag_s > 0.0 and len(timestamps) >= kept_end:
                t_cut = float(timestamps[last_on]) - lag_s
                while kept_end > 1 and float(timestamps[kept_end - 1]) > t_cut:
                    kept_end -= 1
    elif reason == TrimReason.ONSET_LEAD_IN:
        on_indices = [i for i in range(min(n, len(trigger_signal))) if bool(trigger_signal[i])]
        if on_indices:
            first_on = on_indices[0]
            kept_start = min(first_on, n - 1)
            if lag_s > 0.0 and len(timestamps) >= n:
                t_start = float(timestamps[kept_start]) + lag_s
                while kept_start < n - 1 and float(timestamps[kept_start]) < t_start:
                    kept_start += 1
    elif reason == TrimReason.TRACKING_SPIKE:
        flag_len = min(n, len(tracking_flags))
        if flag_len > 0:
            while kept_start < flag_len and kept_start < n - 1 and _is_spike_flagged(tracking_flags[kept_start]):
                kept_start += 1
            while kept_end > kept_start + 1 and (kept_end - 1) < flag_len and _is_spike_flagged(tracking_flags[kept_end - 1]):
                kept_end -= 1
    elif reason in (TrimReason.HELD_LETTER_TRANSIT, TrimReason.WORD_JUMP):
        # Conservative boundary cleanup for un-triggered leading/trailing samples; never empties a stroke.
        on_indices = [i for i in range(min(n, len(trigger_signal))) if bool(trigger_signal[i])]
        if on_indices:
            kept_start = min(on_indices[0], n - 1)
            kept_end = max(kept_start + 1, on_indices[-1] + 1)

    if kept_end <= kept_start:
        kept_end = min(n, kept_start + 1)

    removed_px = 0.0
    if kept_start > 0:
        removed_px += path_length_xy(scaled[:kept_start + 1])
    if kept_end < n:
        removed_px += path_length_xy(scaled[kept_end - 1:])

    return TrimResult(
        stroke_id=stroke_id,
        trimmed_start_idx=0,
        kept_start_idx=kept_start,
        kept_end_idx=kept_end,
        reason=reason,
        path_removed_px=round(float(removed_px), 6),
        raw_points_unchanged=True,
    )