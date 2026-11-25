# Edge trimming module for transit-stroke suppression
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from airwrite.config import Config
from airwrite.pen_controller import PenController, State


class TrimReason(Enum):
    """Reason for trimming a stroke segment."""
    RELEASE_TAIL = "release_tail"       # trailing ink after trigger release
    ONSET_LEAD_IN = "onset_lead_in"     # fast start before full control
    HELD_LETTER_TRANSIT = "held_letter" # sustained trigger between letters
    WORD_JUMP = "word_jump"             # large jump across word gap
    TRACKING_SPIKE = "tracking_spike"   # tracking loss during stroke


@dataclass
class TrimOp:
    """Operation recording a stroke trim."""
    stroke_id: int          # index into session canvas strokes
    start_idx: int          # first sample index to keep (inclusive)
    end_idx: Optional[int]  # first sample index to remove (exclusive); None = keep all after start
    reason: TrimReason      # why this trim was applied
    user_lag_ms: float = 0.0  # per-user lag from calibration S4, for scaling


@dataclass
class TrimResult:
    """Result of applying a trim to a stroke."""
    stroke_id: int
    trimmed_start_idx: int   # original index where trimming started
    kept_start_idx: int      # new index in trimmed/stroke after trim
    kept_end_idx: int        # new end index after trim
    reason: TrimReason
    path_removed_px: float   # path length of removed segment
    raw_points_unchanged: bool = True  # always True by design