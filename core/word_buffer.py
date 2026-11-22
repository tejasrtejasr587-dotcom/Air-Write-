"""WordBuffer state machine managing OPEN (accumulating strokes) -> COMPLETE transitions.

Letters stay as ink while the word is open. Font conversion, recognition,
and word alignment happen only on WORD_COMPLETE.
"""
from __future__ import annotations

from enum import Enum
from typing import Callable, List, Optional


class WordBufferState(str, Enum):
    OPEN = "OPEN"
    COMPLETE = "COMPLETE"


class WordBuffer:
    """Tracks open/completed word state and manages word completion triggers."""

    def __init__(
        self,
        t_word: float = 3.0,
        late_attach_window: float = 1.0,
        gesture_trigger: Optional[Callable[[], bool]] = None,
    ):
        self.state = WordBufferState.OPEN
        self.current_word_id: Optional[int] = None
        self.stroke_ids: List[int] = []
        self.last_stroke_end: Optional[float] = None
        self.completed_at: Optional[float] = None
        self.t_word = float(t_word)
        self.late_attach_window = float(late_attach_window)
        self.gesture_trigger = gesture_trigger

    @property
    def is_open(self) -> bool:
        return self.state == WordBufferState.OPEN

    @property
    def is_complete(self) -> bool:
        return self.state == WordBufferState.COMPLETE

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "current_word_id": self.current_word_id,
            "stroke_ids": list(self.stroke_ids),
            "last_stroke_end": self.last_stroke_end,
            "completed_at": self.completed_at,
        }

    def restore(self, snap: dict):
        self.state = snap["state"]
        self.current_word_id = snap["current_word_id"]
        self.stroke_ids = list(snap["stroke_ids"])
        self.last_stroke_end = snap["last_stroke_end"]
        self.completed_at = snap["completed_at"]

    def open_word(self, word_id: int):
        self.state = WordBufferState.OPEN
        self.current_word_id = word_id
        self.stroke_ids = []
        self.completed_at = None

    def reopen_word(self, word_id: int):
        self.state = WordBufferState.OPEN
        self.current_word_id = word_id
        self.completed_at = None

    def add_stroke(self, stroke_id: int, word_id: int, end_time: float):
        if self.current_word_id is None or self.current_word_id != word_id:
            self.current_word_id = word_id
            self.stroke_ids = []
        if stroke_id not in self.stroke_ids:
            self.stroke_ids.append(stroke_id)
        self.last_stroke_end = end_time

    def remove_stroke(self, stroke_id: int):
        if stroke_id in self.stroke_ids:
            self.stroke_ids.remove(stroke_id)

    def trigger_complete(self, now: float) -> bool:
        """Transitions OPEN -> COMPLETE. Returns True if transition occurred, False if already COMPLETE."""
        if self.state == WordBufferState.COMPLETE:
            return False
        self.state = WordBufferState.COMPLETE
        self.completed_at = now
        return True

    def to_dict(self, now: Optional[float] = None) -> dict:
        remaining = 0.0
        if self.is_open and self.last_stroke_end is not None and self.t_word > 0 and now is not None:
            remaining = max(0.0, self.t_word - (now - self.last_stroke_end))
        return {
            "state": self.state.value,
            "current_word_id": self.current_word_id,
            "stroke_count": len(self.stroke_ids),
            "t_word": self.t_word,
            "time_remaining": remaining,
        }
