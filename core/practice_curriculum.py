"""Guided practice curriculum: SYMBOLS → LETTERS → WORDS → SENTENCES → FREE WRITING.

Responsibility E (Guided practice and movement recording). Defines exercise
targets as single-line stroke guides (never font outlines), tracks trial state,
and records raw observations for personalization. Camera-free and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Optional


class Stage(str, Enum):
    SYMBOLS = "symbols"
    LETTERS = "letters"
    WORDS = "words"
    SENTENCES = "sentences"
    FREE = "free_writing"


class ExerciseStatus(str, Enum):
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class StrokeGuide:
    """A single-line stroke guide: list of (x, y) canvas points to draw."""
    points: tuple[tuple[float, float], ...]
    name: str
    start: tuple[float, float] = (0.0, 0.0)


@dataclass
class Exercise:
    """One practice attempt: target shown, movement recorded, result stored."""
    stage: Stage
    exercise_id: str
    target: StrokeGuide
    status: ExerciseStatus = ExerciseStatus.READY
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    samples: list[dict] = field(default_factory=list)
    ink_strokes: list[list[tuple[float, float]]] = field(default_factory=list)
    trigger_transitions: list[dict] = field(default_factory=list)
    interrupted: bool = False
    completed: bool = False
    skip_allowed: bool = True

    def start(self) -> None:
        self.status = ExerciseStatus.IN_PROGRESS
        self.start_time = time.monotonic()
        self.interrupted = False
        self.completed = False

    def add_sample(self, t: float, x: float, y: float, valid: bool,
                   reason: str, trigger: bool, stroke_id: int | None = None,
                   target_x: float | None = None, target_y: float | None = None,
                   raw_x: float | None = None, raw_y: float | None = None,
                   filt_x: float | None = None, filt_y: float | None = None) -> None:
        """Record one observation. Invalid gaps are preserved, never interpolated."""
        self.samples.append({
            "t": t, "x": x, "y": y, "valid": valid, "reason": reason,
            "trigger": trigger, "stroke_id": stroke_id,
            "target_x": target_x, "target_y": target_y,
            "raw_x": raw_x if raw_x is not None else x,
            "raw_y": raw_y if raw_y is not None else y,
            "filt_x": filt_x if filt_x is not None else x,
            "filt_y": filt_y if filt_y is not None else y,
        })

    def add_ink(self, points: list[tuple[float, float]]) -> None:
        if points:
            self.ink_strokes.append([tuple(map(float, p)) for p in points])

    def add_trigger(self, t: float, pressed: bool, stroke_id: int | None = None) -> None:
        self.trigger_transitions.append({"t": t, "pressed": pressed, "stroke_id": stroke_id})

    def finish(self, completed: bool = False, interrupted: bool = False) -> None:
        self.end_time = time.monotonic()
        self.completed = completed
        self.interrupted = interrupted
        self.status = (ExerciseStatus.COMPLETED if completed
                       else ExerciseStatus.SKIPPED if interrupted
                       else ExerciseStatus.COMPLETED)

    def duration(self) -> float:
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time

    def valid_sample_count(self) -> int:
        return sum(1 for s in self.samples if s.get("valid", False))

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.value,
            "exercise_id": self.exercise_id,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration(),
            "samples": self.samples,
            "ink_strokes": self.ink_strokes,
            "trigger_transitions": self.trigger_transitions,
            "completed": self.completed,
            "interrupted": self.interrupted,
        }


def _line(p0: tuple[float, float], p1: tuple[float, float], n: int = 50
          ) -> list[tuple[float, float]]:
    return [(p0[0] + (p1[0] - p0[0]) * i / (n - 1),
             p0[1] + (p1[1] - p0[1]) * i / (n - 1)) for i in range(n)]


def _circle(center: tuple[float, float], r: float, n: int = 100
            ) -> list[tuple[float, float]]:
    return [(center[0] + r * math.cos(2 * math.pi * i / n),
             center[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


SYMBOL_EXERCISES: list[tuple[str, StrokeGuide]] = [
    ("dot", StrokeGuide(tuple([(0.5, 0.5)]), "Dot — hold steady", start=(0.5, 0.5))),
    ("horizontal_line", StrokeGuide(tuple(_line((0.3, 0.5), (0.7, 0.5))),
                                     "Horizontal line — left to right", start=(0.3, 0.5))),
    ("horizontal_line_back", StrokeGuide(tuple(_line((0.7, 0.5), (0.3, 0.5))),
                                          "Horizontal line — right to left", start=(0.7, 0.5))),
    ("vertical_line_down", StrokeGuide(tuple(_line((0.5, 0.3), (0.5, 0.7))),
                                       "Vertical line — top to bottom", start=(0.5, 0.3))),
    ("vertical_line_up", StrokeGuide(tuple(_line((0.5, 0.7), (0.5, 0.3))),
                                     "Vertical line — bottom to top", start=(0.5, 0.7))),
    ("diagonal_down", StrokeGuide(tuple(_line((0.3, 0.3), (0.7, 0.7))),
                                   "Diagonal line — down-right", start=(0.3, 0.3))),
    ("diagonal_up", StrokeGuide(tuple(_line((0.3, 0.7), (0.7, 0.3))),
                                 "Diagonal line — up-right", start=(0.3, 0.7))),
    ("circle", StrokeGuide(tuple(_circle((0.5, 0.5), 0.18)), "Circle — close the loop", start=(0.68, 0.5))),
    ("arc", StrokeGuide(tuple([(0.5 + 0.18 * math.cos(a), 0.5 + 0.18 * math.sin(a))
                              for a in [math.pi * i / 40 for i in range(41)]]),
                        "Arc — partial loop", start=(0.68, 0.5))),
    ("l_corner", StrokeGuide(tuple(_line((0.4, 0.6), (0.4, 0.3), 25) +
                                _line((0.4, 0.3), (0.6, 0.3), 25)),
                             "L-shape — sharp corner", start=(0.4, 0.6))),
    ("plus_sign", StrokeGuide(tuple(_line((0.5, 0.35), (0.5, 0.65), 30) +
                                 _line((0.35, 0.5), (0.65, 0.5), 30)),
                               "Plus sign — two strokes, pen lift", start=(0.5, 0.35))),
    ("figure_eight", StrokeGuide(tuple([(0.5 + 0.18 * math.sin(a), 0.5 + 0.18 * math.sin(2 * a))
                                       for a in [2 * math.pi * i / 80 for i in range(81)]]),
                                  "Figure-eight — loop closure", start=(0.5, 0.5))),
    ("separate_dots", StrokeGuide(tuple([(0.4, 0.4), (0.6, 0.4), (0.4, 0.6), (0.6, 0.6)]),
                                  "Separate dots — pen lifts", start=(0.4, 0.4))),
]


def _letter_strokes(strokes: list[list[tuple[float, float]]],
                    name: str) -> list[StrokeGuide]:
    return [StrokeGuide(tuple(s), name, start=s[0]) for s in strokes]


LETTER_EXERCISES: dict[str, list[StrokeGuide]] = {
    "l": _letter_strokes([[(0.45, 0.7), (0.45, 0.3)]], "l — straight downstroke"),
    "i": _letter_strokes([[(0.45, 0.7), (0.45, 0.35)], [(0.45, 0.25), (0.45, 0.25)]],
                         "i — stem and dot"),
    "t": _letter_strokes([[(0.45, 0.7), (0.45, 0.3)], [(0.38, 0.4), (0.52, 0.4)]],
                         "t — stem and cross"),
    "c": _letter_strokes([[(0.58, 0.45), (0.5, 0.5), (0.58, 0.55)]], "c — open curve"),
    "o": _letter_strokes([tuple(_circle((0.5, 0.5), 0.15))], "o — closed loop"),
    "e": _letter_strokes([[(0.6, 0.5), (0.52, 0.5), (0.5, 0.45), (0.58, 0.5), (0.5, 0.55)]],
                         "e — curve with inner stroke"),
    "n": _letter_strokes([[(0.42, 0.7), (0.42, 0.3), (0.5, 0.7), (0.5, 0.3)]],
                         "n — arch down-up"),
    "m": _letter_strokes([[(0.4, 0.7), (0.4, 0.3), (0.48, 0.7), (0.48, 0.3),
                           (0.56, 0.7), (0.56, 0.3)]], "m — three arches"),
    "u": _letter_strokes([[(0.42, 0.3), (0.42, 0.7), (0.5, 0.3), (0.5, 0.7)]],
                         "u — curve down-up"),
    "j": _letter_strokes([[(0.48, 0.3), (0.48, 0.7), (0.5, 0.75)], [(0.48, 0.2), (0.48, 0.2)]],
                         "j — descender and dot"),
    "g": _letter_strokes([tuple(_circle((0.46, 0.45), 0.12)),
                          [(0.46, 0.33), (0.46, 0.75)]], "g — loop and descender"),
    "y": _letter_strokes([[(0.44, 0.3), (0.5, 0.5), (0.44, 0.7), (0.5, 0.85)]],
                         "y — V and descender"),
    "a": _letter_strokes([tuple(_circle((0.46, 0.45), 0.12)),
                          [(0.46, 0.45), (0.46, 0.3)]], "a — bowl and stem"),
    "b": _letter_strokes([[(0.44, 0.3), (0.44, 0.7)], tuple(_circle((0.5, 0.55), 0.12))],
                         "b — stem and bowl"),
    "d": _letter_strokes([tuple(_circle((0.54, 0.45), 0.12)),
                          [(0.54, 0.45), (0.54, 0.7)]], "d — bowl and stem"),
    "p": _letter_strokes([[(0.46, 0.3), (0.46, 0.75)], tuple(_circle((0.46, 0.55), 0.12))],
                         "p — descender and bowl"),
    "r": _letter_strokes([[(0.44, 0.3), (0.44, 0.6)], [(0.44, 0.45), (0.52, 0.45)]],
                         "r — stem and shoulder"),
    "s": _letter_strokes([[(0.58, 0.35), (0.52, 0.45), (0.58, 0.55), (0.52, 0.65)]],
                         "s — serpentine curve"),
    "f": _letter_strokes([[(0.47, 0.3), (0.47, 0.7)], [(0.4, 0.45), (0.54, 0.45)]],
                         "f — stem and cross"),
    "h": _letter_strokes([[(0.44, 0.3), (0.44, 0.7), (0.52, 0.7), (0.52, 0.4)]],
                         "h — stem and arch"),
    "k": _letter_strokes([[(0.44, 0.3), (0.44, 0.7)], [(0.44, 0.5), (0.54, 0.35)],
                          [(0.44, 0.5), (0.54, 0.65)]], "k — stem and arms"),
    "q": _letter_strokes([tuple(_circle((0.46, 0.45), 0.12)), [(0.52, 0.5), (0.58, 0.65)]],
                         "q — loop and tail"),
    "v": _letter_strokes([[(0.44, 0.3), (0.5, 0.7), (0.56, 0.3)]], "v — V shape"),
    "w": _letter_strokes([[(0.42, 0.3), (0.47, 0.7), (0.52, 0.3), (0.57, 0.7), (0.62, 0.3)]],
                         "w — double V"),
    "x": _letter_strokes([[(0.42, 0.3), (0.58, 0.7)], [(0.58, 0.3), (0.42, 0.7)]],
                         "x — crossing diagonals"),
    "z": _letter_strokes([[(0.42, 0.3), (0.58, 0.3), (0.42, 0.7)]], "z — horizontal-diagonal"),
}

ALL_LETTERS = "abcdefghijklmnopqrstuvwxyz"


WORD_EXERCISES: dict[str, list[StrokeGuide]] = {
    "hi": [_letter_strokes([[(0.35, 0.5), (0.35, 0.3), (0.35, 0.7)]], "h"),
           _letter_strokes([[(0.48, 0.5), (0.48, 0.3), (0.48, 0.7)]], "i")],
    "cat": [_letter_strokes([[(0.3, 0.5), (0.35, 0.3), (0.4, 0.5)]], "c"),
            _letter_strokes([[(0.45, 0.5), (0.45, 0.3), (0.45, 0.7)]], "a"),
            _letter_strokes([[(0.52, 0.5), (0.52, 0.3), (0.52, 0.7)]], "t")],
    "hello": [_letter_strokes([[(0.25, 0.5), (0.25, 0.3), (0.25, 0.7)]], "h"),
              _letter_strokes([[(0.34, 0.5), (0.34, 0.3), (0.34, 0.7)]], "e"),
              _letter_strokes([[(0.43, 0.5), (0.43, 0.3), (0.43, 0.7)]], "l"),
              _letter_strokes([[(0.52, 0.5), (0.52, 0.3), (0.52, 0.7)]], "l"),
              _letter_strokes([[(0.61, 0.5), (0.61, 0.3), (0.61, 0.7)]], "o")],
    "write": [_letter_strokes([[(0.22, 0.5), (0.22, 0.3), (0.22, 0.7)]], "w"),
              _letter_strokes([[(0.34, 0.5), (0.34, 0.3), (0.34, 0.7)]], "r"),
              _letter_strokes([[(0.46, 0.5), (0.46, 0.3), (0.46, 0.7)]], "i"),
              _letter_strokes([[(0.58, 0.5), (0.58, 0.3), (0.58, 0.7)]], "t"),
              _letter_strokes([[(0.7, 0.5), (0.7, 0.3), (0.7, 0.7)]], "e")],
    "my_name": [_letter_strokes([[(0.22, 0.5), (0.22, 0.3), (0.22, 0.7)]], "m"),
                _letter_strokes([[(0.36, 0.5), (0.36, 0.3), (0.36, 0.7)]], "y")],
}

SENTENCE_EXERCISES: dict[str, list[StrokeGuide]] = {
    "I_can_write": [_letter_strokes([[(0.3, 0.4), (0.3, 0.3), (0.3, 0.5)]], "I"),
                    _letter_strokes([[(0.42, 0.5), (0.42, 0.3), (0.42, 0.7)]], "c"),
                    _letter_strokes([[(0.54, 0.5), (0.54, 0.3), (0.54, 0.7)]], "a"),
                    _letter_strokes([[(0.66, 0.5), (0.66, 0.3), (0.66, 0.7)]], "n")],
    "This_is_my_first": [_letter_strokes([[(0.2, 0.5), (0.2, 0.3), (0.2, 0.7)]], "T"),
                         _letter_strokes([[(0.32, 0.5), (0.32, 0.3), (0.32, 0.7)]], "h"),
                         _letter_strokes([[(0.44, 0.5), (0.44, 0.3), (0.44, 0.7)]], "i"),
                         _letter_strokes([[(0.56, 0.5), (0.56, 0.3), (0.56, 0.7)]], "s")],
}




