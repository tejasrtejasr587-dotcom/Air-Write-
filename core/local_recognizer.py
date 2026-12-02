"""Real non-blocking offline & optional TrOCR handwriting-to-font recognizer.

Combines:
- Clean anti-aliased word bitmap rendering (zero UI chrome, guides, or live cursors;
  preserves delayed dots and crossbars while leveling/deslanting via line_aligner).
- Tier 1 (`LocalOfflineRecognizer`): always-available CPU-lightweight recognizer using
  built-in a-z, A-Z, 0-9 vector & bitmap prototypes + 80D spatial-directional ink
  features + stroke-cluster segmentation + valley splitting + personal Confirm & Learn
  memory (`personal_handwriting.json`) + lightweight bigram/lexicon rescoring.
- Tier 2 (`TrOCRAdapter`): optional locally cached `microsoft/trocr-small-handwritten`
  adapter (`local_files_only=True`; never downloads or fabricates weights).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable

import cv2
import numpy as np

from core.dataset.combined_model import extract_ink_features
from core.dual_view import (
    RecognitionResult,
    RecognitionStatus,
    RecognizerProvider,
    WordGeometry,
)
from core.line_aligner import Mark, deslant, rotation

PATCH_SIZE = 16
RECOGNITION_OK_THRESHOLD = 0.55
MAX_WORD_TEMPLATES = 250
MAX_CHAR_VARIANTS = 6

_COMMON_WORDS: frozenset[str] = frozenset({
    "a", "i", "in", "is", "it", "to", "of", "on", "no", "ok", "or", "an", "as", "at",
    "be", "by", "do", "go", "he", "hi", "if", "me", "my", "so", "up", "us", "we",
    "air", "and", "are", "art", "bad", "bag", "bar", "bat", "bed", "big", "bit", "box",
    "boy", "bus", "but", "buy", "can", "cap", "car", "cat", "cup", "cut", "day", "did",
    "dog", "dot", "dry", "ear", "eat", "end", "eye", "far", "fix", "fly", "for", "fun",
    "get", "god", "got", "had", "has", "hat", "her", "him", "his", "hit", "hot", "how",
    "ice", "ink", "its", "job", "key", "kid", "let", "lie", "lip", "log", "lot", "low",
    "man", "map", "may", "men", "mix", "mom", "net", "new", "not", "now", "odd", "off",
    "old", "one", "our", "out", "own", "pad", "pan", "pay", "pen", "pet", "pie", "pin",
    "pot", "put", "ran", "raw", "red", "run", "sad", "sat", "saw", "say", "sea", "see",
    "set", "she", "sit", "six", "sky", "sun", "tap", "tea", "ten", "the", "tie", "tip",
    "top", "toy", "try", "two", "use", "van", "war", "way", "web", "wet", "who", "why",
    "win", "yes", "yet", "you", "zoo", "able", "airwrite", "back", "ball", "band", "base",
    "best", "blue", "book", "both", "call", "came", "card", "care", "case", "city", "code",
    "cold", "come", "cool", "copy", "dark", "data", "date", "deep", "desk", "done", "door",
    "down", "draw", "drop", "dual", "each", "easy", "edge", "edit", "else", "even", "ever",
    "face", "fact", "fall", "fast", "feel", "file", "fill", "find", "fine", "fire", "five",
    "flow", "font", "food", "foot", "form", "four", "free", "from", "full", "game", "gave",
    "girl", "give", "glad", "goal", "gold", "good", "gray", "grow", "half", "hand", "hard",
    "have", "head", "hear", "heat", "help", "here", "high", "hold", "home", "hope", "hour",
    "idea", "into", "item", "just", "keep", "kind", "king", "knew", "know", "land", "last",
    "late", "lead", "left", "less", "life", "like", "line", "link", "list", "live", "lock",
    "long", "look", "loss", "lost", "love", "made", "main", "make", "many", "mark", "mask",
    "mean", "meet", "mind", "mine", "miss", "mode", "more", "most", "move", "much", "must",
    "name", "near", "need", "next", "nice", "nine", "none", "noon", "norm", "note", "only",
    "open", "over", "page", "pair", "part", "pass", "past", "path", "peak", "pick", "plan",
    "play", "plot", "plus", "poor", "port", "post", "pure", "push", "rain", "read", "real",
    "rest", "rich", "ride", "ring", "rise", "road", "rock", "role", "room", "root", "rule",
    "safe", "said", "same", "save", "scan", "seed", "seem", "seen", "self", "send", "sent",
    "shoe", "shop", "shot", "show", "shut", "side", "sign", "size", "skin", "slow", "snap",
    "snow", "soft", "soil", "sold", "some", "song", "soon", "sort", "spot", "star", "stay",
    "step", "stop", "such", "suit", "sure", "take", "talk", "tall", "task", "team", "tell",
    "term", "test", "text", "than", "that", "them", "then", "they", "thin", "this", "thus",
    "time", "tiny", "told", "tone", "took", "tool", "tour", "town", "tree", "trim", "true",
    "turn", "type", "unit", "upon", "used", "user", "very", "view", "void", "wait", "wake",
    "walk", "wall", "want", "warm", "wash", "wave", "weak", "wear", "week", "well", "went",
    "were", "west", "what", "when", "wide", "wife", "wild", "will", "wind", "wine", "wing",
    "wire", "wise", "wish", "with", "wood", "word", "work", "year", "your", "zero", "zone",
    "about", "above", "after", "again", "align", "along", "apple", "being", "below", "board",
    "brain", "bring", "brown", "build", "carry", "cause", "check", "child", "clean", "clear",
    "click", "close", "cloud", "color", "could", "count", "cover", "craft", "cross", "curve",
    "dance", "dream", "drink", "drive", "early", "earth", "eight", "enjoy", "enter", "every",
    "field", "first", "focus", "force", "frame", "fresh", "front", "green", "group", "guide",
    "happy", "heart", "heavy", "hello", "house", "human", "image", "index", "input", "layer",
    "learn", "light", "local", "lower", "lunch", "magic", "match", "maybe", "model", "money",
    "month", "mouse", "music", "never", "night", "noise", "north", "ocean", "offer", "often",
    "order", "other", "paint", "paper", "pause", "peace", "pen", "phone", "place", "plane",
    "plant", "plate", "point", "power", "press", "price", "print", "quick", "quiet", "quite",
    "radio", "raise", "range", "reach", "react", "ready", "reset", "right", "river", "round",
    "scale", "score", "sense", "serve", "seven", "shape", "share", "sharp", "sheet", "shift",
    "short", "shown", "since", "skill", "sleep", "slide", "small", "smart", "smile", "smoke",
    "solid", "solve", "sound", "south", "space", "speak", "speed", "spend", "stage", "stand",
    "start", "state", "still", "stone", "store", "story", "study", "style", "sugar", "table",
    "thank", "their", "there", "these", "thick", "thing", "think", "third", "those", "three",
    "throw", "tight", "today", "total", "touch", "track", "train", "treat", "trend", "trial",
    "trust", "truth", "twice", "under", "until", "upper", "urban", "usage", "valid", "value",
    "video", "voice", "water", "where", "which", "while", "white", "whole", "whose", "woman",
    "world", "worry", "worth", "would", "write", "wrong", "young", "studio", "sample", "letter",
    "single", "stroke", "tablet", "screen", "window", "camera", "finger", "visual", "smooth",
})

_COMMON_BIGRAMS: frozenset[str] = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te",
    "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou",
    "io", "le", "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne", "ea", "ra", "ce",
    "li", "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "el", "ta", "la", "ns", "di",
    "fo", "ho", "pe", "ec", "pr", "no", "ct", "us", "ac", "ot", "il", "tr", "ly", "nc",
    "et", "ut", "ss", "so", "rs", "un", "lo", "wa", "ge", "ie", "wh", "ee", "wi", "em",
    "ad", "ol", "rt", "po", "we", "na", "ul", "ni", "ts", "mo", "ow", "pa", "sh", "qu",
})


def _mark_points_array(mark: Mark) -> np.ndarray:
    pts = np.asarray(mark.raw_points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    return pts


def _align_word_marks(marks: list[Mark]) -> list[tuple[Mark, np.ndarray]]:
    """Level and horizontally deslant word strokes into clean local pixel space."""
    if not marks:
        return []
    body_pts_list = [_mark_points_array(m) for m in marks if not m.accent and not m.is_dot]
    if not body_pts_list:
        body_pts_list = [_mark_points_array(m) for m in marks]
    valid_body = [p for p in body_pts_list if len(p) > 0]
    if not valid_body:
        return []
    body = np.vstack(valid_body)
    bw = max(1.0, float(np.ptp(body[:, 0]))) if len(body) >= 2 else 1.0
    bh = max(1.0, float(np.ptp(body[:, 1]))) if len(body) >= 2 else 1.0
    rot = rotation(body) if (len(body) >= 6 and bw > 1.45 * bh) else np.eye(2)
    shear = deslant(marks, rot=rot, max_deg=18.0) if len(body) >= 4 else np.eye(2)
    xform = rot @ shear
    out: list[tuple[Mark, np.ndarray]] = []
    for m in marks:
        pts = _mark_points_array(m)
        if len(pts) > 0:
            out.append((m, pts @ xform))
    return out


def _strokes_to_patch(
    strokes: Iterable[np.ndarray],
    *,
    size: int = PATCH_SIZE,
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Render strokes into an L2-normalized inverted grayscale square patch."""
    arrs = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    if not arrs:
        return np.zeros((size * size,), dtype=np.float64)
    all_pts = np.vstack(arrs)
    if bounds is None:
        min_x, min_y = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
        max_x, max_y = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    else:
        min_x, min_y, max_x, max_y = bounds
    span = max(1e-5, max_x - min_x, max_y - min_y)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    hi_res = max(32, size * 3)
    draw_span = hi_res - 8.0
    canvas = np.zeros((hi_res, hi_res), dtype=np.uint8)
    thickness = max(2, hi_res // 16)
    for st in arrs:
        pts_px = np.round(((st - np.array([cx, cy])) / span + 0.5) * draw_span + 4.0).astype(np.int32)
        if len(pts_px) == 1:
            cv2.circle(canvas, (int(pts_px[0, 0]), int(pts_px[0, 1])), max(2, thickness), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [pts_px.reshape(-1, 1, 2)], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
    small = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64).reshape(-1)
    norm = float(np.linalg.norm(small))
    return (small / norm) if norm > 1e-8 else small


def render_word_bitmap(
    word_geometry: WordGeometry | None,
    strokes: list[Mark] | tuple[Mark, ...],
    *,
    pad_px: int = 12,
    target_height: int = 64,
    stroke_px: int = 3,
) -> np.ndarray:
    """Render pure black-on-white grayscale bitmap of word strokes (zero UI chrome or cursors)."""
    marks = list(strokes or [])
    if word_geometry is not None:
        filtered = [m for m in marks if m.word_id == word_geometry.word_id]
        if filtered:
            marks = filtered
    aligned = _align_word_marks(marks)
    if not aligned:
        h = max(32, int(target_height) + 2 * pad_px)
        return np.full((h, h), 255, dtype=np.uint8)

    all_pts = np.vstack([pts for _, pts in aligned])
    min_x, min_y = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    max_x, max_y = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    ink_w = max(8.0, max_x - min_x)
    ink_h = max(8.0, max_y - min_y)

    inner_h = max(24, int(target_height))
    scale = inner_h / ink_h
    inner_w = max(inner_h, int(math.ceil(ink_w * scale)))
    out_h = inner_h + 2 * pad_px
    out_w = min(1024, max(out_h, inner_w + 2 * pad_px))
    if inner_w + 2 * pad_px > out_w:
        scale *= (out_w - 2 * pad_px) / max(1.0, ink_w)

    img = np.full((out_h, out_w), 255, dtype=np.uint8)
    for m, pts in aligned:
        scaled = np.column_stack([
            (pts[:, 0] - min_x) * scale + pad_px,
            (pts[:, 1] - min_y) * scale + pad_px,
        ])
        px_pts = np.round(scaled).astype(np.int32)
        if len(px_pts) == 1 or m.is_dot and len(px_pts) <= 2:
            cx_i = int(np.mean(px_pts[:, 0]))
            cy_i = int(np.mean(px_pts[:, 1]))
            cv2.circle(img, (cx_i, cy_i), max(2, stroke_px // 2 + 1), 0, -1, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(
                img,
                [px_pts.reshape(-1, 1, 2)],
                False,
                0,
                thickness=max(1, int(stroke_px)),
                lineType=cv2.LINE_AA,
            )
    return img


def _arc(cx: float, cy: float, rx: float, ry: float, deg0: float, deg1: float, n: int = 18) -> list[tuple[float, float]]:
    ang = np.linspace(math.radians(deg0), math.radians(deg1), n)
    return [(cx + rx * math.cos(float(t)), cy + ry * math.sin(float(t))) for t in ang]


def _seg(*pts: tuple[float, float]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        steps = 8
        for k in range(steps):
            t = k / steps
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    out.append(pts[-1])
    return out


def _build_prototype_specs() -> dict[str, list[list[list[tuple[float, float]]]]]:
    """Canonical vector stroke prototypes spanning a-z, A-Z, and 0-9."""
    specs: dict[str, list[list[list[tuple[float, float]]]]] = {
        # Lowercase letters a-z
        "a": [
            [_arc(0.48, 0.62, 0.24, 0.24, -30, 330), _seg((0.72, 0.40), (0.74, 0.88))],
            [_seg((0.26, 0.44), (0.58, 0.38), (0.72, 0.52), (0.72, 0.88)), _arc(0.48, 0.68, 0.22, 0.18, 0, 350)],
        ],
        "b": [
            [_seg((0.26, 0.12), (0.26, 0.88)), _arc(0.50, 0.64, 0.24, 0.23, 180, -170)],
            [_seg((0.26, 0.12), (0.26, 0.86)) + _arc(0.50, 0.64, 0.24, 0.22, 160, -160)],
        ],
        "c": [
            [_arc(0.54, 0.56, 0.26, 0.28, -45, -315)],
        ],
        "d": [
            [_arc(0.46, 0.64, 0.24, 0.23, 0, 355), _seg((0.70, 0.12), (0.70, 0.88))],
            [_arc(0.46, 0.64, 0.24, 0.23, 30, 360) + _seg((0.70, 0.12), (0.70, 0.88))],
        ],
        "e": [
            [_seg((0.28, 0.56), (0.74, 0.54)) + _arc(0.50, 0.58, 0.25, 0.26, -15, -320)],
        ],
        "f": [
            [_arc(0.56, 0.26, 0.16, 0.14, 0, -180) + _seg((0.40, 0.28), (0.40, 0.88)), _seg((0.22, 0.48), (0.64, 0.48))],
        ],
        "g": [
            [_arc(0.48, 0.46, 0.24, 0.22, 0, 355), _seg((0.72, 0.28), (0.72, 0.82)) + _arc(0.48, 0.78, 0.24, 0.16, 0, 160)],
        ],
        "h": [
            [_seg((0.24, 0.12), (0.24, 0.88)), _arc(0.48, 0.56, 0.24, 0.20, 180, 360) + _seg((0.72, 0.58), (0.72, 0.88))],
            [_seg((0.24, 0.12), (0.24, 0.88), (0.24, 0.52)) + _arc(0.48, 0.52, 0.24, 0.18, 180, 360) + _seg((0.72, 0.54), (0.72, 0.88))],
        ],
        "i": [
            [_seg((0.50, 0.40), (0.50, 0.88)), [(0.50, 0.18), (0.50, 0.20)]],
            [_seg((0.48, 0.42), (0.50, 0.88)), _arc(0.50, 0.18, 0.04, 0.04, 0, 300)],
        ],
        "j": [
            [_seg((0.56, 0.36), (0.56, 0.78)) + _arc(0.40, 0.76, 0.16, 0.16, 0, 165), [(0.56, 0.16), (0.56, 0.18)]],
        ],
        "k": [
            [_seg((0.26, 0.12), (0.26, 0.88)), _seg((0.70, 0.42), (0.28, 0.64), (0.72, 0.88))],
        ],
        "l": [
            [_seg((0.48, 0.12), (0.48, 0.88))],
            [_seg((0.44, 0.12), (0.46, 0.84), (0.62, 0.88))],
        ],
        "m": [
            [_seg((0.14, 0.86), (0.14, 0.42)) + _arc(0.32, 0.52, 0.18, 0.16, 180, 360) + _seg((0.50, 0.54), (0.50, 0.86), (0.50, 0.54)) + _arc(0.68, 0.52, 0.18, 0.16, 180, 360) + _seg((0.86, 0.54), (0.86, 0.86))],
        ],
        "n": [
            [_seg((0.24, 0.86), (0.24, 0.40)) + _arc(0.50, 0.52, 0.26, 0.18, 180, 360) + _seg((0.76, 0.54), (0.76, 0.86))],
        ],
        "o": [
            [_arc(0.50, 0.58, 0.26, 0.28, -90, 270)],
        ],
        "p": [
            [_seg((0.26, 0.32), (0.26, 0.94)), _arc(0.50, 0.52, 0.24, 0.20, 180, -170)],
        ],
        "q": [
            [_arc(0.46, 0.50, 0.24, 0.20, 0, 355), _seg((0.70, 0.32), (0.70, 0.94))],
        ],
        "r": [
            [_seg((0.28, 0.38), (0.28, 0.86)), _arc(0.52, 0.52, 0.22, 0.16, 180, 330)],
            [_seg((0.28, 0.86), (0.28, 0.38)) + _arc(0.52, 0.50, 0.22, 0.14, 180, 335)],
        ],
        "s": [
            [_arc(0.50, 0.46, 0.20, 0.14, -20, -250) + _arc(0.50, 0.74, 0.20, 0.14, -100, 150)],
        ],
        "t": [
            [_seg((0.46, 0.14), (0.46, 0.84)) + _arc(0.58, 0.82, 0.12, 0.08, 180, 45), _seg((0.24, 0.40), (0.68, 0.40))],
            [_seg((0.48, 0.14), (0.48, 0.88)), _seg((0.24, 0.40), (0.72, 0.40))],
        ],
        "u": [
            [_seg((0.24, 0.38), (0.24, 0.68)) + _arc(0.50, 0.66, 0.26, 0.20, 180, 0) + _seg((0.76, 0.68), (0.76, 0.88))],
            [_seg((0.24, 0.38), (0.24, 0.70)) + _arc(0.50, 0.68, 0.26, 0.18, 180, 0) + _seg((0.76, 0.68), (0.76, 0.38))],
        ],
        "v": [
            [_seg((0.22, 0.38), (0.50, 0.86), (0.78, 0.38))],
        ],
        "w": [
            [_seg((0.12, 0.38), (0.30, 0.86), (0.50, 0.48), (0.70, 0.86), (0.88, 0.38))],
        ],
        "x": [
            [_seg((0.24, 0.38), (0.76, 0.86)), _seg((0.76, 0.38), (0.24, 0.86))],
        ],
        "y": [
            [_seg((0.24, 0.38), (0.50, 0.72)), _seg((0.76, 0.38), (0.38, 0.94))],
        ],
        "z": [
            [_seg((0.24, 0.40), (0.76, 0.40), (0.24, 0.86), (0.76, 0.86))],
        ],
        # Uppercase letters A-Z
        "A": [
            [_seg((0.18, 0.88), (0.50, 0.14), (0.82, 0.88)), _seg((0.28, 0.60), (0.72, 0.60))],
        ],
        "B": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _arc(0.46, 0.32, 0.24, 0.18, -90, 90) + _arc(0.48, 0.69, 0.26, 0.19, -90, 90)],
        ],
        "C": [
            [_arc(0.56, 0.50, 0.30, 0.36, -40, -320)],
        ],
        "D": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _arc(0.36, 0.51, 0.42, 0.37, -90, 90)],
        ],
        "E": [
            [_seg((0.26, 0.14), (0.26, 0.88)), _seg((0.26, 0.14), (0.74, 0.14)), _seg((0.26, 0.50), (0.66, 0.50)), _seg((0.26, 0.88), (0.76, 0.88))],
        ],
        "F": [
            [_seg((0.26, 0.14), (0.26, 0.88)), _seg((0.26, 0.14), (0.76, 0.14)), _seg((0.26, 0.50), (0.66, 0.50))],
        ],
        "G": [
            [_arc(0.52, 0.50, 0.30, 0.36, -35, -355) + _seg((0.82, 0.52), (0.54, 0.52))],
        ],
        "H": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _seg((0.76, 0.14), (0.76, 0.88)), _seg((0.24, 0.50), (0.76, 0.50))],
        ],
        "I": [
            [_seg((0.50, 0.14), (0.50, 0.88)), _seg((0.30, 0.14), (0.70, 0.14)), _seg((0.30, 0.88), (0.70, 0.88))],
        ],
        "J": [
            [_seg((0.64, 0.14), (0.64, 0.70)) + _arc(0.44, 0.68, 0.20, 0.20, 0, 170)],
        ],
        "K": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _seg((0.76, 0.14), (0.26, 0.52), (0.78, 0.88))],
        ],
        "L": [
            [_seg((0.26, 0.14), (0.26, 0.88), (0.76, 0.88))],
        ],
        "M": [
            [_seg((0.14, 0.88), (0.22, 0.14), (0.50, 0.60), (0.78, 0.14), (0.86, 0.88))],
        ],
        "N": [
            [_seg((0.22, 0.88), (0.22, 0.14), (0.78, 0.88), (0.78, 0.14))],
        ],
        "O": [
            [_arc(0.50, 0.50, 0.30, 0.36, -90, 270)],
        ],
        "P": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _arc(0.38, 0.33, 0.36, 0.19, -90, 90)],
        ],
        "Q": [
            [_arc(0.50, 0.50, 0.30, 0.34, -90, 270), _seg((0.58, 0.66), (0.82, 0.90))],
        ],
        "R": [
            [_seg((0.24, 0.14), (0.24, 0.88)), _arc(0.38, 0.33, 0.36, 0.19, -90, 90), _seg((0.46, 0.52), (0.78, 0.88))],
        ],
        "S": [
            [_arc(0.50, 0.32, 0.26, 0.18, -20, -255) + _arc(0.50, 0.69, 0.26, 0.19, -100, 155)],
        ],
        "T": [
            [_seg((0.50, 0.14), (0.50, 0.88)), _seg((0.18, 0.14), (0.82, 0.14))],
        ],
        "U": [
            [_seg((0.22, 0.14), (0.22, 0.64)) + _arc(0.50, 0.62, 0.28, 0.26, 180, 0) + _seg((0.78, 0.64), (0.78, 0.14))],
        ],
        "V": [
            [_seg((0.18, 0.14), (0.50, 0.88), (0.82, 0.14))],
        ],
        "W": [
            [_seg((0.12, 0.14), (0.30, 0.88), (0.50, 0.36), (0.70, 0.88), (0.88, 0.14))],
        ],
        "X": [
            [_seg((0.20, 0.14), (0.80, 0.88)), _seg((0.80, 0.14), (0.20, 0.88))],
        ],
        "Y": [
            [_seg((0.20, 0.14), (0.50, 0.52), (0.80, 0.14)), _seg((0.50, 0.52), (0.50, 0.88))],
        ],
        "Z": [
            [_seg((0.20, 0.14), (0.80, 0.14), (0.20, 0.88), (0.80, 0.88))],
        ],
        # Digits 0-9
        "0": [[_arc(0.50, 0.50, 0.26, 0.36, -90, 270)]],
        "1": [[_seg((0.36, 0.28), (0.52, 0.14), (0.52, 0.88)), _seg((0.34, 0.88), (0.70, 0.88))], [_seg((0.50, 0.14), (0.50, 0.88))]],
        "2": [[_arc(0.50, 0.32, 0.24, 0.18, 190, 10) + _seg((0.72, 0.38), (0.24, 0.88), (0.78, 0.88))]],
        "3": [[_arc(0.46, 0.32, 0.26, 0.18, 210, 450) + _arc(0.46, 0.69, 0.28, 0.19, -90, 150)]],
        "4": [[_seg((0.62, 0.88), (0.62, 0.14), (0.20, 0.62), (0.80, 0.62))], [_seg((0.26, 0.14), (0.26, 0.58), (0.74, 0.58)), _seg((0.70, 0.14), (0.70, 0.88))]],
        "5": [[_seg((0.74, 0.14), (0.28, 0.14), (0.26, 0.48)) + _arc(0.48, 0.66, 0.28, 0.22, -135, 140)]],
        "6": [[_arc(0.54, 0.36, 0.24, 0.24, -45, -210) + _arc(0.50, 0.66, 0.26, 0.22, 180, -180)]],
        "7": [[_seg((0.22, 0.14), (0.78, 0.14), (0.38, 0.88))]],
        "8": [[_arc(0.50, 0.33, 0.22, 0.18, -90, 270), _arc(0.50, 0.69, 0.26, 0.19, -90, 270)]],
        "9": [[_arc(0.48, 0.34, 0.24, 0.20, 0, 360), _seg((0.72, 0.34), (0.68, 0.88))]],
    }
    return specs


@dataclass
class _ProtoBank:
    labels: list[str]
    ink_mat: np.ndarray     # (N, 80)
    patch_mat: np.ndarray   # (N, 256)
    aspects: np.ndarray     # (N,)
    has_dot: np.ndarray     # (N,) bool
    is_lower: np.ndarray    # (N,) bool


def _compile_proto_bank() -> _ProtoBank:
    specs = _build_prototype_specs()
    labels: list[str] = []
    inks: list[np.ndarray] = []
    patches: list[np.ndarray] = []
    aspects: list[float] = []
    has_dots: list[bool] = []
    is_lowers: list[bool] = []
    for ch, variants in specs.items():
        for var_strokes in variants:
            arrs = [np.asarray(st, dtype=np.float64) * 100.0 for st in var_strokes if st]
            if not arrs:
                continue
            ivec = np.asarray(extract_ink_features([st.tolist() for st in arrs]), dtype=np.float64)
            if ivec.size != 80:
                continue
            pvec = _strokes_to_patch(arrs, size=PATCH_SIZE)
            pts = np.vstack(arrs)
            w = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
            h = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
            labels.append(ch)
            inks.append(ivec)
            patches.append(pvec)
            aspects.append(w / h)
            has_dots.append(ch in ("i", "j") or len(arrs) >= 2 and min(len(a) for a in arrs) <= 3)
            is_lowers.append(ch.islower())
    return _ProtoBank(
        labels=labels,
        ink_mat=np.vstack(inks),
        patch_mat=np.vstack(patches),
        aspects=np.asarray(aspects, dtype=np.float64),
        has_dot=np.asarray(has_dots, dtype=bool),
        is_lower=np.asarray(is_lowers, dtype=bool),
    )


_PROTO_BANK: _ProtoBank | None = None


def _get_proto_bank() -> _ProtoBank:
    global _PROTO_BANK
    if _PROTO_BANK is None:
        _PROTO_BANK = _compile_proto_bank()
    return _PROTO_BANK


def _cluster_strokes_into_glyphs(aligned: list[tuple[Mark, np.ndarray]]) -> list[list[tuple[Mark, np.ndarray]]]:
    """Group horizontally overlapping strokes, accents, and dots into character clusters."""
    if not aligned:
        return []

    def _xspan(pts: np.ndarray) -> tuple[float, float, float]:
        return float(pts[:, 0].min()), float(pts[:, 0].max()), float(np.ptp(pts[:, 1]))

    body = [(m, p) for m, p in aligned if not m.accent and not m.is_dot]
    accents = [(m, p) for m, p in aligned if m.accent or m.is_dot]
    if not body:
        body, accents = list(aligned), []

    body.sort(key=lambda item: float(item[1][:, 0].min()))
    median_h = max(12.0, float(np.median([max(8.0, float(np.ptp(p[:, 1]))) for _, p in body])))

    def _strokes_touch(cl: list[tuple[Mark, np.ndarray]], p: np.ndarray, c0: float, c1: float, x0: float, x1: float) -> bool:
        if max(c1, x1) - min(c0, x0) > 1.35 * median_h:
            return False
        cl_pts = np.vstack([pts for _, pts in cl])
        # Vectorized min Euclidean distance between stroke point sets (small polylines)
        a = cl_pts[:: max(1, len(cl_pts) // 24)]
        b = p[:: max(1, len(p) // 24)]
        diff = a[:, None, :] - b[None, :, :]
        min_d = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
        return min_d <= 0.16 * median_h

    clusters: list[list[tuple[Mark, np.ndarray]]] = []
    spans: list[list[float]] = []  # [min_x, max_x]
    for m, p in body:
        x0, x1, _ = _xspan(p)
        cx = 0.5 * (x0 + x1)
        w = max(4.0, x1 - x0)
        matched_idx = None
        for idx, (c0, c1) in enumerate(spans):
            cw = max(4.0, c1 - c0)
            overlap = min(c1, x1) - max(c0, x0)
            near_center = (c0 - 0.14 * median_h) <= cx <= (c1 + 0.14 * median_h)
            if overlap >= 0.22 * min(w, cw) or near_center or _strokes_touch(clusters[idx], p, c0, c1, x0, x1):
                matched_idx = idx
                break
        if matched_idx is None:
            clusters.append([(m, p)])
            spans.append([x0, x1])
        else:
            clusters[matched_idx].append((m, p))
            spans[matched_idx][0] = min(spans[matched_idx][0], x0)
            spans[matched_idx][1] = max(spans[matched_idx][1], x1)

    for m, p in accents:
        cx = float(np.mean(p[:, 0]))
        best_idx = 0
        best_dist = math.inf
        for idx, (c0, c1) in enumerate(spans):
            if c0 <= cx <= c1:
                dist = 0.0
            else:
                dist = min(abs(cx - c0), abs(cx - c1))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        clusters[best_idx].append((m, p))
        spans[best_idx][0] = min(spans[best_idx][0], float(p[:, 0].min()))
        spans[best_idx][1] = max(spans[best_idx][1], float(p[:, 0].max()))

    # Keep clusters ordered left-to-right
    order = sorted(range(len(clusters)), key=lambda i: spans[i][0])
    return [clusters[i] for i in order]


def _maybe_split_wide_cluster(
    cluster: list[tuple[Mark, np.ndarray]],
    word_x_height: float,
) -> list[list[np.ndarray]]:
    """Split an overly wide single continuous cluster via vertical projection valleys if needed."""
    arrs = [p for _, p in cluster]
    all_pts = np.vstack(arrs)
    min_x, max_x = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    min_y, max_y = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    w = max(1.0, max_x - min_x)
    h = max(word_x_height * 0.75, max_y - min_y, 8.0)
    if w / h <= 1.55 or len(arrs) > 1 or len(all_pts) < 16:
        return [arrs]

    # Sample horizontal ink density at column bins along points
    nbins = max(16, min(64, int(round(w / max(2.0, h * 0.08)))))
    edges = np.linspace(min_x, max_x, nbins + 1)
    counts, _ = np.histogram(all_pts[:, 0], bins=edges)
    # Candidate internal valleys away from outer 18% edges
    lo_b = max(2, int(round(0.18 * nbins)))
    hi_b = min(nbins - 2, int(round(0.82 * nbins)))
    if hi_b <= lo_b:
        return [arrs]
    cut_xs: list[float] = []
    min_gap_x = max(8.0, 0.52 * h)
    for b in range(lo_b, hi_b):
        if counts[b] <= counts[b - 1] and counts[b] <= counts[b + 1] and counts[b] <= max(1.0, 0.35 * counts.max()):
            cx = float(0.5 * (edges[b] + edges[b + 1]))
            if not cut_xs or (cx - cut_xs[-1]) >= min_gap_x:
                cut_xs.append(cx)
    if not cut_xs:
        return [arrs]

    # Partition stroke points into horizontal bands between cuts
    pts = arrs[0]
    bounds = [-math.inf, *cut_xs, math.inf]
    parts: list[list[np.ndarray]] = []
    for k in range(len(bounds) - 1):
        mask = (pts[:, 0] >= bounds[k]) & (pts[:, 0] < bounds[k + 1])
        sub = pts[mask]
        if len(sub) >= 3:
            parts.append([sub])
    return parts if len(parts) >= 2 else [arrs]


@dataclass
class PersonalHandwritingStore:
    """Persistent per-profile handwriting templates & confirmed vocabulary/bigrams."""

    path: Path | None = None
    word_templates: list[dict[str, Any]] = field(default_factory=list)
    char_templates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    word_freq: dict[str, int] = field(default_factory=dict)
    bigrams: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str | None) -> "PersonalHandwritingStore":
        p = Path(path) if path is not None else None
        if p is None or not p.is_file():
            return cls(path=p)
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls(path=p)
            return cls(
                path=p,
                word_templates=list(raw.get("word_templates") or [])[-MAX_WORD_TEMPLATES:],
                char_templates={
                    str(k): list(v)[-MAX_CHAR_VARIANTS:]
                    for k, v in (raw.get("char_templates") or {}).items()
                    if isinstance(v, list)
                },
                word_freq={str(k): int(v) for k, v in (raw.get("word_freq") or {}).items()},
                bigrams={str(k): int(v) for k, v in (raw.get("bigrams") or {}).items()},
            )
        except Exception:
            return cls(path=p)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "word_templates": self.word_templates[-MAX_WORD_TEMPLATES:],
            "char_templates": {
                k: v[-MAX_CHAR_VARIANTS:] for k, v in self.char_templates.items() if v
            },
            "word_freq": self.word_freq,
            "bigrams": self.bigrams,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def record_confirmation(
        self,
        text: str,
        word_geometry: WordGeometry | None,
        marks: list[Mark] | tuple[Mark, ...],
        *,
        timestamp: float | None = None,
    ) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        aligned = _align_word_marks(list(marks or []))
        if not aligned:
            return
        arrs = [p for _, p in aligned]
        ink_vec = extract_ink_features([p.tolist() for p in arrs])
        if len(ink_vec) != 80:
            return
        patch_vec = [round(float(v), 5) for v in _strokes_to_patch(arrs, size=PATCH_SIZE)]
        all_pts = np.vstack(arrs)
        aspect = round(
            float(max(1.0, all_pts[:, 0].max() - all_pts[:, 0].min()))
            / float(max(1.0, all_pts[:, 1].max() - all_pts[:, 1].min())),
            4,
        )
        now_ts = float(timestamp if timestamp is not None else time.time())

        # Merge closely matching personal word template or append new template
        merged = False
        q_ink = np.asarray(ink_vec, dtype=np.float64)
        q_patch = np.asarray(patch_vec, dtype=np.float64)
        for tmpl in self.word_templates:
            if tmpl.get("text") != clean:
                continue
            t_ink = np.asarray(tmpl.get("ink_vec", []), dtype=np.float64)
            t_patch = np.asarray(tmpl.get("patch_vec", []), dtype=np.float64)
            if t_ink.size == 80 and t_patch.size == PATCH_SIZE * PATCH_SIZE:
                sim = 0.58 * float(np.dot(t_ink, q_ink)) + 0.42 * float(np.dot(t_patch, q_patch))
                if sim >= 0.80:
                    c = int(tmpl.get("count", 1))
                    alpha = 1.0 / (c + 1)
                    blended_ink = (1.0 - alpha) * t_ink + alpha * q_ink
                    blended_patch = (1.0 - alpha) * t_patch + alpha * q_patch
                    inorm = float(np.linalg.norm(blended_ink))
                    pnorm = float(np.linalg.norm(blended_patch))
                    if inorm > 1e-8:
                        blended_ink /= inorm
                    if pnorm > 1e-8:
                        blended_patch /= pnorm
                    tmpl["ink_vec"] = [round(float(x), 5) for x in blended_ink]
                    tmpl["patch_vec"] = [round(float(x), 5) for x in blended_patch]
                    tmpl["count"] = c + 1
                    tmpl["updated_at"] = now_ts
                    merged = True
                    break
        if not merged:
            self.word_templates.append({
                "text": clean,
                "ink_vec": ink_vec,
                "patch_vec": patch_vec,
                "aspect": aspect,
                "stroke_count": len(arrs),
                "count": 1,
                "updated_at": now_ts,
            })
            if len(self.word_templates) > MAX_WORD_TEMPLATES:
                self.word_templates = self.word_templates[-MAX_WORD_TEMPLATES:]

        # If cluster count aligns 1:1 with non-space characters, learn individual glyph templates too
        chars = clean.replace(" ", "")
        clusters = _cluster_strokes_into_glyphs(aligned)
        if len(chars) >= 1 and len(clusters) == len(chars):
            for ch, cl in zip(chars, clusters):
                c_arrs = [p for _, p in cl]
                c_ink = extract_ink_features([p.tolist() for p in c_arrs])
                if len(c_ink) != 80:
                    continue
                c_patch = [round(float(v), 5) for v in _strokes_to_patch(c_arrs, size=PATCH_SIZE)]
                c_pts = np.vstack(c_arrs)
                c_aspect = round(
                    float(max(1.0, c_pts[:, 0].max() - c_pts[:, 0].min()))
                    / float(max(1.0, c_pts[:, 1].max() - c_pts[:, 1].min())),
                    4,
                )
                bucket = self.char_templates.setdefault(ch, [])
                bucket.append({
                    "ink_vec": c_ink,
                    "patch_vec": c_patch,
                    "aspect": c_aspect,
                    "count": 1,
                    "updated_at": now_ts,
                })
                if len(bucket) > MAX_CHAR_VARIANTS:
                    self.char_templates[ch] = bucket[-MAX_CHAR_VARIANTS:]

        self.word_freq[clean] = int(self.word_freq.get(clean, 0)) + 1
        low = clean.lower()
        for k in range(len(low) - 1):
            bg = low[k : k + 2]
            if bg.isalnum():
                self.bigrams[bg] = int(self.bigrams.get(bg, 0)) + 1
        self.save()

    def match_word_templates(
        self,
        ink_vec: np.ndarray,
        patch_vec: np.ndarray,
        aspect: float,
    ) -> list[tuple[str, float]]:
        if not self.word_templates or ink_vec.size != 80 or patch_vec.size != PATCH_SIZE * PATCH_SIZE:
            return []
        best_by_word: dict[str, float] = {}
        for tmpl in self.word_templates:
            text = str(tmpl.get("text") or "").strip()
            if not text:
                continue
            t_ink = np.asarray(tmpl.get("ink_vec", []), dtype=np.float64)
            t_patch = np.asarray(tmpl.get("patch_vec", []), dtype=np.float64)
            if t_ink.size != 80 or t_patch.size != PATCH_SIZE * PATCH_SIZE:
                continue
            sim = 0.58 * float(np.dot(t_ink, ink_vec)) + 0.42 * float(np.dot(t_patch, patch_vec))
            t_aspect = float(tmpl.get("aspect", aspect) or aspect)
            asp_pen = 0.10 * abs(math.log((aspect + 0.15) / (t_aspect + 0.15)))
            cnt_bonus = min(0.06, 0.015 * int(tmpl.get("count", 1)))
            score = max(0.0, min(0.99, sim - asp_pen + cnt_bonus))
            if score > best_by_word.get(text, 0.0):
                best_by_word[text] = score
        return sorted(best_by_word.items(), key=lambda kv: -kv[1])


class LocalOfflineRecognizer(RecognizerProvider):
    """Fast local CPU handwriting recognizer with Confirm & Learn personalization."""

    def __init__(self, personal_store: PersonalHandwritingStore | None = None):
        self.store = personal_store if personal_store is not None else PersonalHandwritingStore()
        self._bank = _get_proto_bank()

    @property
    def name(self) -> str:
        return "local_offline"

    def available(self) -> tuple[bool, str]:
        return True, "Local Offline"

    def set_store(self, store: PersonalHandwritingStore) -> None:
        self.store = store

    def _score_glyph(
        self,
        glyph_arrs: list[np.ndarray],
        *,
        word_x_height: float,
        has_dot_hint: bool = False,
        top_k: int = 4,
    ) -> list[tuple[str, float]]:
        ink_list = extract_ink_features([p.tolist() for p in glyph_arrs])
        if len(ink_list) != 80:
            return []
        q_ink = np.asarray(ink_list, dtype=np.float64)
        q_patch = _strokes_to_patch(glyph_arrs, size=PATCH_SIZE)
        pts = np.vstack(glyph_arrs)
        gw = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
        gh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
        g_aspect = gw / gh

        bank = self._bank
        ink_sims = bank.ink_mat @ q_ink
        patch_sims = bank.patch_mat @ q_patch
        asp_pen = 0.12 * np.abs(np.log((g_aspect + 0.15) / (bank.aspects + 0.15)))
        raw_scores = 0.58 * ink_sims + 0.42 * patch_sims - asp_pen

        # Gentle dot & x-height case hints
        if has_dot_hint:
            raw_scores += np.where(bank.has_dot, 0.05, -0.02)
        if word_x_height > 4.0:
            small_body = gh <= 1.28 * word_x_height
            if small_body:
                raw_scores += np.where(bank.is_lower, 0.035, 0.0)
            else:
                raw_scores += np.where(~bank.is_lower, 0.02, 0.0)

        best_per_char: dict[str, float] = {}
        for lbl, sc in zip(bank.labels, raw_scores):
            val = float(sc)
            if val > best_per_char.get(lbl, -math.inf):
                best_per_char[lbl] = val

        # Blend learned per-character user prototypes from Confirm & Learn
        for ch, tmpls in self.store.char_templates.items():
            for tmpl in tmpls:
                t_ink = np.asarray(tmpl.get("ink_vec", []), dtype=np.float64)
                t_patch = np.asarray(tmpl.get("patch_vec", []), dtype=np.float64)
                if t_ink.size != 80 or t_patch.size != PATCH_SIZE * PATCH_SIZE:
                    continue
                t_asp = float(tmpl.get("aspect", g_aspect) or g_aspect)
                sim = (
                    0.58 * float(np.dot(t_ink, q_ink))
                    + 0.42 * float(np.dot(t_patch, q_patch))
                    - 0.10 * abs(math.log((g_aspect + 0.15) / (t_asp + 0.15)))
                    + 0.06
                )
                if sim > best_per_char.get(ch, -math.inf):
                    best_per_char[ch] = sim

        ranked = sorted(best_per_char.items(), key=lambda kv: -kv[1])[:top_k]
        # Map raw cosine hybrid similarity into calibrated [0.05, 0.99] confidence
        calibrated = []
        for ch, sc in ranked:
            conf = max(0.05, min(0.99, (sc - 0.18) / 0.72))
            calibrated.append((ch, round(float(conf), 4)))
        return calibrated

    def _decode_segmentation(
        self,
        glyphs: list[list[np.ndarray]],
        *,
        word_x_height: float,
        has_dots: list[bool],
    ) -> list[tuple[str, float]]:
        per_glyph: list[list[tuple[str, float]]] = []
        for idx, arrs in enumerate(glyphs):
            opts = self._score_glyph(arrs, word_x_height=word_x_height, has_dot_hint=has_dots[idx], top_k=4)
            if not opts:
                return []
            per_glyph.append(opts)

        # Beam search over character sequences (width = 12)
        beam: list[tuple[str, float]] = [("", 0.0)]
        for pos, opts in enumerate(per_glyph):
            next_beam: dict[str, float] = {}
            for prefix, p_score in beam:
                for ch, c_score in opts:
                    # Keep case fluent after first char unless strongly uppercase
                    if pos > 0 and len(prefix) > 0 and prefix.islower() and ch.isupper():
                        c_adj = c_score - 0.04
                    else:
                        c_adj = c_score
                    bg = (prefix[-1].lower() + ch.lower()) if prefix else ""
                    bg_boost = 0.0
                    if bg:
                        if bg in _COMMON_BIGRAMS:
                            bg_boost += 0.03
                        user_bg = self.store.bigrams.get(bg, 0)
                        if user_bg > 0:
                            bg_boost += min(0.04, 0.015 * user_bg)
                    cand = prefix + ch
                    tot = p_score + c_adj + bg_boost
                    if tot > next_beam.get(cand, -math.inf):
                        next_beam[cand] = tot
            beam = sorted(next_beam.items(), key=lambda kv: -kv[1])[:12]

        n_chars = max(1, len(per_glyph))
        final_scores: dict[str, float] = {}
        for text, total in beam:
            avg = total / n_chars
            low = text.lower()
            if n_chars >= 2 and low in _COMMON_WORDS:
                avg += 0.06
            if text in self.store.word_freq:
                avg += min(0.10, 0.03 * self.store.word_freq[text])
            conf = max(0.05, min(0.99, avg))
            if conf > final_scores.get(text, 0.0):
                final_scores[text] = round(float(conf), 4)
        return sorted(final_scores.items(), key=lambda kv: -kv[1])[:6]

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: list[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        word_marks = [m for m in (strokes or []) if m.word_id == word_geometry.word_id] or list(strokes or [])
        aligned = _align_word_marks(word_marks)
        if not aligned:
            return RecognitionResult(
                status=RecognitionStatus.FAILED,
                provider=self.name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error_reason="No strokes in word",
            )

        arrs = [p for _, p in aligned]
        all_pts = np.vstack(arrs)
        aspect = float(max(1.0, all_pts[:, 0].max() - all_pts[:, 0].min())) / float(
            max(1.0, all_pts[:, 1].max() - all_pts[:, 1].min())
        )
        word_x_height = float(getattr(word_geometry, "x_height_px", 56.0) or 56.0)

        merged_scores: dict[str, float] = {}

        # 1) Whole-word Confirm & Learn template similarity match
        ink_list = extract_ink_features([p.tolist() for p in arrs])
        if len(ink_list) == 80:
            q_ink = np.asarray(ink_list, dtype=np.float64)
            q_patch = _strokes_to_patch(arrs, size=PATCH_SIZE)
            for text, sc in self.store.match_word_templates(q_ink, q_patch, aspect):
                if sc >= 0.58:
                    merged_scores[text] = max(merged_scores.get(text, 0.0), round(float(sc), 4))

        # 2) Segmented character clusters + optional valley split hypothesis
        clusters = _cluster_strokes_into_glyphs(aligned)
        unsplit_glyphs = [[p for _, p in cl] for cl in clusters]
        unsplit_dots = [any(m.is_dot or (len(p) <= 3 and float(np.ptp(p[:, 1])) < 0.25 * word_x_height) for m, p in cl) for cl in clusters]
        for text, sc in self._decode_segmentation(unsplit_glyphs, word_x_height=word_x_height, has_dots=unsplit_dots):
            merged_scores[text] = max(merged_scores.get(text, 0.0), sc)

        # Try splitting wide continuous cursive runs if present
        split_glyphs: list[list[np.ndarray]] = []
        split_dots: list[bool] = []
        did_split = False
        for idx, cl in enumerate(clusters):
            parts = _maybe_split_wide_cluster(cl, word_x_height)
            if len(parts) > 1:
                did_split = True
                for part in parts:
                    split_glyphs.append(part)
                    split_dots.append(False)
            else:
                split_glyphs.append(unsplit_glyphs[idx])
                split_dots.append(unsplit_dots[idx])
        if did_split:
            for text, sc in self._decode_segmentation(split_glyphs, word_x_height=word_x_height, has_dots=split_dots):
                adj = max(0.05, round(float(sc - 0.02), 4))
                merged_scores[text] = max(merged_scores.get(text, 0.0), adj)

        top3 = tuple(sorted(merged_scores.items(), key=lambda kv: -kv[1])[:3])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not top3:
            return RecognitionResult(
                status=RecognitionStatus.FAILED,
                provider=self.name,
                latency_ms=elapsed_ms,
                error_reason="Unable to decode word strokes",
            )
        status = RecognitionStatus.OK if top3[0][1] >= RECOGNITION_OK_THRESHOLD else RecognitionStatus.LOW_CONFIDENCE
        return RecognitionResult(
            status=status,
            candidates=top3,
            provider=self.name,
            latency_ms=elapsed_ms,
            error_reason=None,
        )


class TrOCRAdapter:
    """Optional Tier-2 local-cache TrOCR adapter (strictly offline: local_files_only=True)."""

    MODEL_ID = "microsoft/trocr-small-handwritten"

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self._checked = False
        self._avail = False
        self._reason = "TrOCR not downloaded"
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None

    def _has_local_model_cache(self) -> bool:
        import sys
        if "transformers" in sys.modules:
            return True
        repo_dir = "models--" + self.model_id.replace("/", "--")
        candidates = []
        for env_key in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
            val = os.environ.get(env_key)
            if val:
                candidates.append(Path(val))
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            candidates.append(Path(hf_home) / "hub")
        candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
        return any((root / repo_dir).is_dir() for root in candidates)

    def available(self) -> tuple[bool, str]:
        if self._checked:
            return self._avail, self._reason
        self._checked = True
        if not self._has_local_model_cache():
            self._avail = False
            self._reason = "TrOCR not downloaded"
            return False, self._reason
        try:
            import torch  # noqa: F401
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except Exception:
            self._avail = False
            self._reason = "TrOCR not downloaded"
            return False, self._reason
        try:
            proc = TrOCRProcessor.from_pretrained(self.model_id, local_files_only=True)
            model = VisionEncoderDecoderModel.from_pretrained(self.model_id, local_files_only=True)
            model.eval()
            self._torch = torch
            self._processor = proc
            self._model = model
            self._avail = True
            self._reason = f"TrOCR cached ({self.model_id})"
            return True, self._reason
        except Exception:
            self._avail = False
            self._reason = "TrOCR not downloaded"
            return False, self._reason

    def recognize_bitmap(self, bitmap_gray: np.ndarray) -> list[tuple[str, float]]:
        ok, _ = self.available()
        if not ok or self._processor is None or self._model is None or self._torch is None:
            return []
        try:
            from PIL import Image
            rgb = cv2.cvtColor(bitmap_gray, cv2.COLOR_GRAY2RGB)
            pil_img = Image.fromarray(rgb)
            inputs = self._processor(images=pil_img, return_tensors="pt").pixel_values
            with self._torch.no_grad():
                out = self._model.generate(
                    inputs,
                    num_beams=3,
                    num_return_sequences=3,
                    output_scores=True,
                    return_dict_in_generate=True,
                    max_new_tokens=24,
                )
            texts = self._processor.batch_decode(out.sequences, skip_special_tokens=True)
            seq_scores = getattr(out, "sequences_scores", None)
            results: list[tuple[str, float]] = []
            seen: set[str] = set()
            for idx, txt in enumerate(texts):
                clean = str(txt or "").strip()
                if not clean or clean in seen:
                    continue
                seen.add(clean)
                if seq_scores is not None and idx < len(seq_scores):
                    raw_logp = float(seq_scores[idx].item())
                    conf = max(0.15, min(0.99, math.exp(max(-4.0, min(0.0, raw_logp)))))
                else:
                    conf = max(0.45, 0.85 - 0.12 * idx)
                results.append((clean, round(conf, 4)))
            return results[:3]
        except Exception:
            return []


class HybridHandwritingRecognizer(RecognizerProvider):
    """Unified CPU-safe handwriting recognizer combining Confirm & Learn + Offline + optional TrOCR."""

    def __init__(
        self,
        personal_store_path: Path | str | None = None,
        *,
        trocr_adapter: TrOCRAdapter | None = None,
    ):
        self.store = PersonalHandwritingStore.load(personal_store_path)
        self.local = LocalOfflineRecognizer(self.store)
        self.trocr = trocr_adapter if trocr_adapter is not None else TrOCRAdapter()

    @property
    def name(self) -> str:
        ok_trocr, _ = self.trocr.available()
        return "hybrid_trocr" if ok_trocr else "local_offline"

    @property
    def status_reason(self) -> str:
        ok_trocr, reason = self.trocr.available()
        return "TrOCR + Local Offline" if ok_trocr else f"Local Offline ({reason})"

    def set_personal_store_path(self, path: Path | str | None) -> None:
        self.store = PersonalHandwritingStore.load(path)
        self.local.set_store(self.store)

    def confirm_and_learn(
        self,
        text: str,
        word_geometry: WordGeometry | None,
        marks: list[Mark] | tuple[Mark, ...],
    ) -> None:
        self.store.record_confirmation(text, word_geometry, marks)

    def available(self) -> tuple[bool, str]:
        return True, self.status_reason

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: list[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        local_res = self.local.recognize(word_geometry, strokes, language=language)
        if local_res.status == RecognitionStatus.FAILED:
            return local_res

        cand_scores: dict[str, float] = {t: float(c) for t, c in local_res.candidates}

        ok_trocr, _ = self.trocr.available()
        if ok_trocr:
            bitmap = render_word_bitmap(word_geometry, strokes)
            trocr_cands = self.trocr.recognize_bitmap(bitmap)
            for idx, (txt, sc) in enumerate(trocr_cands):
                # Boost TrOCR candidates slightly if also confirmed personally
                personal_bonus = min(0.08, 0.03 * self.store.word_freq.get(txt, 0))
                score = min(0.99, float(sc) + personal_bonus - 0.01 * idx)
                if txt in cand_scores:
                    cand_scores[txt] = max(cand_scores[txt], round(0.65 * score + 0.35 * cand_scores[txt], 4))
                else:
                    cand_scores[txt] = round(score, 4)

        top3 = tuple(sorted(cand_scores.items(), key=lambda kv: -kv[1])[:3])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = RecognitionStatus.OK if (top3 and top3[0][1] >= RECOGNITION_OK_THRESHOLD) else RecognitionStatus.LOW_CONFIDENCE
        return RecognitionResult(
            status=status,
            candidates=top3,
            provider=self.name,
            latency_ms=elapsed_ms,
            error_reason=None,
        )


class AdaptiveWebRecognizer(RecognizerProvider):
    """Combines optional OS Windows Ink with Local Offline + TrOCR + Confirm & Learn memory."""

    def __init__(self, primary: RecognizerProvider | None, local: HybridHandwritingRecognizer):
        self.primary = primary
        self.local = local

    @property
    def name(self) -> str:
        return self.primary.name if self.primary is not None else self.local.name

    def available(self) -> tuple[bool, str]:
        if self.primary is not None:
            ok_p, _ = self.primary.available()
            if ok_p:
                return True, f"Windows Ink + {self.local.status_reason}"
        return self.local.available()

    def set_personal_store_path(self, path: Path | str | None) -> None:
        self.local.set_personal_store_path(path)

    def confirm_and_learn(
        self,
        text: str,
        word_geometry: WordGeometry | None,
        marks: list[Mark] | tuple[Mark, ...],
    ) -> None:
        self.local.confirm_and_learn(text, word_geometry, marks)

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: list[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        local_res = self.local.recognize(word_geometry, strokes, language=language)
        if self.primary is None:
            return local_res

        cand_scores: dict[str, float] = {t: float(c) for t, c in local_res.candidates}
        # If personal word template matched strongly, keep it prominently boosted
        try:
            primary_res = self.primary.recognize(word_geometry, strokes, language=language)
        except Exception:
            primary_res = RecognitionResult(status=RecognitionStatus.FAILED, provider=self.primary.name)

        if primary_res.status == RecognitionStatus.OK and primary_res.candidates:
            for idx, (txt, sc) in enumerate(primary_res.candidates):
                clean = str(txt or "").strip()
                if not clean:
                    continue
                personal_bonus = min(0.08, 0.03 * self.local.store.word_freq.get(clean, 0))
                score = min(0.99, float(sc) + personal_bonus - 0.02 * idx)
                cand_scores[clean] = max(cand_scores.get(clean, 0.0), round(score, 4))

        top3 = tuple(sorted(cand_scores.items(), key=lambda kv: -kv[1])[:3])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not top3:
            return local_res
        status = RecognitionStatus.OK if top3[0][1] >= RECOGNITION_OK_THRESHOLD else RecognitionStatus.LOW_CONFIDENCE
        return RecognitionResult(
            status=status,
            candidates=top3,
            provider=self.name,
            latency_ms=elapsed_ms,
            error_reason=None,
        )


_NEXT_WORD_PAIRS: dict[str, tuple[str, ...]] = {
    "hello": ("world", "there", "friend"),
    "hi": ("there", "team", "all"),
    "good": ("morning", "work", "idea"),
    "air": ("write", "ink", "font"),
    "airwrite": ("studio", "canvas", "notes"),
    "the": ("quick", "next", "best"),
    "write": ("clear", "clean", "here"),
    "open": ("board", "file", "view"),
    "save": ("file", "notes", "work"),
    "test": ("line", "word", "run"),
    "clean": ("line", "text", "ink"),
    "font": ("view", "size", "style"),
    "hand": ("writing", "tracking", "mode"),
    "color": ("cap", "finger", "mode"),
    "i": ("am", "can", "like"),
    "you": ("can", "are", "see"),
    "this": ("is", "looks", "works"),
    "it": ("is", "works", "looks"),
    "to": ("write", "align", "save"),
    "my": ("handwriting", "notes", "model"),
    "new": ("word", "line", "note"),
}
_DEFAULT_STARTERS: tuple[str, ...] = ("hello", "airwrite", "world")


def suggest_next_words(
    prev_word: str | None,
    personal_store: PersonalHandwritingStore | None = None,
    *,
    limit: int = 3,
) -> list[str]:
    """Return up to 3 lightweight offline next-word suggestions without blocking."""
    suggestions: list[str] = []
    seen: set[str] = set()
    key = str(prev_word or "").strip().lower()

    def _add(word: str) -> None:
        w = str(word or "").strip()
        lw = w.lower()
        if not w or lw == key or lw in seen or len(suggestions) >= limit:
            return
        seen.add(lw)
        suggestions.append(w)

    if key and key in _NEXT_WORD_PAIRS:
        for cand in _NEXT_WORD_PAIRS[key]:
            _add(cand)

    if personal_store is not None and personal_store.word_freq:
        ranked_personal = sorted(personal_store.word_freq.items(), key=lambda kv: (-kv[1], kv[0]))
        for w, _cnt in ranked_personal:
            _add(w)

    if key:
        for w in ("word", "line", "now", "test", "clean", "notes"):
            _add(w)
    for w in _DEFAULT_STARTERS:
        _add(w)
    return suggestions[:limit]


def render_text_strokes(
    text: str,
    *,
    left_x: float = 48.0,
    baseline_y: float = 320.0,
    x_height_px: float = 56.0,
) -> list[tuple[list[tuple[float, float]], bool]]:
    """Synthesize clean aligned vector strokes for a suggested word (stroke_pts, is_dot)."""
    clean = str(text or "").strip()
    if not clean:
        return []
    specs = _build_prototype_specs()
    h_box = max(24.0, float(x_height_px) * 1.45)
    w_box = h_box * 0.72
    step_x = w_box * 0.78
    top_y = float(baseline_y) - h_box * 0.86
    cursor_x = float(left_x)
    out: list[tuple[list[tuple[float, float]], bool]] = []
    for ch in clean:
        if ch == " ":
            cursor_x += step_x * 0.6
            continue
        variants = specs.get(ch) or specs.get(ch.lower()) or specs.get(ch.upper())
        if not variants:
            # Fallback simple dash mark for punctuation without explicit vector spec
            out.append(([(cursor_x + 4.0, baseline_y - 6.0), (cursor_x + w_box * 0.5, baseline_y - 6.0)], False))
            cursor_x += step_x * 0.65
            continue
        glyph_strokes = variants[0]
        for st in glyph_strokes:
            pts = [(cursor_x + px * w_box, top_y + py * h_box) for px, py in st]
            is_dot = len(pts) <= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 6.0
            out.append((pts, is_dot))
        cursor_x += step_x
    return out
