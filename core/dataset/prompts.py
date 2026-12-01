"""Complete character and symbol dataset target catalogues & coverage helpers.

Covers all 26 lowercase letters (a-z), 26 uppercase letters (A-Z),
10 digits (0-9), and 14 common punctuation/symbol targets.
"""
from __future__ import annotations

from typing import Any

LOWERCASE_AZ: tuple[str, ...] = tuple(chr(c) for c in range(ord("a"), ord("z") + 1))
UPPERCASE_AZ: tuple[str, ...] = tuple(chr(c) for c in range(ord("A"), ord("Z") + 1))
DIGITS_09: tuple[str, ...] = tuple(str(d) for d in range(10))
SYMBOLS_COMMON: tuple[str, ...] = (".", ",", "?", "!", "-", "+", "=", "*", "/", "(", ")", "@", "#", "&")
WORDS_COMMON: tuple[str, ...] = (
    "the", "and", "air", "pen", "write", "hand", "line", "letter", "fast", "clean",
    "zoom", "quick", "brown", "fox", "jump", "lazy", "hello", "world", "focus", "clear",
)
TRANSIT_DRILLS_SET: tuple[str, ...] = ("t t", "i i", "ab", "cd", "oo", "ll")

TARGET_PRESET_CATALOGUES: dict[str, dict[str, Any]] = {
    "LOWERCASE_AZ": {
        "id": "LOWERCASE_AZ",
        "label": "Lowercase Letters (a–z)",
        "label_type": "LETTER",
        "targets": LOWERCASE_AZ,
    },
    "UPPERCASE_AZ": {
        "id": "UPPERCASE_AZ",
        "label": "Uppercase Letters (A–Z)",
        "label_type": "LETTER",
        "targets": UPPERCASE_AZ,
    },
    "DIGITS_09": {
        "id": "DIGITS_09",
        "label": "Digits (0–9)",
        "label_type": "DIGIT",
        "targets": DIGITS_09,
    },
    "SYMBOLS_COMMON": {
        "id": "SYMBOLS_COMMON",
        "label": "Common Symbols & Punctuation",
        "label_type": "PUNCT",
        "targets": SYMBOLS_COMMON,
    },
    "WORDS": {
        "id": "WORDS",
        "label": "Common Practice Words",
        "label_type": "WORD",
        "targets": WORDS_COMMON,
    },
    "TRANSIT_DRILLS": {
        "id": "TRANSIT_DRILLS",
        "label": "Pen-Lift & Transit Drills",
        "label_type": "TRANSIT",
        "targets": TRANSIT_DRILLS_SET,
    },
    "ALL_CHARS": {
        "id": "ALL_CHARS",
        "label": "All Characters (a–z, A–Z, 0–9, Symbols)",
        "label_type": "LETTER",
        "targets": LOWERCASE_AZ + UPPERCASE_AZ + DIGITS_09 + SYMBOLS_COMMON,
    },
}


def resolve_target_catalogue(preset_id: str) -> list[str]:
    """Return ordered character list for a named dataset catalogue preset."""
    key = str(preset_id or "").strip().upper()
    if key not in TARGET_PRESET_CATALOGUES:
        raise ValueError(
            f"Unknown dataset preset {preset_id!r}; available: {sorted(TARGET_PRESET_CATALOGUES)}"
        )
    return list(TARGET_PRESET_CATALOGUES[key]["targets"])


def list_target_presets() -> list[dict[str, Any]]:
    """Lightweight serializable list of dataset target presets."""
    return [
        {
            "id": entry["id"],
            "label": entry["label"],
            "label_type": entry["label_type"],
            "count": len(entry["targets"]),
        }
        for entry in TARGET_PRESET_CATALOGUES.values()
    ]


def build_character_coverage(counts_by_target: dict[str, int] | None = None) -> dict[str, Any]:
    """Build UI/API per-character database coverage summary across all categories."""
    counts = counts_by_target or {}

    def _rows(chars: tuple[str, ...]) -> list[dict[str, Any]]:
        return [{"target": ch, "count": int(counts.get(ch, 0))} for ch in chars]

    lc = _rows(LOWERCASE_AZ)
    uc = _rows(UPPERCASE_AZ)
    dg = _rows(DIGITS_09)
    sy = _rows(SYMBOLS_COMMON)
    return {
        "lowercase": lc,
        "uppercase": uc,
        "digits": dg,
        "symbols": sy,
        "lowercase_covered": sum(1 for r in lc if r["count"] > 0),
        "lowercase_total": len(LOWERCASE_AZ),
        "uppercase_covered": sum(1 for r in uc if r["count"] > 0),
        "uppercase_total": len(UPPERCASE_AZ),
        "digits_covered": sum(1 for r in dg if r["count"] > 0),
        "digits_total": len(DIGITS_09),
        "symbols_covered": sum(1 for r in sy if r["count"] > 0),
        "symbols_total": len(SYMBOLS_COMMON),
    }
