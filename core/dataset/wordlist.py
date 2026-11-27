"""Bundled and user-supplied word lists plus coverage analysis for dataset protocols."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import string
from typing import Any

DEFAULT_WORDLIST_PATH = Path(__file__).resolve().parent / "data" / "wordlist.json"
COMMON_ENGLISH_BIGRAMS: tuple[str, ...] = (
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "is", "it", "st", "to", "nt", "ng",
    "ha", "as", "ou", "le", "ve", "co", "me", "de", "hi", "ri",
)
DESCENDER_LETTERS: frozenset[str] = frozenset({"g", "j", "p", "q", "y"})
DELAYED_MARK_LETTERS: frozenset[str] = frozenset({"i", "j", "t"})


@dataclass(frozen=True)
class WordListBundle:
    words: tuple[str, ...]
    license: str
    source: str


def load_word_list(path: str | Path | None = None) -> WordListBundle:
    """Load bundled JSON word list or user-supplied JSON / plain-text word list.

    License is reported as 'not verified' unless explicitly verified metadata exists.
    """
    if path is None:
        target = DEFAULT_WORDLIST_PATH
    else:
        target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Word list file not found: {target}")

    if target.suffix.lower() == ".json":
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            raw_words = data.get("words", [])
            lic = str(data.get("license") or "not verified")
            src = str(data.get("source") or str(target))
        elif isinstance(data, list):
            raw_words = data
            lic = "not verified"
            src = str(target)
        else:
            raise ValueError("JSON word list must be a dict with 'words' or a list of words")
    else:
        raw_words = [
            tok.strip()
            for line in target.read_text(encoding="utf-8").splitlines()
            for tok in line.split()
            if tok.strip() and not tok.strip().startswith("#")
        ]
        lic = "not verified"
        src = str(target)

    deduped: list[str] = []
    seen: set[str] = set()
    for w in raw_words:
        clean = str(w).strip().lower()
        if clean and clean.isalpha() and clean not in seen:
            seen.add(clean)
            deduped.append(clean)
    if not deduped:
        raise ValueError(f"Word list contains zero valid alphabetic words: {target}")
    return WordListBundle(words=tuple(deduped), license=lic, source=src)


def compute_word_list_coverage(
    words: list[str] | tuple[str, ...],
    *,
    license_status: str = "not verified",
    common_bigrams: tuple[str, ...] = COMMON_ENGLISH_BIGRAMS,
) -> dict[str, Any]:
    """Compute exact coverage statistics for i/j/t words, double letters, descenders, bigrams."""
    cleaned = [str(w).strip().lower() for w in words if str(w).strip()]
    unique_words = list(dict.fromkeys(cleaned))

    letters_seen: set[str] = set()
    i_words: list[str] = []
    j_words: list[str] = []
    t_words: list[str] = []
    ijt_words: list[str] = []
    double_letter_words: list[str] = []
    double_pair_counts: Counter[str] = Counter()
    descender_words: list[str] = []
    descender_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()

    for w in unique_words:
        chars = set(w)
        letters_seen.update(c for c in chars if c in string.ascii_lowercase)
        has_i = "i" in chars
        has_j = "j" in chars
        has_t = "t" in chars
        if has_i:
            i_words.append(w)
        if has_j:
            j_words.append(w)
        if has_t:
            t_words.append(w)
        if has_i or has_j or has_t:
            ijt_words.append(w)

        has_double = False
        for a, b in zip(w, w[1:]):
            bg = a + b
            bigram_counts[bg] += 1
            if a == b and a.isalpha():
                has_double = True
                double_pair_counts[bg] += 1
        if has_double:
            double_letter_words.append(w)

        if chars & DESCENDER_LETTERS:
            descender_words.append(w)
            for ch in w:
                if ch in DESCENDER_LETTERS:
                    descender_counts[ch] += 1

    common_covered = [bg for bg in common_bigrams if bigram_counts.get(bg, 0) > 0]
    common_missing = [bg for bg in common_bigrams if bigram_counts.get(bg, 0) == 0]

    return {
        "license": license_status,
        "total_words": len(cleaned),
        "unique_words": len(unique_words),
        "letters_covered": sorted(letters_seen),
        "letters_covered_count": len(letters_seen),
        "i_words_count": len(i_words),
        "j_words_count": len(j_words),
        "t_words_count": len(t_words),
        "i_j_t_words_count": len(ijt_words),
        "double_letter_words_count": len(double_letter_words),
        "double_pair_counts": dict(sorted(double_pair_counts.items())),
        "descender_words_count": len(descender_words),
        "descender_letter_counts": dict(sorted(descender_counts.items())),
        "unique_bigrams_count": len(bigram_counts),
        "common_bigrams_total": len(common_bigrams),
        "common_bigrams_covered_count": len(common_covered),
        "common_bigrams_missing": common_missing,
        "bigram_counts": dict(sorted(bigram_counts.items())),
    }
