"""Dedicated alphanumeric disambiguator for handwriting OCR (0/O/o, 1/l/I, 5/S, 2/Z, 6/b, 9/g/q, 8/B).

Combines 4 explicit signals with zero external ML dependencies (< 0.2 ms CPU):
1. Recognition mode prior (AUTO | TEXT | NUMBERS)
2. Intra-token & neighbor context coherence (e.g., 'Room 1O4' -> 'Room 104', 'c0ld' -> 'cold', 'wr1te' -> 'write')
3. Baseline & cap-height geometry (cap-height oval -> '0'/'O' over 'o'; descender -> 'g'/'q' over '9')
4. Sharp-corner kinematics (>= 60 deg turns favor 'Z'/'2'/'5'/'7' over smooth 'S'/'6'/'b')
"""
from __future__ import annotations

import re
from typing import Any, Sequence


VALID_INPUT_MODES: tuple[str, ...] = ("AUTO", "TEXT", "NUMBERS")

TO_DIGIT_MAP: dict[str, str] = {
    "O": "0", "o": "0",
    "l": "1", "I": "1", "i": "1", "|": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "b": "6", "G": "6",
    "B": "8",
    "g": "9", "q": "9",
}

TO_ALPHA_LOWER_MAP: dict[str, str] = {
    "0": "o",
    "1": "l",
    "2": "z",
    "5": "s",
    "6": "b",
    "8": "b",
    "9": "g",
}

NUMERIC_ALLOWED_RE = re.compile(r"^[0-9.,+\-=/:%$]+$")
DIGIT_RE = re.compile(r"[0-9]")
ALPHA_RE = re.compile(r"[A-Za-z]")
ALPHA_WORD_RE = re.compile(r"^[A-Za-z]+$")
NUMERIC_CUE_PREV: frozenset[str] = frozenset({
    "room", "no", "no.", "num", "number", "apt", "suite", "floor", "unit", "pin", "code",
    "year", "page", "p.", "chapter", "ch", "fig", "id", "phone", "call", "at", "version", "v",
    "Rs", "rs", "inr", "usd", "total", "price", "cost", "qty", "count",
})

COMMON_ALPHA_WORDS: frozenset[str] = frozenset({
    "cold", "old", "bold", "gold", "hold", "told", "fold", "sold", "home", "some", "come",
    "write", "written", "writing", "list", "like", "line", "live", "life", "love", "long",
    "stop", "step", "start", "same", "send", "some", "good", "look", "book", "room", "name",
    "note", "tone", "one", "two", "six", "ten", "zero", "also", "into", "onto", "only",
    "will", "with", "this", "that", "time", "item", "file", "find", "fine", "from", "form",
    "info", "into", "open", "over", "move", "more", "most", "work", "word", "code", "mode",
    "test", "text", "best", "rest", "fast", "last", "past", "list", "sign", "high", "light",
    "right", "might", "night", "sight", "first", "still", "small", "smile", "hello", "world",
    "have", "can", "you", "your", "please", "thank", "thanks", "meeting", "today", "tomorrow",
    "tejas", "airwrite", "studio", "glass", "class", "pass", "miss", "less", "boss", "loss",
    "car", "cat", "dog", "bag", "big", "bad", "dad", "day", "had", "has", "his", "her",
    "get", "got", "go", "all", "add", "ran", "run", "man", "map", "bar", "far", "jar",
    "red", "bed", "let", "set", "net", "pet", "wet", "yet", "ten", "pen", "men", "leg",
    "egg", "dig", "fig", "pig", "top", "pop", "cup", "cut", "put", "but", "sun", "fun",
})


def normalize_input_mode(mode: str | None) -> str:
    m = str(mode or "AUTO").strip().upper()
    if m in VALID_INPUT_MODES:
        return m
    if m in ("ALPHA", "LETTERS", "WORDS"):
        return "TEXT"
    if m in ("NUM", "NUMERIC", "DIGITS", "NUMBER"):
        return "NUMBERS"
    return "AUTO"


def _is_mostly_numeric(token: str) -> bool:
    core = token.strip(".,+-=/:%$()[]")
    if not core:
        return False
    d_cnt = len(DIGIT_RE.findall(core))
    return d_cnt > 0 and d_cnt >= max(1, (len(core) + 1) // 2)


def _generate_numeric_variant(token: str) -> str:
    return "".join(TO_DIGIT_MAP.get(ch, ch) for ch in token)


def _generate_alpha_variants(token: str, lexicon: frozenset[str] | set[str]) -> list[str]:
    if not DIGIT_RE.search(token):
        return []
    # Build direct single-replacement and multi-replacement candidates (handling 1 -> i or l).
    all_upper = any(c.isalpha() for c in token) and all((not c.isalpha()) or c.isupper() for c in token)
    options: list[list[str]] = []
    for idx, ch in enumerate(token):
        if ch == "1":
            options.append(["I"] if all_upper else ["i", "l"])
        elif ch == "0":
            options.append(["O"] if all_upper else (["o", "O"] if idx == 0 else ["o"]))
        elif ch in TO_ALPHA_LOWER_MAP:
            rep = TO_ALPHA_LOWER_MAP[ch]
            options.append([rep.upper() if all_upper else rep])
        else:
            options.append([ch])
    cands: list[str] = [""]
    for opts in options:
        nxt: list[str] = []
        for pref in cands[:12]:
            for o in opts:
                nxt.append(pref + o)
        cands = nxt
    seen: list[str] = []
    for c in cands:
        if c != token and c not in seen:
            seen.append(c)
    # Prioritize dictionary hits first.
    seen.sort(key=lambda w: (0 if w.lower() in lexicon else 1, w))
    return seen[:4]


class AlphanumDisambiguator:
    """Scores confusable alphanumeric candidates with mode, context, geometry, and corner signals."""

    def __init__(self, lexicon: Sequence[str] | None = None) -> None:
        self.lexicon: set[str] = set(COMMON_ALPHA_WORDS)
        if lexicon:
            self.lexicon.update(w.strip().lower() for w in lexicon if w and w.strip())

    def resolve_twin_lattice(
        self,
        lattice: Sequence[Sequence[dict[str, Any] | str]],
        *,
        input_mode: str = "AUTO",
        prev_token: str = "",
        max_beam: int = 24,
    ) -> dict[str, Any]:
        """Resolve a soft per-character twin lattice (e.g. c [a|o|d] r -> 'car') via lexicon & mode."""
        mode = normalize_input_mode(input_mode)
        if not lattice:
            return {"best_text": "", "confidence": 0.0, "ranked_candidates": []}
        beams: list[tuple[str, float]] = [("", 1.0)]
        for pos in lattice:
            opts: list[tuple[str, float]] = []
            for item in (pos or []):
                if isinstance(item, dict):
                    ch = str(item.get("text") or item.get("label") or "")
                    c = max(0.05, min(1.0, float(item.get("confidence", item.get("prob", 0.5)))))
                else:
                    ch = str(item or "")
                    c = 0.5
                if ch:
                    opts.append((ch, c))
            if not opts:
                continue
            nxt: list[tuple[str, float]] = []
            for pref, psc in beams:
                for ch, cc in opts[:5]:
                    nxt.append((pref + ch, psc * cc))
            nxt.sort(key=lambda x: -x[1])
            beams = nxt[:max_beam]
        cands = [{"text": txt, "confidence": round(min(0.99, sc), 4)} for txt, sc in beams if txt]
        return self.disambiguate(cands, prev_token=prev_token, input_mode=mode)

    def disambiguate(
        self,
        candidates: Sequence[dict[str, Any]],
        *,
        geom_meta: dict[str, Any] | None = None,
        prev_token: str = "",
        input_mode: str = "AUTO",
        lattice: Sequence[Sequence[dict[str, Any] | str]] | None = None,
    ) -> dict[str, Any]:
        if lattice and not candidates:
            return self.resolve_twin_lattice(lattice, input_mode=input_mode, prev_token=prev_token)
        mode = normalize_input_mode(input_mode)
        geom = geom_meta or {}
        cap_ratio = float(geom.get("cap_height_ratio", 1.0))
        has_descender = bool(geom.get("has_descender", False))
        sharp_corners = int(geom.get("sharp_corner_count", 0))
        prev_clean = str(prev_token or "").strip().lower()
        prev_cues_num = prev_clean in NUMERIC_CUE_PREV or bool(DIGIT_RE.fullmatch(prev_clean))

        # Expand pool with numeric and alpha coherence repairs.
        pool: dict[str, dict[str, Any]] = {}
        for item in candidates or []:
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
            prev = pool.get(txt)
            if prev is None or conf > prev["base_conf"]:
                pool[txt] = {"text": txt, "base_conf": conf, "reasons": []}

        # Inject context-coherence repairs for mixed alphanumeric tokens.
        for txt, info in list(pool.items()):
            base_c = info["base_conf"]
            if mode == "NUMBERS" or prev_cues_num or _is_mostly_numeric(txt):
                nv = _generate_numeric_variant(txt)
                if nv != txt and nv not in pool and NUMERIC_ALLOWED_RE.match(nv):
                    pool[nv] = {"text": nv, "base_conf": base_c * 0.94, "reasons": ["numeric_coherence_repair"]}
            # Alpha repair for tokens with letters mixed with digits (e.g. 'c0ld', 'wr1te', '5top').
            has_alpha = bool(ALPHA_RE.search(txt))
            if mode != "NUMBERS" and has_alpha and DIGIT_RE.search(txt):
                for av in _generate_alpha_variants(txt, self.lexicon):
                    if av not in pool:
                        pool[av] = {"text": av, "base_conf": base_c * 0.95, "reasons": ["alpha_coherence_repair"]}

            # Geometry-driven single-character candidate injection.
            if len(txt) == 1:
                if txt in ("o", "O", "0"):
                    for alt in ("0", "O", "o"):
                        if alt not in pool:
                            pool[alt] = {"text": alt, "base_conf": base_c * 0.90, "reasons": []}
                if txt in ("g", "q", "9"):
                    for alt in ("g", "q", "9"):
                        if alt not in pool:
                            pool[alt] = {"text": alt, "base_conf": base_c * 0.88, "reasons": []}
                if txt in ("2", "Z", "z", "5", "S", "s"):
                    for alt in ("2", "Z", "5", "S"):
                        if alt not in pool:
                            pool[alt] = {"text": alt, "base_conf": base_c * 0.86, "reasons": []}

        if not pool:
            return {
                "best_text": "",
                "confidence": 0.0,
                "is_numeric_token": False,
                "disambiguation_reasons": [],
                "ranked_candidates": [],
            }

        ranked: list[dict[str, Any]] = []
        for txt, info in pool.items():
            score = float(info["base_conf"])
            reasons = list(info["reasons"])
            is_num = bool(NUMERIC_ALLOWED_RE.match(txt) and DIGIT_RE.search(txt))
            is_alpha = bool(ALPHA_WORD_RE.fullmatch(txt))
            is_mixed = bool(ALPHA_RE.search(txt) and DIGIT_RE.search(txt))

            # Signal 1: Mode Prior
            if mode == "NUMBERS":
                if is_num:
                    score += 0.42
                    reasons.append("mode_numbers_boost")
                elif is_alpha or is_mixed:
                    score -= 0.35
            elif mode == "TEXT":
                if is_alpha:
                    score += 0.35
                    reasons.append("mode_text_boost")
                elif is_num:
                    score -= 0.30
            else:
                # AUTO balances both, favoring clean pure words or pure numbers over mixed OCR errors.
                if is_mixed:
                    score -= 0.16
                elif is_alpha and txt.lower() in self.lexicon:
                    score += 0.18
                    reasons.append("lexicon_match")

            # Signal 2: Neighbor & Intra-Token Coherence
            if prev_cues_num and is_num:
                score += 0.24
                reasons.append(f"prev_numeric_cue:{prev_clean}")
            if is_num and len(txt) >= 2 and all(ch in "0123456789.,+-=/:%$" for ch in txt):
                score += 0.12
                reasons.append("pure_numeric_coherence")
            if is_alpha and txt.lower() in self.lexicon and mode != "NUMBERS":
                score += 0.15
                if "lexicon_match" not in reasons:
                    reasons.append("lexicon_match")

            # Signal 3: Baseline & Cap-Height Geometry
            if len(txt) == 1:
                if txt in ("0", "O"):
                    if cap_ratio >= 1.28 and not has_descender:
                        score += 0.24 if (txt == "0" and (mode == "NUMBERS" or prev_cues_num)) else 0.18
                        reasons.append("cap_height_oval")
                    elif cap_ratio <= 1.08:
                        score -= 0.14
                elif txt == "o":
                    if cap_ratio >= 1.28 and not has_descender:
                        score -= 0.16
                    elif cap_ratio <= 1.12:
                        score += 0.14
                        reasons.append("x_height_oval")

                if txt in ("g", "q") and has_descender:
                    score += 0.24
                    reasons.append("descender_below_baseline")
                elif txt == "9" and has_descender:
                    score -= 0.18

                # Signal 4: Sharp-Corner Kinematics
                if sharp_corners >= 1:
                    if txt in ("Z", "z", "2", "5", "7"):
                        score += min(0.28, 0.16 + 0.05 * sharp_corners)
                        reasons.append(f"sharp_corners:{sharp_corners}")
                    elif txt in ("S", "s", "6", "b", "o", "O"):
                        score -= 0.12
                else:
                    if txt in ("S", "s", "6", "b", "o", "O"):
                        score += 0.06

            ranked.append({
                "text": txt,
                "score": round(score, 4),
                "base_confidence": round(info["base_conf"], 4),
                "is_numeric": is_num,
                "reasons": reasons,
            })

        ranked.sort(
            key=lambda r: (
                -r["score"],
                -r["base_confidence"],
                0 if (r["text"].islower() or r["text"].istitle() or r["text"].isupper() or not ALPHA_RE.search(r["text"])) else 1,
                r["text"],
            )
        )
        best = ranked[0]
        # Calibrate final confidence cleanly into [0, 1].
        if len(ranked) == 1:
            cal_conf = max(0.0, min(1.0, best["base_confidence"]))
        else:
            gap = max(0.0, best["score"] - ranked[1]["score"])
            cal_conf = max(0.0, min(0.99, best["base_confidence"] * 0.65 + min(0.34, 0.18 + gap * 0.7)))

        return {
            "best_text": best["text"],
            "confidence": round(float(cal_conf), 4),
            "is_numeric_token": bool(best["is_numeric"]),
            "disambiguation_reasons": list(best["reasons"]),
            "ranked_candidates": ranked,
        }
