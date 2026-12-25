"""Live 3-word next-word predictor, confusion-weighted lexicon repair & confirm-to-learn store.

Runs in < 2 ms on CPU with zero external ML deps. Personal stores persist strictly
under the active profile path (never modifying protected ``data/dataset/*``).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence


# Handwriting & OCR confusion pairs weighted cheaper than unrelated character substitutions.
CONFUSION_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"h", "n"}),
    frozenset({"c", "e"}),
    frozenset({"r", "v"}),
    frozenset({"u", "v"}),
    frozenset({"l", "i"}),
    frozenset({"l", "1"}),
    frozenset({"i", "1"}),
    frozenset({"a", "o"}),
    frozenset({"0", "o"}),
    frozenset({"5", "s"}),
    frozenset({"2", "z"}),
    frozenset({"6", "b"}),
    frozenset({"8", "b"}),
    frozenset({"9", "g"}),
    frozenset({"9", "q"}),
    frozenset({"g", "q"}),
})

DEFAULT_TRIGRAMS: dict[tuple[str, str], list[str]] = {
    ("we", "have"): ["a", "to", "the"],
    ("have", "a"): ["meeting", "great", "good"],
    ("a", "meeting"): ["today", "tomorrow", "at"],
    ("meeting", "at"): ["room", "10", "3"],
    ("i", "can"): ["write", "help", "do"],
    ("i", "am"): ["writing", "going", "ready"],
    ("my", "name"): ["is", "was", "starts"],
    ("thank", "you"): ["for", "very", "so"],
    ("see", "you"): ["tomorrow", "soon", "today"],
    ("please", "send"): ["the", "me", "your"],
    ("going", "to"): ["be", "the", "write"],
}

DEFAULT_BIGRAMS: dict[str, list[str]] = {
    "we": ["have", "can", "will", "are"],
    "have": ["a", "to", "the", "been"],
    "a": ["meeting", "good", "quick", "new"],
    "meeting": ["today", "tomorrow", "at", "with", "now"],
    "i": ["can", "am", "will", "have", "want"],
    "can": ["write", "help", "see", "send", "do"],
    "my": ["name", "work", "notes", "team", "home"],
    "name": ["is", "was"],
    "is": ["a", "the", "ready", "good", "tejas"],
    "the": ["meeting", "notes", "next", "first", "room"],
    "room": ["104", "101", "202", "number"],
    "thank": ["you"],
    "you": ["can", "are", "for", "tomorrow"],
    "please": ["send", "check", "review", "confirm"],
    "write": ["a", "the", "your", "this", "more"],
    "good": ["morning", "job", "idea", "day"],
    "to": ["write", "meet", "send", "do", "the"],
    "at": ["room", "home", "work", "3"],
    "today": ["and", "at", "is"],
    "tomorrow": ["morning", "at", "is"],
}

DEFAULT_LEXICON: tuple[str, ...] = (
    "a", "about", "after", "all", "also", "am", "an", "and", "are", "as", "at", "be", "been",
    "best", "book", "but", "by", "call", "can", "check", "class", "code", "cold", "come",
    "confirm", "day", "do", "done", "fast", "file", "find", "fine", "first", "for", "form",
    "from", "get", "go", "going", "good", "great", "have", "hello", "help", "here", "high",
    "hold", "home", "how", "i", "idea", "in", "info", "into", "is", "it", "item", "job",
    "just", "know", "last", "let", "life", "light", "like", "line", "list", "live", "long",
    "look", "love", "make", "may", "me", "meet", "meeting", "mode", "more", "morning", "most",
    "move", "my", "name", "need", "new", "next", "nice", "night", "no", "not", "note", "notes",
    "now", "number", "of", "ok", "on", "one", "only", "open", "or", "our", "out", "over",
    "page", "part", "pass", "please", "project", "quick", "read", "ready", "rest", "review",
    "right", "room", "same", "save", "see", "send", "sent", "sign", "six", "small", "so",
    "some", "soon", "start", "step", "still", "stop", "studio", "sure", "team", "tejas", "ten",
    "test", "text", "thank", "thanks", "that", "the", "this", "time", "to", "today", "tomorrow",
    "too", "two", "up", "us", "use", "very", "want", "was", "we", "well", "what", "when",
    "will", "with", "word", "work", "world", "write", "writing", "written", "yes", "you", "your",
    "zero", "airwrite",
)

DEFAULT_FALLBACK: tuple[str, ...] = ("the", "to", "a")


def confusion_weighted_edit_distance(a: str, b: str) -> float:
    """Weighted Levenshtein distance giving handwriting/OCR confusion pairs low cost (0.25)."""
    sa = a.lower()
    sb = b.lower()
    la, lb = len(sa), len(sb)
    if sa == sb:
        return 0.0
    prev = [float(j) for j in range(lb + 1)]
    for i in range(1, la + 1):
        curr = [float(i)] + [0.0] * lb
        ca = sa[i - 1]
        for j in range(1, lb + 1):
            cb = sb[j - 1]
            if ca == cb:
                sub = 0.0
            elif frozenset({ca, cb}) in CONFUSION_PAIRS:
                sub = 0.25
            else:
                sub = 1.0
            curr[j] = min(prev[j] + 1.0, curr[j - 1] + 1.0, prev[j - 1] + sub)
        prev = curr
    return prev[lb]


class WordPredictor:
    """Fast CPU trigram/bigram/personal next-word predictor + confirm-to-learn store."""

    def __init__(
        self,
        store_path: str | Path | None = None,
        *,
        on_validate_prototypes: Callable[[list[dict[str, Any]], list[dict[str, Any]]], float] | None = None,
    ) -> None:
        self.store_path = Path(store_path) if store_path else None
        self._lock = threading.RLock()
        self._personal_unigrams: Counter[str] = Counter()
        self._personal_bigrams: dict[str, Counter[str]] = {}
        self._personal_trigrams: dict[tuple[str, str], Counter[str]] = {}
        self._confirmed_samples: list[dict[str, Any]] = []
        self._active_prototypes: list[dict[str, Any]] = []
        self._prototype_history: list[list[dict[str, Any]]] = []
        self._active_val_acc: float | None = None
        self._lexicon: set[str] = set(DEFAULT_LEXICON)
        self._on_validate = on_validate_prototypes
        if self.store_path is not None and self.store_path.is_file():
            self.load(self.store_path)

    @property
    def lexicon(self) -> set[str]:
        with self._lock:
            return set(self._lexicon)

    @property
    def active_prototypes(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._active_prototypes)

    @property
    def active_val_acc(self) -> float | None:
        with self._lock:
            return self._active_val_acc

    def bigram_score(self, prev_word: str, candidate: str) -> float:
        """Return normalized [0..1] transition probability estimate P(candidate | prev_word)."""
        pw = str(prev_word or "").strip().lower()
        cw = str(candidate or "").strip().lower()
        if not cw:
            return 0.0
        with self._lock:
            p_cnt = self._personal_bigrams.get(pw, Counter())
            if cw in p_cnt:
                return min(1.0, 0.55 + 0.15 * p_cnt[cw])
        if pw in DEFAULT_BIGRAMS and cw in DEFAULT_BIGRAMS[pw]:
            idx = DEFAULT_BIGRAMS[pw].index(cw)
            return max(0.25, 0.65 - 0.10 * idx)
        if cw in self._lexicon:
            return 0.15
        return 0.0

    def lexicon_repair(self, token: str, prev_word: str = "", *, max_dist: float = 1.05) -> tuple[str, float]:
        """Find best confusion-weighted dictionary correction for a misrecognized token."""
        raw = str(token or "").strip()
        if not raw or len(raw) <= 1 or raw.isdigit():
            return raw, 0.0
        low = raw.lower()
        with self._lock:
            lex = list(self._lexicon)
        if low in self._lexicon:
            return raw, 0.0

        best_word = raw
        best_score = 1e9
        best_dist = 1e9
        for w in lex:
            if abs(len(w) - len(low)) > 1:
                continue
            d = confusion_weighted_edit_distance(low, w)
            if d > max_dist:
                continue
            bg = self.bigram_score(prev_word, w) if prev_word else 0.0
            rank_score = d - 0.45 * bg
            if rank_score < best_score:
                best_score = rank_score
                best_dist = d
                best_word = w

        if best_word == raw:
            return raw, 0.0
        if raw[0].isupper():
            best_word = best_word[0].upper() + best_word[1:]
        return best_word, round(float(best_dist), 4)

    def predict_next_words(
        self,
        sentence_tokens: Sequence[str],
        partial_prefix: str = "",
        *,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` clickable next-word chips with source tags (< 2 ms CPU)."""
        toks = [str(t).strip().lower() for t in (sentence_tokens or []) if str(t).strip()]
        pref = str(partial_prefix or "").strip().lower()
        results: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _add(word: str, source: str) -> None:
            wl = word.strip().lower()
            if not wl or wl in seen:
                return
            if pref and not wl.startswith(pref):
                return
            seen.add(wl)
            results.append({"word": word.strip(), "source": source})

        with self._lock:
            # 1. Personal trigram & bigram
            if len(toks) >= 2:
                key2 = (toks[-2], toks[-1])
                if key2 in self._personal_trigrams:
                    for w, _ in self._personal_trigrams[key2].most_common(limit * 2):
                        _add(w, "personal")
                if key2 in DEFAULT_TRIGRAMS:
                    for w in DEFAULT_TRIGRAMS[key2]:
                        _add(w, "trigram")
            if toks:
                last = toks[-1]
                if last in self._personal_bigrams:
                    for w, _ in self._personal_bigrams[last].most_common(limit * 2):
                        _add(w, "personal")
                if last in DEFAULT_BIGRAMS:
                    for w in DEFAULT_BIGRAMS[last]:
                        _add(w, "bigram")
            # 2. Prefix completion from personal + built-in lexicon
            if pref:
                for w, _ in self._personal_unigrams.most_common(20):
                    if len(results) >= limit:
                        break
                    _add(w, "prefix")
                for w in sorted(self._lexicon):
                    if len(results) >= limit:
                        break
                    _add(w, "prefix")
            # 3. Defaults
            for w in DEFAULT_FALLBACK:
                if len(results) >= limit:
                    break
                _add(w, "default")

        return results[:limit]

    def _default_validator(
        self,
        candidate_protos: list[dict[str, Any]],
        val_samples: list[dict[str, Any]],
    ) -> float:
        """Pure-Python centroid-match 80/20 sanity validator on stored kinematic traces."""
        if not val_samples or not candidate_protos:
            return 0.0
        # Compare normalized trace endpoints/centroids grouped by label.
        by_lbl: dict[str, list[list[float]]] = {}
        for p in candidate_protos:
            vec = p.get("sig")
            if vec:
                by_lbl.setdefault(str(p["label"]), []).append(vec)
        if not by_lbl:
            return 1.0
        correct = 0
        for s in val_samples:
            vec = s.get("sig")
            if not vec:
                continue
            best_lbl = None
            best_d = 1e9
            for lbl, vecs in by_lbl.items():
                for pv in vecs:
                    d = sum((a - b) ** 2 for a, b in zip(vec, pv))
                    if d < best_d:
                        best_d = d
                        best_lbl = lbl
            if best_lbl == str(s["label"]):
                correct += 1
        return correct / max(1, len(val_samples))

    @staticmethod
    def _trace_signature(strokes: Sequence[Any]) -> list[float]:
        """Compact 8D aspect-preserving signature for fast 80/20 prototype validation."""
        pts: list[tuple[float, float]] = []
        for st in strokes or []:
            if isinstance(st, (list, tuple)) and st and isinstance(st[0], (int, float)):
                pts.append((float(st[0]), float(st[1])))
            else:
                for p in st or []:
                    if len(p) >= 2:
                        pts.append((float(p[0]), float(p[1])))
        if not pts:
            return [0.0] * 8
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lo_x, hi_x = min(xs), max(xs)
        lo_y, hi_y = min(ys), max(ys)
        span = max(hi_x - lo_x, hi_y - lo_y, 1e-6)
        cx, cy = (lo_x + hi_x) * 0.5, (lo_y + hi_y) * 0.5
        n = len(pts)
        q1 = pts[n // 4]
        q2 = pts[n // 2]
        q3 = pts[(3 * n) // 4]
        return [
            round((pts[0][0] - cx) / span, 4),
            round((pts[0][1] - cy) / span, 4),
            round((q1[0] - cx) / span, 4),
            round((q1[1] - cy) / span, 4),
            round((q2[0] - cx) / span, 4),
            round((q2[1] - cy) / span, 4),
            round((pts[-1][0] - cx) / span, 4),
            round((pts[-1][1] - cy) / span, 4),
        ]

    def _run_validation_gate(
        self,
        candidate_entry: dict[str, Any],
        *,
        force_val_set: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            all_samples = list(self._confirmed_samples) + [candidate_entry]
            validator = self._on_validate or self._default_validator
            if force_val_set is not None:
                val = list(force_val_set)
                train_cand = list(self._active_prototypes) + [candidate_entry]
                before_acc = validator(list(self._active_prototypes), val) if self._active_prototypes else 0.0
                after_acc = validator(train_cand, val)
            elif len(all_samples) >= 5:
                split = max(1, int(round(len(all_samples) * 0.8)))
                train_cand = all_samples[:split]
                val = all_samples[split:]
                before_acc = validator(list(self._active_prototypes), val) if self._active_prototypes else 0.0
                after_acc = validator(train_cand, val)
            else:
                # Bootstrap (<5 total confirmed samples) accepts immediately to learn personal style.
                self._prototype_history.append(list(self._active_prototypes))
                self._confirmed_samples.append(candidate_entry)
                self._active_prototypes.append(candidate_entry)
                self._save_locked()
                return {
                    "promoted": True,
                    "gate_status": "BOOTSTRAP_ACCEPTED",
                    "before_acc": None,
                    "after_acc": None,
                }

            if after_acc + 1e-9 < before_acc:
                return {
                    "promoted": False,
                    "gate_status": "REJECTED_REGRESSION",
                    "before_acc": round(before_acc, 4),
                    "after_acc": round(after_acc, 4),
                }

            self._prototype_history.append(list(self._active_prototypes))
            self._confirmed_samples.append(candidate_entry)
            self._active_prototypes.append(candidate_entry)
            self._active_val_acc = after_acc
            self._save_locked()
            return {
                "promoted": True,
                "gate_status": "PROMOTED_VALIDATED",
                "before_acc": round(before_acc, 4),
                "after_acc": round(after_acc, 4),
            }

    def confirm_and_learn(
        self,
        stroke_points: Sequence[Any],
        aligned_strokes: Sequence[Any],
        raw_guess: str,
        confirmed_text: str,
        *,
        prev_token: str = "",
        prev_prev_token: str = "",
        run_async: bool = False,
        force_val_set: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Persist confirmed word/glyph, update personal LM, and gate prototype promotion."""
        word = str(confirmed_text or "").strip()
        if not word:
            return {"ok": False, "promoted": False, "gate_status": "EMPTY_LABEL"}
        low = word.lower()
        pw = str(prev_token or "").strip().lower()
        ppw = str(prev_prev_token or "").strip().lower()
        with self._lock:
            self._personal_unigrams[low] += 1
            self._lexicon.add(low)
            if pw:
                self._personal_bigrams.setdefault(pw, Counter())[low] += 1
            if ppw and pw:
                self._personal_trigrams.setdefault((ppw, pw), Counter())[low] += 1

        entry = {
            "label": word,
            "raw_guess": str(raw_guess or ""),
            "strokes": aligned_strokes or stroke_points,
            "sig": self._trace_signature(aligned_strokes or stroke_points),
            "ts": round(time.time(), 3),
        }

        if run_async:
            t = threading.Thread(
                target=self._run_validation_gate,
                args=(entry,),
                kwargs={"force_val_set": force_val_set},
                daemon=True,
                name="airwrite-proto-val",
            )
            t.start()
            return {"ok": True, "promoted": None, "gate_status": "VALIDATION_SCHEDULED"}

        res = self._run_validation_gate(entry, force_val_set=force_val_set)
        return {"ok": True, **res}

    def rollback_prototypes(self) -> bool:
        with self._lock:
            if not self._prototype_history:
                return False
            self._active_prototypes = self._prototype_history.pop()
            self._save_locked()
            return True

    def _save_locked(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "kind": "personal_word_lm_and_prototypes_no_video",
            "unigrams": dict(self._personal_unigrams),
            "bigrams": {k: dict(v) for k, v in self._personal_bigrams.items()},
            "trigrams": {f"{k[0]}\t{k[1]}": dict(v) for k, v in self._personal_trigrams.items()},
            "active_val_acc": self._active_val_acc,
            "prototypes": [
                {"label": p["label"], "raw_guess": p.get("raw_guess", ""), "sig": p.get("sig", []), "strokes": p.get("strokes", []), "ts": p.get("ts", 0)}
                for p in self._active_prototypes
            ],
        }
        tmp = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.store_path)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        with self._lock:
            self._personal_unigrams = Counter(raw.get("unigrams") or {})
            self._lexicon.update(self._personal_unigrams.keys())
            self._personal_bigrams = {k: Counter(v) for k, v in (raw.get("bigrams") or {}).items()}
            self._personal_trigrams = {}
            for key_str, val in (raw.get("trigrams") or {}).items():
                parts = key_str.split("\t", 1)
                if len(parts) == 2:
                    self._personal_trigrams[(parts[0], parts[1])] = Counter(val)
            self._active_val_acc = raw.get("active_val_acc")
            self._active_prototypes = list(raw.get("prototypes") or [])
            self._confirmed_samples = list(self._active_prototypes)
