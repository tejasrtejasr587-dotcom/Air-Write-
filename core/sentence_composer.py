"""2-Stage non-blocking sentence composer.

- Stage 1 (< 30 ms, offline): OCR confusion-weighted spell repair, capitalization,
  punctuation restoration, optional local LanguageTool (http://localhost:8081) with
  clean deterministic Python fallback (``LANGUAGETOOL_OFFLINE`` when unreachable).
- Stage 2 (on-demand background thread, stale-generation cancel): optional local
  Ollama/OpenAI-compatible or Cloud LLM rewrite with strict zero-hallucination prompt,
  falling back cleanly to deterministic formal phrasing (``LLM_OFFLINE``).
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from core.alphanum_disambiguator import AlphanumDisambiguator
from core.word_predictor import WordPredictor


ZERO_HALLUCINATION_SYSTEM_PROMPT = (
    "Fix handwriting OCR typos, capitalization, and punctuation, and rewrite into one "
    "clear, concise, professional English sentence. Preserve the exact meaning. Do not "
    "add facts, preamble, or commentary. Output ONLY the final sentence."
)

PROPER_NOUNS: dict[str, str] = {
    "tejas": "Tejas",
    "airwrite": "AirWrite",
    "monday": "Monday",
    "tuesday": "Tuesday",
    "wednesday": "Wednesday",
    "thursday": "Thursday",
    "friday": "Friday",
    "saturday": "Saturday",
    "sunday": "Sunday",
    "i": "I",
}

PRO_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"),
    (r"\bi'm\b", "I am"),
    (r"\bthx\b", "Thank you"),
    (r"\bpls\b", "please"),
    (r"\basap\b", "as soon as possible"),
    (r"\binfo\b", "information"),
    (r"\bmsg\b", "message"),
)


class SentenceComposer:
    """2-stage offline-first sentence cleanup and optional LLM professional polisher."""

    def __init__(
        self,
        predictor: WordPredictor | None = None,
        *,
        languagetool_url: str | None = None,
        llm_endpoint: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        llm_caller: Callable[[str, str], str] | None = None,
    ) -> None:
        self.predictor = predictor or WordPredictor()
        self.disambiguator = AlphanumDisambiguator(self.predictor.lexicon)
        self.languagetool_url = languagetool_url or os.environ.get("AIRWRITE_LANGUAGETOOL_URL")
        self.llm_endpoint = llm_endpoint or os.environ.get("AIRWRITE_LLM_ENDPOINT")
        self.llm_api_key = llm_api_key or os.environ.get("AIRWRITE_LLM_API_KEY")
        self.llm_model = llm_model or os.environ.get("AIRWRITE_LLM_MODEL", "local-model")
        self.llm_caller = llm_caller
        self._lock = threading.RLock()
        self._polish_gen = 0
        self._latest_result: dict[str, Any] = {
            "raw": "",
            "clean_grammar": "",
            "professional": "",
            "edits": [],
            "grammar_backend": "LOCAL_RULES",
            "pro_backend": "LLM_OFFLINE",
        }

    def _try_languagetool(self, text: str) -> tuple[str | None, str]:
        if not self.languagetool_url:
            return None, "LANGUAGETOOL_OFFLINE"
        try:
            data = urllib.parse.urlencode({"text": text, "language": "en-US"}).encode("utf-8")
            req = urllib.request.Request(f"{self.languagetool_url.rstrip('/')}/v2/check", data=data, method="POST")
            with urllib.request.urlopen(req, timeout=0.45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            matches = sorted(body.get("matches") or [], key=lambda m: -int(m.get("offset", 0)))
            out = text
            for m in matches:
                reps = m.get("replacements") or []
                if not reps:
                    continue
                off = int(m.get("offset", 0))
                ln = int(m.get("length", 0))
                out = out[:off] + str(reps[0].get("value", "")) + out[off + ln :]
            return out, "LANGUAGETOOL"
        except Exception:
            return None, "LANGUAGETOOL_OFFLINE"

    def compose_stage1(self, raw_text: str, *, input_mode: str = "AUTO") -> dict[str, Any]:
        """Instant offline Stage 1 cleanup (< 30 ms CPU)."""
        raw = str(raw_text or "").strip()
        if not raw:
            return {
                "raw": "",
                "clean_grammar": "",
                "professional": "",
                "edits": [],
                "grammar_backend": "LOCAL_RULES",
                "pro_backend": "LLM_OFFLINE",
            }

        tokens = re.findall(r"\S+", raw)
        cleaned: list[str] = []
        edits: list[dict[str, str]] = []
        prev_tok = ""

        for tok in tokens:
            m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", tok)
            lead, core, trail = (m.group(1), m.group(2), m.group(3)) if m else ("", tok, "")
            if not core:
                cleaned.append(tok)
                continue

            # Step 1: Alphanumeric coherence repair (e.g. 'wr1te' -> 'write', '1O4' -> '104').
            dis = self.disambiguator.disambiguate(
                [{"text": core, "confidence": 0.80}],
                prev_token=prev_tok,
                input_mode=input_mode,
            )
            step1 = dis["best_text"] or core

            # Step 2: OCR-confusion-weighted dictionary repair (e.g. 'hame' -> 'name').
            step2, _dist = self.predictor.lexicon_repair(step1, prev_tok) if step1.isalpha() else (step1, 0.0)

            # Step 3: Proper nouns & standalone 'i' -> 'I'.
            low = step2.lower()
            if low in PROPER_NOUNS:
                step2 = PROPER_NOUNS[low]

            if step2 != core:
                edits.append({"from": core, "to": step2, "reason": "ocr_repair"})
            cleaned.append(f"{lead}{step2}{trail}")
            prev_tok = step2

        sentence = " ".join(cleaned)
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]
        if sentence and sentence[-1] not in ".?!":
            sentence += "."

        lt_out, lt_status = self._try_languagetool(sentence)
        if lt_out is not None:
            sentence = lt_out

        pro_fallback = self._deterministic_formal(sentence)
        result = {
            "raw": raw,
            "clean_grammar": sentence,
            "professional": pro_fallback,
            "edits": edits,
            "grammar_backend": lt_status,
            "pro_backend": "LLM_OFFLINE",
        }
        with self._lock:
            self._latest_result = dict(result)
        return result

    @staticmethod
    def _deterministic_formal(clean_sentence: str) -> str:
        s = str(clean_sentence or "").strip()
        if not s:
            return ""
        for pat, rep in PRO_SUBSTITUTIONS:
            s = re.sub(pat, rep, s, flags=re.IGNORECASE)
        if s:
            s = s[0].upper() + s[1:]
        if s and s[-1] not in ".?!":
            s += "."
        return s

    def _call_llm(self, clean_sentence: str) -> tuple[str | None, str]:
        if self.llm_caller is not None:
            try:
                out = str(self.llm_caller(ZERO_HALLUCINATION_SYSTEM_PROMPT, clean_sentence) or "").strip()
                if out:
                    return out, "LLM_CUSTOM"
            except Exception:
                return None, "LLM_OFFLINE"
        if not self.llm_endpoint:
            return None, "LLM_OFFLINE"
        try:
            body = json.dumps({
                "model": self.llm_model,
                "messages": [
                    {"role": "system", "content": ZERO_HALLUCINATION_SYSTEM_PROMPT},
                    {"role": "user", "content": clean_sentence},
                ],
                "temperature": 0.1,
            }).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if self.llm_api_key:
                headers["Authorization"] = f"Bearer {self.llm_api_key}"
            req = urllib.request.Request(self.llm_endpoint, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = data["choices"][0]["message"]["content"].strip()
            return (txt, "LLM_REMOTE") if txt else (None, "LLM_OFFLINE")
        except Exception:
            return None, "LLM_OFFLINE"

    def invalidate_polish(self) -> int:
        """Cancel any in-flight Stage 2 polish job when sentence text changes."""
        with self._lock:
            self._polish_gen += 1
            return self._polish_gen

    def polish_stage2_sync(self, raw_text: str, *, input_mode: str = "AUTO", generation: int | None = None) -> dict[str, Any]:
        stage1 = self.compose_stage1(raw_text, input_mode=input_mode)
        with self._lock:
            gen = self._polish_gen if generation is None else generation
            if gen != self._polish_gen:
                return {"cancelled": True, **stage1}
        llm_txt, pro_status = self._call_llm(stage1["clean_grammar"])
        with self._lock:
            if gen != self._polish_gen:
                return {"cancelled": True, **stage1}
            if llm_txt is not None:
                stage1["professional"] = llm_txt
                stage1["pro_backend"] = pro_status
            else:
                stage1["professional"] = self._deterministic_formal(stage1["clean_grammar"])
                stage1["pro_backend"] = "LLM_OFFLINE"
            self._latest_result = dict(stage1)
            return {"cancelled": False, **stage1}

    def schedule_polish(
        self,
        raw_text: str,
        *,
        input_mode: str = "AUTO",
        on_done: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Launch Stage 2 polish on a background daemon thread; cancels stale jobs."""
        gen = self.invalidate_polish()

        def _worker() -> None:
            res = self.polish_stage2_sync(raw_text, input_mode=input_mode, generation=gen)
            if not res.get("cancelled") and on_done is not None:
                on_done(res)

        t = threading.Thread(target=_worker, daemon=True, name="airwrite-sentence-polish")
        t.start()
        return gen

    def latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_result)
