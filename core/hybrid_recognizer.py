"""C5 Dual-Engine Cascade Recognizer with stale-generation cancellation.

Combines:
- Stream A1: Offline Personal Kinematic Banded-DTW + 2D Shape (core/recognition/PersonalPredictor)
- Stream A2: Optional Stage 2 ONNX CTC model (core/online_ctc_adapter.py)
- Stream B:  Visual bitmap OCR (core/ocr_engine.py — offline TrOCR or optional few-shot VLM)
- Rescorer:  AlphanumDisambiguator + confusion-weighted bigram/trigram LM (core/word_predictor.py)
"""
from __future__ import annotations

import threading
from typing import Any, Sequence

from core.alphanum_disambiguator import AlphanumDisambiguator, normalize_input_mode
from core.dataset.stroke_cleaner import clean_strokes
from core.ocr_engine import OCREngine
from core.online_ctc_adapter import OnlineCTCAdapter
from core.recognition import PersonalPredictor
from core.recognition.allographs import (
    CHAR_TO_BUCKET,
    LookalikeFamilyRouter,
    canonical_label,
    extract_kinematic_dna,
    extract_topology_fingerprint,
)
from core.word_predictor import WordPredictor


class HybridCascadeRecognizer:
    """Thread-safe dual-engine recognizer enforcing stale (word_id, generation_id) discard."""

    def __init__(
        self,
        *,
        personal_predictor: PersonalPredictor | None = None,
        ctc_adapter: OnlineCTCAdapter | None = None,
        ocr_engine: OCREngine | None = None,
        word_predictor: WordPredictor | None = None,
        low_confidence_threshold: float = 0.75,
    ) -> None:
        self.word_predictor = word_predictor or WordPredictor()
        self.disambiguator = AlphanumDisambiguator(self.word_predictor.lexicon)
        self.personal_predictor = personal_predictor or PersonalPredictor()
        self.ctc_adapter = ctc_adapter or OnlineCTCAdapter()
        self.ocr_engine = ocr_engine or OCREngine(enable_trocr=False)
        self.router = self.personal_predictor.router if hasattr(self.personal_predictor, "router") else LookalikeFamilyRouter()
        self.low_confidence_threshold = float(low_confidence_threshold)
        self._lock = threading.RLock()
        self._latest_generation: dict[int, int] = {}

    def bump_generation(self, word_id: int) -> int:
        """Advance generation_id for a word (e.g., delayed 'i' dot or 't' bar arrived)."""
        with self._lock:
            nxt = self._latest_generation.get(word_id, 0) + 1
            self._latest_generation[word_id] = nxt
            return nxt

    def is_stale(self, word_id: int, generation_id: int) -> bool:
        with self._lock:
            return generation_id < self._latest_generation.get(word_id, 0)

    def backend_status(self) -> dict[str, Any]:
        ocr_st = self.ocr_engine.status()
        ctc_st = self.ctc_adapter.status()
        return {
            "local": "READY",
            "ocr": ocr_st,
            "onnx_ctc": ctc_st,
            "label": (
                f"Engine: Local Offline"
                f" | TrOCR: {'Ready' if ocr_st.get('backend') == 'trocr_small' else ('VLM' if ocr_st.get('backend') == 'few_shot_vlm' else 'Not Downloaded')}"
            ),
        }

    def apply_swap_correction(
        self,
        chosen_label: str,
        raw_strokes: Sequence[Any],
        *,
        wrong_label: str | None = None,
        sub_label: str | None = None,
        cap_only: bool = False,
    ) -> dict[str, Any]:
        """Log a 1-tap twin-swap correction into the isolated bucket judge & writer preferences."""
        truth = canonical_label(chosen_label)
        if not truth:
            return {"ok": False, "reason": "Empty target label"}
        clean_res = clean_strokes(list(raw_strokes))
        strokes = clean_res["cleaned_strokes"] or clean_res["raw_strokes"]
        topo = extract_topology_fingerprint(strokes)
        kin = extract_kinematic_dna(strokes, cap_only=cap_only)
        bucket = CHAR_TO_BUCKET.get(truth) or self.router.route(topo, kin, [truth])["bucket"]
        pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = [(topo, kin, truth)]
        if wrong_label and canonical_label(wrong_label) != truth:
            # Teach contrast between truth and wrong label inside this bucket only.
            self.router.train_bucket_hard_negative(bucket, [(topo, kin, truth), (topo, kin, truth)], lr=0.12, epochs=2)
        if hasattr(self.personal_predictor, "record_allograph_preference"):
            self.personal_predictor.record_allograph_preference(truth, sub_label or truth)
        res = self.personal_predictor.correct_and_learn(truth, strokes)
        return {"ok": True, "label": truth, "bucket": bucket, "learn": res}

    def recognize_word(
        self,
        word_id: int,
        generation_id: int,
        raw_strokes: Sequence[Any],
        *,
        geom_meta: dict[str, Any] | None = None,
        prev_token: str = "",
        input_mode: str = "AUTO",
        extra_candidates: Sequence[dict[str, Any]] | None = None,
        few_shot_examples: Sequence[dict[str, Any]] | None = None,
        cap_only: bool = False,
        lattice: Sequence[Sequence[dict[str, Any] | str]] | None = None,
    ) -> dict[str, Any] | None:
        """Fuse Stream A1/A2/B + 2-stage lookalike router + disambiguator + LM."""
        with self._lock:
            if generation_id < self._latest_generation.get(word_id, 0):
                return None
            self._latest_generation[word_id] = max(self._latest_generation.get(word_id, 0), generation_id)

        mode = normalize_input_mode(input_mode)
        clean_res = clean_strokes(list(raw_strokes))
        strokes = clean_res["cleaned_strokes"] or clean_res["raw_strokes"]

        geom = geom_meta or {}
        topo = extract_topology_fingerprint(
            strokes,
            baseline_y=geom.get("baseline_y"),
            x_height=geom.get("x_height"),
        )
        kin_dna = extract_kinematic_dna(strokes, cap_only=cap_only)

        # Stream A1: Offline Kinematic DTW + 2D Shape (with allograph sub-classes)
        a1_out = self.personal_predictor.predict(strokes, top_k=5, cap_only=cap_only)
        # Stream A2: Optional ONNX CTC checkpoint
        a2_out = self.ctc_adapter.predict(strokes, top_k=5)
        # Stream B: Visual OCR (TrOCR / VLM)
        b_out = self.ocr_engine.recognize(strokes, few_shot_examples=few_shot_examples, top_k=5)

        if self.is_stale(word_id, generation_id):
            return None

        # Aggregate candidate confidences across streams.
        fused: dict[str, float] = {}
        stream_breakdown: dict[str, Any] = {
            "stream_a1_local": [{"text": p["label"], "confidence": p["confidence"]} for p in a1_out.get("predictions", [])],
            "stream_a2_onnx": list(a2_out.get("candidates", [])),
            "stream_b_visual": list(b_out.get("candidates", [])),
        }

        def _add_stream(items: Sequence[dict[str, Any]], weight: float, key_text: str = "text") -> None:
            for it in items:
                txt = canonical_label(str(it.get(key_text) or "").strip())
                if not txt:
                    continue
                c = max(0.0, min(1.0, float(it.get("confidence", 0.0))))
                fused[txt] = fused.get(txt, 0.0) + c * weight

        has_b = bool(b_out.get("candidates"))
        has_a2 = bool(a2_out.get("candidates"))
        if has_b:
            _add_stream(b_out["candidates"], 0.55)
            _add_stream(a2_out["candidates"], 0.25 if has_a2 else 0.0)
            _add_stream(a1_out.get("predictions", []), 0.20 if has_a2 else 0.45, key_text="label")
        elif has_a2:
            _add_stream(a2_out["candidates"], 0.60)
            _add_stream(a1_out.get("predictions", []), 0.40, key_text="label")
        else:
            _add_stream(a1_out.get("predictions", []), 1.0, key_text="label")

        if extra_candidates:
            _add_stream(extra_candidates, 0.85)

        # Stage 1 + 2: Route single-character glyphs through isolated specialist micro-judges.
        routed_bucket: str | None = None
        judge_out: dict[str, Any] | None = None
        single_char_like = bool(fused) and all(len(k) == 1 for k in list(fused.keys())[:3])
        if single_char_like or not fused:
            rt = self.router.route(topo, kin_dna, list(fused.keys())[:3])
            routed_bucket = rt["bucket"]
            judge_out = self.router.score_bucket(
                routed_bucket,
                topo,
                kin_dna,
                priors={k: v * 0.6 for k, v in fused.items() if len(k) == 1},
                input_mode=mode,
            )
            for jc in judge_out["ranked_candidates"][:4]:
                fused[jc["label"]] = fused.get(jc["label"], 0.0) + 0.32 * float(jc["prob"])

        # Normalize & inject confusion-weighted lexicon repairs (e.g. 'my hame' -> 'my name').
        cand_list: list[dict[str, Any]] = []
        max_sc = max(fused.values(), default=1.0)
        for txt, sc in sorted(fused.items(), key=lambda kv: -kv[1])[:8]:
            norm_c = min(1.0, sc / max(max_sc, 1e-6)) * min(1.0, max_sc)
            cand_list.append({"text": txt, "confidence": round(norm_c, 4)})
            if mode != "NUMBERS" and txt.isalpha() and len(txt) >= 2:
                repaired, dist = self.word_predictor.lexicon_repair(txt, prev_token)
                if repaired != txt and repaired.lower() != txt.lower():
                    bg = self.word_predictor.bigram_score(prev_token, repaired)
                    rep_conf = max(0.0, min(0.99, norm_c * (0.94 + 0.14 * bg) - 0.04 * dist))
                    cand_list.append({"text": repaired, "confidence": round(rep_conf, 4)})

        if lattice:
            lat_out = self.disambiguator.resolve_twin_lattice(lattice, input_mode=mode, prev_token=prev_token)
            for lc in lat_out.get("ranked_candidates", [])[:3]:
                cand_list.append({"text": lc["text"], "confidence": max(0.3, float(lc.get("base_confidence", 0.5)))})

        # Run AlphanumDisambiguator + confusion-weighted bigram bonus.
        dis_out = self.disambiguator.disambiguate(
            cand_list,
            geom_meta={
                **geom,
                "sharp_corner_count": geom.get("sharp_corner_count", kin_dna["sharp_corner_count"]),
                "has_descender": geom.get("has_descender", topo["descender_drop_ratio"] >= 0.30),
            },
            prev_token=prev_token,
            input_mode=mode,
        )
        # Re-rank with bigram transition probability from WordPredictor.
        rescored = []
        for rc in dis_out["ranked_candidates"]:
            bg = self.word_predictor.bigram_score(prev_token, rc["text"]) if prev_token else 0.0
            rescored.append({
                "text": rc["text"],
                "confidence": round(min(0.99, max(0.0, rc["base_confidence"] + 0.12 * bg)), 4),
                "score": round(rc["score"] + 0.35 * bg, 4),
                "is_numeric": rc["is_numeric"],
                "reasons": rc["reasons"] + (["bigram_context"] if bg > 0.2 else []),
            })
        rescored.sort(key=lambda r: (-r["score"], -r["confidence"], r["text"]))

        if self.is_stale(word_id, generation_id):
            return None

        best_text = rescored[0]["text"] if rescored else ""
        best_conf = rescored[0]["confidence"] if rescored else 0.0
        low_flag = bool(best_conf < self.low_confidence_threshold)
        twin_chips = [
            {
                "text": r["text"],
                "confidence": r["confidence"],
                "bucket": routed_bucket,
                "reasons": r["reasons"][:3],
            }
            for r in rescored[:4]
        ] if (low_flag or (len(rescored) > 1 and (best_conf - rescored[1]["confidence"]) < 0.22)) else []

        return {
            "word_id": int(word_id),
            "generation_id": int(generation_id),
            "best_text": best_text,
            "confidence": round(float(best_conf), 4),
            "top_k": rescored[:5],
            "twin_chips": twin_chips,
            "bucket": routed_bucket,
            "topology": topo,
            "kinematics": kin_dna,
            "stream_breakdown": stream_breakdown,
            "low_confidence_flag": low_flag,
            "backend_status": self.backend_status(),
            "hook_trimmed_count": int(clean_res.get("hook_trimmed_count", 0)),
        }
