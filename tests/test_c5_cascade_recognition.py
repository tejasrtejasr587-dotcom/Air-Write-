"""Comprehensive automated verification for the C5 Dual-Engine Cascade:
- Pre-cleaner (spike, blip, retraction hook, i-dot / t-bar / >=60 deg corner preservation)
- Alphanumeric disambiguator (Room 1O4, 2O26, c0ld, wr1te, NUMBERS mode, geometry, corners)
- Hybrid fusion + confusion-weighted bigram ('my hame' -> 'my name') + stale generation cancel
- Honest missing TrOCR / ONNX statuses
- Live 3-word predictor (< 5 ms), undo without ink strokes, confirm_and_learn 80/20 gate
- 2-stage sentence composer + stale polish cancellation + reversible Clean Script
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.web import WebRuntime
from core.alphanum_disambiguator import AlphanumDisambiguator
from core.dataset.stroke_cleaner import clean_strokes
from core.hybrid_recognizer import HybridCascadeRecognizer
from core.line_aligner import Mark, extract_alignment_metadata
from core.ocr_engine import OCREngine, render_clean_word_bitmap
from core.online_ctc_adapter import OnlineCTCAdapter, extract_ctc_kinematics_6d
from core.sentence_composer import SentenceComposer
from core.word_predictor import WordPredictor


def test_precleaner_strips_spike_blip_hook_and_preserves_dot_bar_corners_raw():
    # Main 'V'-shaped stem (sharp >= 60 deg corner) with mid-stroke spike + trailing retraction hook.
    main_stroke = [
        [100.0, 100.0],
        [104.0, 118.0],
        [108.0, 136.0],
        [112.0, 154.0],
        [116.0, 172.0],
        [240.0, 172.0],  # huge single-frame detour spike (>3.2x normal step)
        [120.0, 190.0],
        [124.0, 208.0],
        [142.0, 190.0],  # sharp >=60 deg corner
        [152.0, 170.0],
        [162.0, 150.0],
        [172.0, 130.0],
        [182.0, 110.0],
        [192.0, 128.0],  # trailing exit retraction hook
    ]
    i_dot = [[102.0, 62.0]]  # protected upper diacritic above word x-span
    t_bar = [[92.0, 118.0], [128.0, 118.0]]  # protected crossbar near stem
    stray_blip = [[420.0, 420.0], [423.0, 421.0]]  # distant stray micro-blip

    raw_copy = [list(list(p) for p in s) for s in (main_stroke, i_dot, t_bar, stray_blip)]
    res = clean_strokes([main_stroke, i_dot, t_bar, stray_blip])

    # raw_strokes preserved intact (zero mutation).
    assert res["raw_strokes"] == raw_copy
    reasons = {seg["reason"] for seg in res["removed_segments"]}
    assert "SPIKE" in reasons
    assert "STRAY_BLIP" in reasons
    assert res["hook_trimmed_count"] >= 1
    assert res["diacritics_protected"] >= 1
    assert res["corners_preserved"] >= 1
    # Verify dot & bar kept, distant stray blip removed.
    assert any(len(s) == 1 and abs(s[0][0] - 102.0) < 1.0 for s in res["cleaned_strokes"])
    assert not any(s[0][0] > 400.0 for s in res["cleaned_strokes"])


def test_line_aligner_extract_alignment_metadata():
    v_mark = Mark(
        id=1,
        raw_points=((100.0, 100.0), (140.0, 220.0), (180.0, 100.0)),
        word_id=0,
        accent=False,
        is_dot=False,
        ended=1.0,
    )
    dot_mark = Mark(id=2, raw_points=((140.0, 70.0),), word_id=0, accent=True, is_dot=True, ended=1.2)
    meta = extract_alignment_metadata([v_mark, dot_mark])
    assert meta["sharp_corner_count"] >= 1
    assert meta["diacritic_count"] == 1
    assert meta["x_height"] > 0
    assert meta["cap_height_ratio"] > 0


def test_alphanum_disambiguator_modes_context_geometry_and_corners():
    dis = AlphanumDisambiguator()

    # AUTO context repairs
    r1 = dis.disambiguate([{"text": "1O4", "confidence": 0.85}], prev_token="Room", input_mode="AUTO")
    assert r1["best_text"] == "104" and r1["is_numeric_token"] is True

    r2 = dis.disambiguate([{"text": "2O26", "confidence": 0.88}], input_mode="AUTO")
    assert r2["best_text"] == "2026"

    r3 = dis.disambiguate([{"text": "c0ld", "confidence": 0.82}], input_mode="AUTO")
    assert r3["best_text"] == "cold"

    r4 = dis.disambiguate([{"text": "wr1te", "confidence": 0.82}], input_mode="AUTO")
    assert r4["best_text"] == "write"

    # NUMBERS mode forces ambiguous letters into digits
    assert dis.disambiguate([{"text": "O", "confidence": 0.8}], input_mode="NUMBERS")["best_text"] == "0"
    assert dis.disambiguate([{"text": "l", "confidence": 0.8}], input_mode="NUMBERS")["best_text"] == "1"
    assert dis.disambiguate([{"text": "S", "confidence": 0.8}], input_mode="NUMBERS")["best_text"] == "5"

    # Cap-height oval favors 0/O over lowercase o
    cap_res = dis.disambiguate(
        [{"text": "o", "confidence": 0.78}, {"text": "0", "confidence": 0.76}],
        geom_meta={"cap_height_ratio": 1.45, "has_descender": False},
        input_mode="AUTO",
    )
    assert cap_res["best_text"] in ("0", "O")

    # Sharp corners favor Z/2 over smooth S
    corner_res = dis.disambiguate(
        [{"text": "S", "confidence": 0.76}, {"text": "2", "confidence": 0.75}, {"text": "Z", "confidence": 0.75}],
        geom_meta={"sharp_corner_count": 2},
        input_mode="AUTO",
    )
    assert corner_res["best_text"] in ("2", "Z")


def test_honest_missing_backends_and_ctc_6d_features():
    ctc = OnlineCTCAdapter(model_path=None)
    st = ctc.predict([[(0, 0), (10, 10), (20, 0)]])
    assert st["status"] == "MODEL_NOT_LOADED"
    assert st["candidates"] == []

    feats = extract_ctc_kinematics_6d([[(0, 0), (10, 10), (20, 0)]], n=48)
    assert feats.shape == (48, 6) and np.isfinite(feats).all()

    ocr = OCREngine(enable_trocr=False)
    ost = ocr.recognize([[(0, 0), (10, 20), (20, 0)], [(10, -8)]])
    assert ost["status"] == "LOCAL_ONLY"
    assert ost["candidates"] == []
    assert ocr.status()["trocr_status"] == "TROCR_NOT_DOWNLOADED"

    bmp = render_clean_word_bitmap([[(0, 0), (10, 20), (20, 0)], [(10, -8)]])
    assert bmp.dtype == np.uint8 and (bmp == 0).any() and (bmp == 255).any()


def test_hybrid_fusion_stale_cancellation_and_confirm_to_learn_gate(tmp_path):
    store_path = tmp_path / "profile_lm.json"
    wp = WordPredictor(store_path=store_path)
    hyb = HybridCascadeRecognizer(word_predictor=wp)

    # Bigram + confusion-weighted repair resolves 'my hame' -> 'my name'
    res = hyb.recognize_word(
        word_id=1,
        generation_id=1,
        raw_strokes=[[(10, 10), (20, 40), (30, 10)]],
        prev_token="my",
        extra_candidates=[{"text": "hame", "confidence": 0.78}],
    )
    assert res is not None
    assert res["best_text"].lower() == "name"

    # Stale generation cancellation (e.g., delayed 'i' dot bumped generation to 2)
    assert hyb.bump_generation(1) == 2
    stale_res = hyb.recognize_word(
        word_id=1,
        generation_id=1,
        raw_strokes=[[(10, 10), (20, 40)]],
    )
    assert stale_res is None

    # confirm_and_learn persists & passes 80/20 gate; rejects degraded update when validation fails
    good_stroke = [[(0.0, 0.0), (10.0, 20.0), (20.0, 20.0), (30.0, 0.0)]]
    for _ in range(4):
        out = wp.confirm_and_learn(good_stroke, good_stroke, "?", "customword", prev_token="hello")
        assert out["promoted"] is True
    assert store_path.is_file()

    # Deliberately degraded validator rejects candidate
    wp_gate = WordPredictor(
        store_path=tmp_path / "gate_lm.json",
        on_validate_prototypes=lambda protos, _val: 0.9 if len(protos) <= 1 else 0.4,
    )
    val_samples = [{"label": "a", "sig": [0.0] * 8}]
    wp_gate.confirm_and_learn(good_stroke, good_stroke, "a", "a", force_val_set=val_samples)
    rej = wp_gate.confirm_and_learn(good_stroke, good_stroke, "b", "b", force_val_set=val_samples)
    assert rej["promoted"] is False and rej["gate_status"] == "REJECTED_REGRESSION"


def test_word_predictor_sentence_composer_and_runtime_commands(tmp_path):
    wp = WordPredictor(store_path=tmp_path / "wp.json")
    t0 = time.perf_counter()
    chips = wp.predict_next_words(["we", "have", "a", "meeting"], limit=3)
    pred_ms = (time.perf_counter() - t0) * 1000.0
    assert pred_ms < 5.0
    assert len(chips) == 3
    assert any(c["word"] in ("today", "tomorrow", "at") for c in chips)

    comp = SentenceComposer(wp)
    t1 = time.perf_counter()
    s1 = comp.compose_stage1("i can wr1te")
    comp_ms = (time.perf_counter() - t1) * 1000.0
    assert comp_ms < 30.0
    assert s1["clean_grammar"] == "I can write."
    assert s1["grammar_backend"] == "LANGUAGETOOL_OFFLINE"
    assert s1["pro_backend"] == "LLM_OFFLINE"

    s2 = comp.compose_stage1("my hame is tejas")
    assert s2["clean_grammar"] == "My name is Tejas."

    # Stale polish job cancellation when sentence text edits mid-flight
    gate = threading.Event()
    def slow_llm(_sys, txt):
        gate.wait(timeout=0.3)
        return f"Polished: {txt}"
    comp_slow = SentenceComposer(wp, llm_caller=slow_llm)
    results = []
    comp_slow.schedule_polish("hello world", on_done=lambda r: results.append(r))
    comp_slow.invalidate_polish()
    gate.set()
    time.sleep(0.05)
    assert results == []  # Cancelled stale job never overwrites newer state.

    # WebRuntime commands: suggestion append + Undo without synthesizing ink, reversible Clean Script
    rt = WebRuntime(Config(), dataset_root=tmp_path / "ds")
    try:
        r_mode = rt.command({"action": "set_recognition_mode", "mode": "NUMBERS", "client": "c1"})
        assert r_mode["recognition_mode"] == "NUMBERS"

        rt.session.canvas.start()
        raw_pt = (120.0, 140.0)
        rt.session.canvas.append(raw_pt)
        rt.session.canvas.append((160.0, 180.0))
        rt.session.canvas.end()
        orig_pts = rt.session.canvas.strokes[0].raw_points

        rt.command({"action": "accept_word_suggestion", "text": "meeting", "client": "c1"})
        assert len(rt.session.canvas.strokes) == 1  # No fake ink strokes synthesized!
        assert rt.snapshot()["c5_cascade"]["accepted_tokens"] == ["meeting"]

        rt.command({"action": "undo_word_suggestion", "client": "c1"})
        assert rt.snapshot()["c5_cascade"]["accepted_tokens"] == []

        cs = rt.command({"action": "replace_canvas_clean_script", "text": "Meeting.", "client": "c1"})
        assert cs["view_mode"] == "FONT" and cs["reversible"] is True
        assert rt.session.canvas.strokes[0].raw_points == orig_pts  # raw_points strictly intact!
    finally:
        rt.close()


def test_scheduler_hybrid_wiring_timeout_fallback_and_clean_script_undo(tmp_path):
    from core.dual_view import RecognitionResult, RecognitionScheduler, RecognitionState, RecognitionStatus, RecognizerProvider, ViewMode, WordGeometry
    from core.line_aligner import Mark

    # (a) Writing a word while space_held is True still ticks scheduler & bumps canvas version on result.
    rt = WebRuntime(Config(), dataset_root=tmp_path / "ds_a")
    try:
        c = rt.session.canvas
        c.start()
        for i in range(28):
            a = 2.0 * math.pi * i / 27.0
            c.append((200.0 + 35.0 * math.cos(a), 290.0 + 35.0 * math.sin(a)))
        c.end()
        c.complete_word()
        ver_before = c.version
        rt.space_held = True
        # Advance scheduler past late-attach window even while space_held=True
        if c.scheduler:
            for wid in list(c.scheduler._scheduled_times.keys()):
                c.scheduler._scheduled_times[wid] = rt.clock() - 1.0
        deadline = time.time() + 3.5
        while time.time() < deadline:
            rt.snapshot()
            vals = list(c.recognition_states.values())
            if vals and all(s.status.value != "PENDING" for s in vals):
                break
            time.sleep(0.05)
        rt.space_held = False
        st0 = c.recognition_states.get(0)
        assert st0 is not None
        assert st0.status in (RecognitionStatus.OK, RecognitionStatus.LOW_CONFIDENCE)
        assert st0.text is not None and len(st0.text) >= 1
        assert c.version > ver_before
    finally:
        rt.close()

    # (b) Stalled primary recognizer hits timeout guard & falls back cleanly (never strands later words).
    class HungProvider(RecognizerProvider):
        @property
        def name(self): return "hung"
        def available(self): return (True, "hung")
        def recognize(self, wg, strokes, language="en"):
            time.sleep(5.0)
            return RecognitionResult(RecognitionStatus.OK, (("never", 1.0),), self.name)

    class FastFallback(RecognizerProvider):
        @property
        def name(self): return "fast_fb"
        def available(self): return (True, "ok")
        def recognize(self, wg, strokes, language="en"):
            return RecognitionResult(RecognitionStatus.OK, (("okword", 0.92),), self.name)

    done = []
    sched = RecognitionScheduler(
        HungProvider(),
        on_result=lambda wid, st: done.append((wid, st.status, st.text)),
        job_timeout_s=0.15,
        fallback_provider=FastFallback(),
    )
    try:
        m = Mark(id=1, raw_points=((10.0, 10.0), (50.0, 50.0)), word_id=1, accent=False, is_dot=False, ended=1.0)
        g = WordGeometry(1, (1,), (10.0, 10.0, 50.0, 50.0), 50.0, 40.0, 40.0, 0)
        s = RecognitionState(word_id=1, generation=0)
        sched.schedule_recognition(g, [m], s, delay=0.0, immediate=True)
        deadline = time.time() + 2.0
        while not done and time.time() < deadline:
            time.sleep(0.03)
        assert done == [(1, RecognitionStatus.OK, "okword")]
    finally:
        sched.close()

    # (c) replace_canvas_clean_script populates recognition_states (user_edited=True), keeps raw_points, reverts on Undo.
    rt2 = WebRuntime(Config(), dataset_root=tmp_path / "ds_c")
    try:
        c2 = rt2.session.canvas
        c2.start()
        c2.append((100.0, 150.0))
        c2.append((150.0, 150.0))
        c2.end()
        orig_pts = c2.strokes[0].raw_points
        res = rt2.command({"action": "replace_canvas_clean_script", "text": "Hello", "client": "c1"})
        assert res["view_mode"] == "FONT" and res["reversible"] is True
        assert 0 in c2.word_geometries
        assert c2.recognition_states[0].user_edited is True
        assert c2.recognition_states[0].status == RecognitionStatus.OK
        assert c2.recognition_states[0].text == "Hello"
        assert c2.strokes[0].raw_points == orig_pts

        # Undo restores previous recognition state cleanly.
        c2.undo()
        assert c2.recognition_states[0].text != "Hello" or c2.recognition_states[0].user_edited is False
    finally:
        rt2.close()
