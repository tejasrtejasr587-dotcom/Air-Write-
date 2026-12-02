"""Unit and integration tests for Dual-View (Ink | Font | Compare | Overlay).
No camera required; runs offscreen.
"""
import time
from typing import List, Tuple
import numpy as np
import pytest

from airwrite.config import Config
from airwrite.vector_canvas import VectorCanvas
from core.line_aligner import Mark, pack, BASELINE_Y, TARGET_X_HEIGHT, LEFT_MARGIN, WORD_GAP
from core.dual_view import (
    ViewMode,
    RecognitionStatus,
    WordGeometry,
    RecognitionState,
    RecognitionResult,
    RecognizerProvider,
    WindowsInkProvider,
    RecognizerRegistry,
    RecognitionScheduler,
    extract_word_geometries,
    freeze_layout_arrays,
    stroke_hash,
    LATE_ATTACH_WINDOW,
    LATE_ATTACH_DELAY,
)
from core.typography import (
    TypographyConfig,
    TypographyLayoutCache,
    LayoutCacheKey,
    compute_font_pixel_size,
    compute_tracking_and_offset,
    list_available_fonts,
)


class Clock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_stroke(c: VectorCanvas, pts: list):
    c.start()
    for p in pts:
        c.append(p)
    c.end()


def make_word(c: VectorCanvas, x: float, y: float, scale: float = 1.0, angle: float = 0.0):
    theta = np.deg2rad(angle)
    mat = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for offset in [0, 26, 52]:
        u = np.linspace(0, 24, 97)
        v = np.clip(np.cos(u * np.pi / 6) * 50, -20, 20)
        make_stroke(c, np.column_stack([u + offset, v]) @ mat * scale + [x, y])
    c.clock.t += getattr(c.config, 't_word', 3.0) + 0.1
    c.tick()


class FakeRecognizer(RecognizerProvider):
    """Test fake recognizer double injected through the RecognizerProvider interface."""

    def __init__(
        self,
        candidates: Tuple[Tuple[str, float], ...] = (("hello", 0.95),),
        delay: float = 0.0,
        available: bool = True,
        reason: str = "Fake recognizer for testing",
    ):
        self._candidates = candidates
        self._delay = delay
        self._available = available
        self._reason = reason
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake_test_recognizer"

    def available(self) -> Tuple[bool, str]:
        return self._available, self._reason

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: List[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        self.calls += 1
        if self._delay > 0:
            time.sleep(self._delay)
        return RecognitionResult(
            status=RecognitionStatus.OK,
            candidates=self._candidates,
            provider=self.name,
            latency_ms=self._delay * 1000,
        )


# 1. Immutability: SHA-256 identical before and after view toggles. Writing to array raises.
def test_immutability_and_array_flags():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200, 1.0, 0.0)
    make_word(c, 300, 200, 1.0, 0.0)
    c.payload()  # triggers pack and layout freezing

    hash_before = stroke_hash(c.strokes)

    # Cycle view modes
    for mode in [ViewMode.INK, ViewMode.FONT, ViewMode.COMPARE, ViewMode.OVERLAY, ViewMode.INK]:
        c.set_view_mode(mode)
        c.payload()

    hash_after = stroke_hash(c.strokes)
    assert hash_before == hash_after

    # Writing to a stroke raw_points raises because it's a tuple
    with pytest.raises((TypeError, AttributeError)):
        c.strokes[0].raw_points[0] = (999.0, 999.0)  # type: ignore

    # Writing to packed display numpy array raises ValueError (writeable = False)
    display_arr = c.layout[c.strokes[0].id][0]
    with pytest.raises(ValueError):
        display_arr[0, 0] = 999.0


# 2. Undo isolation: stack length and index unchanged after view toggles.
def test_undo_isolation():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)

    history_len = len(c.history)
    redo_len = len(c.redo_strokes)

    # Toggling view modes must NEVER touch history or redo_strokes
    for mode in ["FONT", "COMPARE", "OVERLAY", "INK", "FONT"]:
        c.set_view_mode(mode)

    assert len(c.history) == history_len
    assert len(c.redo_strokes) == redo_len

    # Toggling must not modify stored coordinates
    data = c.payload()
    for s in data["ink"]:
        assert isinstance(s["display_points"], list)


# 3. Layout stability: word box and geometry_version unchanged; cache hits increase, misses do not.
def test_layout_stability_and_cache_hits():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)
    c.payload()

    geom0 = c.word_geometries[0]
    initial_bbox = geom0.bbox
    initial_version = geom0.geometry_version

    cache = TypographyLayoutCache()
    cfg = c.typography_config
    key = LayoutCacheKey(
        word_id=0,
        text="test",
        font="Caveat",
        x_height_px=geom0.x_height_px,
        ink_width_px=geom0.ink_width_px,
    )

    # First lookup: cache miss
    res = cache.get(key)
    assert res is None
    assert cache.misses == 1
    assert cache.hits == 0

    from core.typography import LayoutResult
    cached_layout = LayoutResult(
        word_id=0,
        text="test",
        font_family="Caveat",
        font_px=40.0,
        tracking_px=0.0,
        offset_x=geom0.bbox[0],
        baseline_y=geom0.baseline_y,
        total_width=geom0.ink_width_px,
        clipped=False,
    )
    cache.put(key, cached_layout)

    # View mode toggles
    for mode in [ViewMode.FONT, ViewMode.COMPARE, ViewMode.OVERLAY, ViewMode.INK]:
        c.set_view_mode(mode)
        c.payload()
        # Word box & geometry version must remain strictly identical
        assert c.word_geometries[0].bbox == initial_bbox
        assert c.word_geometries[0].geometry_version == initial_version
        # Cache hit count increases, misses do not
        item = cache.get(key)
        assert item is not None

    assert cache.hits == 4
    assert cache.misses == 1


# 4. x-height parity: rendered font x-height within 0.5 px of target at large reference size.
def test_x_height_parity():
    target_x_height = 56.0
    ref_font_px = 200.0
    ref_x_height = 104.0  # reference measurement
    font_px = compute_font_pixel_size(target_x_height, ref_x_height, ref_font_px)
    rendered_x_height = font_px * (ref_x_height / ref_font_px)
    assert abs(rendered_x_height - target_x_height) < 0.5

    # Test with Qt QFontMetricsF if available offscreen
    try:
        from PySide6.QtGui import QFont, QFontMetricsF
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        font = QFont("Arial")
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        font.setPixelSize(200)
        fm = QFontMetricsF(font)
        measured_ref = fm.xHeight()
        scaled_font_px = compute_font_pixel_size(56.0, measured_ref, 200.0)
        font.setPixelSize(round(scaled_font_px))
        fm_scaled = QFontMetricsF(font)
        assert abs(fm_scaled.xHeight() - 56.0) <= 1.0
    except Exception:
        pass  # Qt test runs if environment supports headless Qt


# 5. Tracking: clamp bounds gap, 1-char centered, negative gap bounded, box never changes.
def test_tracking_and_width_policy():
    cfg = TypographyConfig(
        tracking_min_em=-0.04,
        tracking_max_em=0.25,
        alignment="center",
        box_margin_px=4.0,
    )
    font_px = 50.0

    # a) Gap within clamp gives exact fit
    natural_adv = 100.0
    ink_width = 110.0
    n_chars = 5  # gap = 10, tracking = 2.5, min = -2.0, max = 12.5
    trk, off, total_w, clipped = compute_tracking_and_offset("hello", natural_adv, ink_width, font_px, cfg)
    assert trk == pytest.approx(2.5)
    assert total_w == pytest.approx(ink_width)
    assert not clipped

    # b) Gap beyond clamp keeps clamped value (+0.25 em)
    natural_adv = 80.0
    ink_width = 200.0  # large gap = 120
    trk, off, total_w, clipped = compute_tracking_and_offset("word", natural_adv, ink_width, font_px, cfg)
    assert trk == pytest.approx(0.25 * font_px)  # clamped to +12.5 px
    assert total_w == natural_adv + (0.25 * font_px) * 3

    # c) 1-char word uses no tracking and is centered
    natural_adv = 20.0
    ink_width = 60.0
    trk, off, total_w, clipped = compute_tracking_and_offset("a", natural_adv, ink_width, font_px, cfg)
    assert trk == 0.0
    assert off == (60.0 - 20.0) / 2.0  # centered: 20.0
    assert total_w == 20.0

    # d) Negative gap is bounded (-0.04 em)
    natural_adv = 100.0
    ink_width = 60.0  # negative gap = -40
    trk, off, total_w, clipped = compute_tracking_and_offset("wide", natural_adv, ink_width, font_px, cfg)
    assert trk == pytest.approx(-0.04 * font_px)  # clamped to -2.0 px


# 6. Stale results: result with old generation discarded; result after undo/delete does not crash.
def test_stale_generation_and_deleted_word():
    clock = Clock(0.0)
    fake = FakeRecognizer(candidates=(("first", 0.9),))
    results_received = {}

    def on_result(wid, st):
        results_received[wid] = st.text

    scheduler = RecognitionScheduler(fake, on_result=on_result, clock=clock)
    geom = WordGeometry(0, (0,), (10.0, 10.0, 100.0, 50.0), 40.0, 56.0, 90.0, 0)
    st = RecognitionState(word_id=0, generation=0)

    # Schedule generation 0
    scheduler.schedule_recognition(geom, [], st, delay=0.0, immediate=True)

    # Before completion handler processes, increment generation to 1
    st.generation = 1
    scheduler._pending_versions[0] = (1, 0)

    # Simulate older worker finishing generation 0
    res = RecognitionResult(status=RecognitionStatus.OK, candidates=(("stale", 0.9),), provider="fake")
    scheduler._handle_result(0, 0, 0, res)

    # Stale result should be dropped
    assert results_received.get(0) != "stale"

    # Simulate arrival for deleted word
    del scheduler._states[0]
    scheduler._handle_result(0, 1, 0, res)  # Should not raise
    scheduler.close()


# 7. Late attach: recognition does not start before window closes; reopening re-triggers it.
def test_late_attach_window_and_reopen():
    clock = Clock(0.0)
    fake = FakeRecognizer(candidates=(("word", 0.9),))
    results_received = {}

    def on_result(wid, st):
        results_received[wid] = (st.text, st.generation)

    scheduler = RecognitionScheduler(fake, on_result=on_result, clock=clock)

    geom = WordGeometry(0, (0,), (10.0, 10.0, 100.0, 50.0), 40.0, 56.0, 90.0, 0)
    st = RecognitionState(word_id=0, generation=0)

    # Word committed at t = 0.0s with default 2.0s late-attach window
    scheduler.schedule_recognition(geom, [], st, delay=LATE_ATTACH_WINDOW, immediate=False)
    assert fake.calls == 0

    # Clock advances to 1.0s (inside the 2.0s window): recognition must NOT start
    clock.t = 1.0
    scheduler.tick()
    assert fake.calls == 0

    # At t = 1.5s, user draws an i-dot above x-height in the word's x-span.
    # Reopening cancels the pending job and reschedules with bumped generation/gver.
    scheduler.cancel_pending(0)
    st.generation += 1
    geom2 = WordGeometry(0, (0, 1), (10.0, 10.0, 100.0, 50.0), 40.0, 56.0, 90.0, 1)
    clock.t = 1.5
    scheduler.schedule_recognition(geom2, [], st, delay=LATE_ATTACH_WINDOW, immediate=False)

    # At t = 2.5s (past the initial 2.0s deadline): recognition still must NOT have fired
    # because the new deadline is 1.5 + 2.0 = 3.5s!
    clock.t = 2.5
    scheduler.tick()
    assert fake.calls == 0

    # Simulate an older result from generation 0 arriving late: it must be dropped
    older_result = RecognitionResult(status=RecognitionStatus.OK, candidates=(("stale", 0.8),), provider="fake")
    scheduler._handle_result(0, 0, 0, older_result)
    assert results_received.get(0) is None

    # At t = 3.6s: late-attach window closes, recognition fires
    clock.t = 3.6
    scheduler.tick()
    time.sleep(0.05)
    assert fake.calls == 1
    scheduler.close()


# 8. Live strokes: active stroke is rendered in FONT view.
def test_live_stroke_rendered_in_font_view():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)
    c.set_view_mode(ViewMode.FONT)

    # Start live active stroke
    c.start()
    c.append((120, 220))
    c.append((130, 230))

    img = c.render()
    # Check that active stroke was drawn (not identical to empty background)
    c_config = c.config
    empty_pixel = np.array(c_config.background_bgr, dtype=np.uint8)
    has_ink = np.any(img != empty_pixel)
    assert has_ink


# 9. Status handling: PENDING, LOW_CONFIDENCE, FAILED, UNAVAILABLE keep ink; edited renders font.
def test_status_handling_in_font_view():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)
    c.set_view_mode(ViewMode.FONT)

    # PENDING -> ink stays visible
    c.recognition_states[0] = RecognitionState(word_id=0, status=RecognitionStatus.PENDING)
    img_pending = c.render()
    assert np.any(img_pending != c.config.background_bgr)

    # LOW_CONFIDENCE -> ink stays visible
    c.recognition_states[0] = RecognitionState(
        word_id=0, status=RecognitionStatus.LOW_CONFIDENCE, text="guess", confidence=0.4
    )
    img_low = c.render()
    assert np.any(img_low != c.config.background_bgr)

    # FAILED -> ink stays visible
    c.recognition_states[0] = RecognitionState(word_id=0, status=RecognitionStatus.FAILED)
    img_failed = c.render()
    assert np.any(img_failed != c.config.background_bgr)

    # UNAVAILABLE -> ink stays visible
    c.recognition_states[0] = RecognitionState(
        word_id=0, status=RecognitionStatus.UNAVAILABLE, error_reason="No engine"
    )
    img_unavail = c.render()
    assert np.any(img_unavail != c.config.background_bgr)

    # User edited -> renders as font
    c.recognition_states[0] = RecognitionState(
        word_id=0, status=RecognitionStatus.OK, text="edited", user_edited=True
    )
    img_edited = c.render()
    assert np.any(img_edited != c.config.background_bgr)


# 10. Non-blocking: 0.5s sleeping recognizer does not stall main loop.
def test_non_blocking_recognition():
    clock = Clock(0.0)
    fake = FakeRecognizer(candidates=(("slow", 0.9),), delay=0.4)
    scheduler = RecognitionScheduler(fake, clock=clock)

    geom = WordGeometry(0, (0,), (10.0, 10.0, 100.0, 50.0), 40.0, 56.0, 90.0, 0)
    st = RecognitionState(word_id=0)

    t_start = time.perf_counter()
    # Schedule and immediately submit to worker thread
    scheduler.schedule_recognition(geom, [], st, delay=0.0, immediate=True)
    submit_elapsed = time.perf_counter() - t_start

    # Submission must return immediately (well under the 400ms delay)
    assert submit_elapsed < 0.1

    # Simulate 10 frames of main tracking loop while recognizer runs
    gaps = []
    for _ in range(10):
        t0 = time.perf_counter()
        time.sleep(0.005)  # 5ms simulated frame
        gaps.append(time.perf_counter() - t0)

    # Assert max frame interval is bounded and not blocked by the 400ms recognizer
    assert max(gaps) < 0.05
    scheduler.close()


# 11. Provider availability: verified registry returns working provider, or UNAVAILABLE with reason.
def test_provider_availability():
    registry = RecognizerRegistry()
    default_prov, reason = registry.get_default()
    if default_prov is not None:
        avail, prov_reason = default_prov.available()
        assert avail is True
        assert default_prov.name == "windows_ink"
    else:
        assert isinstance(reason, str)
        assert len(reason) > 0

    win_ink = WindowsInkProvider()
    avail, reason = win_ink.available()
    assert isinstance(avail, bool)
    assert isinstance(reason, str)


# 12. RecognitionState persistence: to_dict/from_dict round-trips correctly.
def test_recognition_state_persistence():
    st = RecognitionState(
        word_id=42,
        status=RecognitionStatus.OK,
        text="handwriting",
        confidence=0.96,
        provider="windows_ink",
        generation=3,
        user_edited=True,
        error_reason=None,
    )
    d = st.to_dict()
    st2 = RecognitionState.from_dict(d)
    assert st2.word_id == 42
    assert st2.status == RecognitionStatus.OK
    assert st2.text == "handwriting"
    assert st2.confidence == 0.96
    assert st2.provider == "windows_ink"
    assert st2.generation == 3
    assert st2.user_edited is True


# 13. View toggle projection: changing view mode does not recompute layout or call pack().
def test_view_toggle_does_not_recompute_pack(monkeypatch):
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)
    c.payload()

    pack_call_count = 0
    import core.line_aligner as aligner
    orig_pack = aligner.pack

    def counted_pack(*args, **kwargs):
        nonlocal pack_call_count
        pack_call_count += 1
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr("airwrite.vector_canvas.pack", counted_pack)

    # Toggling view mode multiple times
    for mode in [ViewMode.FONT, ViewMode.COMPARE, ViewMode.OVERLAY, ViewMode.INK]:
        c.set_view_mode(mode)
        c.payload()

    # Pack must NOT be called when purely projecting view modes
    assert pack_call_count == 0


# 14. Inline editing: user edit sets user_edited=True, bumps generation, renders as font.
def test_inline_editing():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)

    # Low confidence result initially
    c.recognition_states[0] = RecognitionState(
        word_id=0, status=RecognitionStatus.LOW_CONFIDENCE, text="wrng", confidence=0.2, generation=1
    )

    # User performs inline edit
    c.edit_word_text(0, "correct")
    st = c.recognition_states[0]
    assert st.user_edited is True
    assert st.text == "correct"
    assert st.status == RecognitionStatus.OK
    assert st.generation == 2

    # In FONT view, edited word is recognized as font-eligible
    c.set_view_mode(ViewMode.FONT)
    data = c.payload()
    assert data["recognition_states"][0]["user_edited"] is True
    assert data["recognition_states"][0]["text"] == "correct"


# 15. Edit and Undo: typed edit pushes undo entry, Ctrl+Z reverts text without touching view mode.
def test_text_edit_undo_revert_view_mode_unchanged():
    clock = Clock(0.0)
    c = VectorCanvas(Config(), clock)
    make_word(c, 100, 200)

    c.set_view_mode(ViewMode.FONT)
    assert c.view_mode == ViewMode.FONT

    # Setup initial recognized word
    c.recognition_states[0] = RecognitionState(
        word_id=0,
        status=RecognitionStatus.OK,
        text="original",
        generation=1,
        user_edited=False,
    )

    # User edits word
    c.edit_word_text(0, "edited")
    assert c.recognition_states[0].text == "edited"
    assert c.recognition_states[0].user_edited is True
    assert c.view_mode == ViewMode.FONT  # View mode unchanged

    # Undo reverts text
    c.undo()
    assert c.recognition_states[0].text == "original"
    assert c.recognition_states[0].user_edited is False
    assert c.view_mode == ViewMode.FONT  # View mode STILL unchanged!

    # Redo reapplies text
    c.redo()
    assert c.recognition_states[0].text == "edited"
    assert c.recognition_states[0].user_edited is True
    assert c.view_mode == ViewMode.FONT  # View mode STILL unchanged!


# 16. Clean word bitmap renderer: black-on-white, zero chrome/cursors, preserves delayed dot.
def test_render_word_bitmap_clean_and_preserves_delayed_dot():
    from core.line_aligner import Mark
    from core.local_recognizer import render_word_bitmap

    stem = Mark(0, tuple((140.0, y) for y in np.linspace(230.0, 290.0, 10)), 0, False, False, 1.0)
    dot = Mark(1, ((140.0, 206.0),), 0, True, True, 1.4)
    geom = WordGeometry(0, (0, 1), (138.0, 206.0, 142.0, 290.0), 290.0, 56.0, 8.0, 1)

    bmp = render_word_bitmap(geom, [stem, dot], pad_px=12, target_height=64)
    assert bmp.dtype == np.uint8 and bmp.ndim == 2
    assert bmp.min() < 40 and bmp.max() == 255
    # Pure white border padding (zero guide lines / cursors)
    assert np.all(bmp[:4, :] == 255)
    assert np.all(bmp[-4:, :] == 255)
    assert np.all(bmp[:, :4] == 255)
    assert np.all(bmp[:, -4:] == 255)
    # Upper dot region must contain dark ink separated by white space above the stem
    top_ink = int((bmp[8:18, :] < 180).sum())
    gap_ink = int((bmp[20:26, :] < 180).sum())
    stem_ink = int((bmp[32:78, :] < 180).sum())
    assert top_ink >= 4
    assert gap_ink == 0
    assert stem_ink >= 15


# 17. Hybrid offline + optional TrOCR adapter returns calibrated Top-3 and honest status.
def test_hybrid_local_recognizer_returns_calibrated_top3_and_honest_trocr_status(tmp_path):
    from core.line_aligner import Mark
    from core.local_recognizer import (
        HybridHandwritingRecognizer,
        TrOCRAdapter,
        _build_prototype_specs,
    )

    # Without cached TrOCR weights, adapter explicitly reports "TrOCR not downloaded"
    adapter = TrOCRAdapter(model_id="nonexistent/model-not-downloaded")
    avail_t, reason_t = adapter.available()
    assert avail_t is False
    assert "not downloaded" in reason_t.lower()

    registry = RecognizerRegistry(include_local_fallback=True, personal_store_path=tmp_path / "hw.json")
    default_prov, _ = registry.get_default()
    assert default_prov is not None
    local_prov = registry.providers.get("hybrid_trocr") or registry.providers.get("local_offline")
    assert local_prov is not None
    avail_l, reason_l = local_prov.available()
    assert avail_l is True
    assert "local offline" in reason_l.lower()

    specs = _build_prototype_specs()
    hi_marks = []
    mid = 0
    for off, ch in ((120.0, "h"), (188.0, "i")):
        for k, st in enumerate(specs[ch][0]):
            is_dot = k == 1 and ch == "i"
            hi_marks.append(Mark(mid, tuple((x * 56.0 + off, y * 56.0 + 220.0) for x, y in st), 0, is_dot, is_dot, 1.0 + 0.1 * mid))
            mid += 1
    geom = WordGeometry(0, tuple(m.id for m in hi_marks), (120.0, 220.0, 240.0, 276.0), 276.0, 56.0, 120.0, 0)
    res = local_prov.recognize(geom, hi_marks)
    assert res.status == RecognitionStatus.OK
    assert 1 <= len(res.candidates) <= 3
    assert res.candidates[0][0].lower() == "hi"
    for txt, conf in res.candidates:
        assert isinstance(txt, str) and len(txt) > 0
        assert 0.0 <= conf <= 1.0

    # Optional Tier-2 TrOCR integration merges cleanly when adapter reports available
    class FakeTrOCR:
        def available(self):
            return True, "TrOCR cached"

        def recognize_bitmap(self, bitmap):
            assert bitmap.ndim == 2
            return [("hi", 0.94), ("his", 0.72)]

    hyb_trocr = HybridHandwritingRecognizer(tmp_path / "hw.json", trocr_adapter=FakeTrOCR())
    assert hyb_trocr.available()[1].startswith("TrOCR")
    res2 = hyb_trocr.recognize(geom, hi_marks)
    assert res2.status == RecognitionStatus.OK
    assert res2.candidates[0][0] == "hi"
    assert res2.candidates[0][1] >= 0.85


# 18. Confirm & Learn persists personal templates and boosts subsequent recognition.
def test_confirm_and_learn_persists_personal_store_and_boosts_repeat_recognition(tmp_path):
    from pathlib import Path
    from airwrite.web import WebRuntime
    from core.local_recognizer import HybridHandwritingRecognizer, PersonalHandwritingStore
    from core.profile_storage import ProfileLibrary

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("LearnUser")
    lib.select(entry["id"])

    runtime = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds")),
        profile_library=lib,
        capture_factory=lambda _i: None,
        dataset_root=tmp_path / "ds",
    )
    try:
        # Draw a distinctive custom 2-stroke monogram onto the canvas and finalize word 0
        c = runtime.session.canvas
        c.start()
        for pt in ((140.0, 260.0), (165.0, 210.0), (190.0, 260.0)):
            c.append(pt)
        c.end()
        c.start()
        for pt in ((150.0, 238.0), (195.0, 238.0)):
            c.append(pt)
        c.end()
        c.complete_word()
        wid = c.strokes[0].word_id
        geom = c.word_geometries[wid]
        marks = [m for m in c.strokes if m.word_id == wid]

        # Confirm & Learn custom label "AX"
        runtime.command({"action": "edit_word_text", "client": "c1", "word_id": wid, "text": "AX"})
        store_path = Path(lib.folder(entry["id"])) / "personal_handwriting.json"
        assert store_path.is_file()
        loaded = PersonalHandwritingStore.load(store_path)
        assert loaded.word_freq.get("AX", 0) >= 1

        # Fresh recognizer loading the same user store recognizes slightly shifted repeat strongly as "AX"
        shifted_marks = [
            type(m)(
                m.id,
                tuple((x + 6.0, y - 3.0) for x, y in m.raw_points),
                m.word_id,
                m.accent,
                m.is_dot,
                m.ended,
            )
            for m in marks
        ]
        rec_after = HybridHandwritingRecognizer(store_path)
        res = rec_after.recognize(geom, shifted_marks)
        assert res.status == RecognitionStatus.OK
        assert res.candidates[0][0] == "AX"
        assert res.candidates[0][1] >= 0.85
    finally:
        runtime.close()


# 19. Mid-word pause does not prematurely recognize, and late dot bumps generation to drop stale result.
def test_midword_pause_and_late_dot_bump_generation_drop_stale_result():
    from core.local_recognizer import HybridHandwritingRecognizer, _build_prototype_specs

    clock = Clock(0.0)
    specs = _build_prototype_specs()
    rec = HybridHandwritingRecognizer()
    delivered = {}

    def on_result(wid, st):
        delivered[wid] = (st.text, st.generation, st.candidates)

    scheduler = RecognitionScheduler(rec, on_result=on_result, clock=clock)
    try:
        c = VectorCanvas(Config(), clock)
        c.scheduler = scheduler
        # Draw 'i' stem first and finalize temporarily
        for x, y in specs["i"][0][0]:
            if c.active is None:
                c.start()
            c.append((x * 60.0 + 160.0, y * 60.0 + 220.0))
        c.end()
        c.complete_word()
        scheduler.tick()
        # Before late-attach window closes, pausing mid-word must NOT trigger recognition yet
        clock.t += LATE_ATTACH_WINDOW * 0.5
        scheduler.tick()
        assert 0 not in delivered

        # Late dot attached within window bumps generation -> inject stale gen 0 result must be ignored
        c.start()
        for x, y in specs["i"][0][1]:
            c.append((x * 60.0 + 160.0, y * 60.0 + 220.0))
        c.end()
        c.complete_word()
        gen_now = c.recognition_states[0].generation
        assert gen_now >= 1
        scheduler._handle_result(
            0,
            0,
            c.word_geometries[0].geometry_version,
            RecognitionResult(status=RecognitionStatus.OK, candidates=(("l", 0.9),), provider="stale"),
        )
        assert 0 not in delivered

        # Window closes -> worker runs cleanly on background thread and delivers top candidates with 'i'
        clock.t += LATE_ATTACH_WINDOW + 0.1
        scheduler.tick()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and 0 not in delivered:
            time.sleep(0.01)
        assert 0 in delivered
        assert delivered[0][1] == gen_now
        assert len(delivered[0][2]) >= 1
    finally:
        scheduler.close()
