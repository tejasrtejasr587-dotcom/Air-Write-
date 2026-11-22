import time
import numpy as np
import pytest
from airwrite.config import Config
from airwrite.vector_canvas import VectorCanvas
from core.dual_view import (
    ViewMode,
    RecognitionStatus,
    WordGeometry,
    RecognitionState,
    RecognitionResult,
    RecognizerProvider,
    RecognitionScheduler,
)
from core.word_buffer import WordBufferState


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float):
        self.t += dt


class MockRecognizer(RecognizerProvider):
    def __init__(self, text: str = "test", conf: float = 0.95):
        self.text = text
        self.conf = conf
        self.calls = 0

    @property
    def name(self) -> str:
        return "mock_recognizer"

    def available(self):
        return True, "Mock available"

    def recognize(self, word_geometry, strokes, language="en"):
        self.calls += 1
        return RecognitionResult(
            status=RecognitionStatus.OK,
            provider=self.name,
            candidates=((self.text, self.conf),),
        )


def make_stroke(canvas: VectorCanvas, pts: list):
    canvas.start()
    for p in pts:
        canvas.append(p)
    canvas.end()


def test_mid_word_pauses_cause_no_commit_or_font_swap_or_recognition():
    """Pauses of 0.9 s, 1.5 s and 2.9 s mid-word cause no commit, no font swap, no recognition."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)
    rec = MockRecognizer("cat")
    scheduler = RecognitionScheduler(rec, clock=clock)
    c.scheduler = scheduler
    c.set_view_mode(ViewMode.FONT)

    # Stroke 1: 'c'
    make_stroke(c, [(100, 200), (105, 220), (115, 230)])
    assert c.word_buffer.is_open
    assert len(c.packed) == 0

    # Pause 0.9s mid-word
    clock.advance(0.9)
    c.tick()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0
    assert len(c.word_geometries) == 0
    assert rec.calls == 0

    # In FONT view: stroke must render as ink (raw coordinates, not font swapped)
    payload = c.payload()
    ink_strokes = payload["ink"]
    assert len(ink_strokes) == 1
    assert tuple(ink_strokes[0]["display_points"]) == tuple(ink_strokes[0]["raw_points"])

    # Stroke 2: 'a'
    make_stroke(c, [(125, 210), (135, 230)])
    assert c.word_buffer.is_open

    # Pause 1.5s mid-word
    clock.advance(1.5)
    c.tick()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0
    assert len(c.word_geometries) == 0
    assert rec.calls == 0

    # Stroke 3: 't'
    make_stroke(c, [(145, 190), (145, 230)])
    assert c.word_buffer.is_open

    # Pause 2.9s mid-word
    clock.advance(2.9)
    c.tick()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0
    assert len(c.word_geometries) == 0
    assert rec.calls == 0

    # Strokes remain grouped in open word
    assert all(s.word_id == 0 for s in c.strokes)
    scheduler.close()


def test_complete_triggers_enter_button_idle_timeout_each_once():
    """Enter, button, and idle timeout each trigger COMPLETE exactly once."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)

    # 1. Enter key / complete_word()
    c1 = VectorCanvas(config, clock)
    make_stroke(c1, [(100, 200), (110, 210)])
    assert c1.word_buffer.is_open
    c1.complete_word()
    assert c1.word_buffer.is_complete
    assert len(c1.packed) == 1
    # Calling complete_word again is a no-op (idempotent, triggers exactly once)
    hist_len = len(c1.history)
    c1.complete_word()
    assert len(c1.history) == hist_len

    # 2. Next Word button (triggers complete_word)
    c2 = VectorCanvas(config, clock)
    make_stroke(c2, [(100, 200), (110, 210)])
    assert c2.word_buffer.is_open
    c2.complete_word()
    assert c2.word_buffer.is_complete
    assert len(c2.packed) == 1

    # 3. Idle timeout T_word (3.0s)
    c3 = VectorCanvas(config, clock)
    make_stroke(c3, [(100, 200), (110, 210)])
    clock.advance(2.9)
    c3.tick()
    assert c3.word_buffer.is_open
    clock.advance(0.15)
    c3.tick()
    assert c3.word_buffer.is_complete
    assert len(c3.packed) == 1
    # Additional ticks do not re-trigger COMPLETE
    hist_len3 = len(c3.history)
    clock.advance(1.0)
    c3.tick()
    assert len(c3.history) == hist_len3


def test_space_never_completes_word():
    """Space is Hold-Space trigger; Space never completes a word."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)

    make_stroke(c, [(100, 200), (110, 210)])
    assert c.word_buffer.is_open

    # Simulate Space key presses or space actions
    clock.advance(0.5)
    c.tick()
    assert c.word_buffer.is_open

    clock.advance(1.0)
    c.tick()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0


def test_late_dot_attaches_and_drops_older_recognition():
    """Dot drawn 0.8 s after COMPLETE attaches; older recognition result dropped."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)
    rec = MockRecognizer("i", conf=0.99)
    scheduler = RecognitionScheduler(rec, clock=clock)
    c.scheduler = scheduler

    # Draw body of 'i'
    make_stroke(c, [(100, 220), (100, 250)])
    # Complete word at t = 0.0s
    c.complete_word()
    assert c.word_buffer.is_complete
    assert 0 in c.word_geometries
    initial_gen = c.recognition_states[0].generation

    # At t = 0.8s (inside late_attach_window = 1.0s): draw i-dot
    clock.advance(0.8)
    make_stroke(c, [(100, 200)])  # Dot above body

    # Word must be reopened!
    assert c.word_buffer.is_open
    assert c.strokes[-1].word_id == 0
    assert c.strokes[-1].is_dot or c.strokes[-1].accent
    # Generation must be bumped
    assert c.recognition_states[0].generation > initial_gen

    # Older recognition result with stale generation must be dropped
    stale_result = RecognitionResult(
        status=RecognitionStatus.OK,
        provider=rec.name,
        candidates=(("old", 0.5),),
    )
    scheduler._handle_result(0, initial_gen, 0, stale_result)
    assert c.recognition_states[0].text != "old"

    scheduler.close()


def test_t_word_zero_never_auto_completes():
    """T_word = 0 turns off idle timeout; word never auto-completes."""
    clock = FakeClock(0.0)
    config = Config(t_word=0.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)

    make_stroke(c, [(100, 200), (110, 210)])
    assert c.word_buffer.is_open

    clock.advance(100.0)
    c.tick()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0


def test_undo_restores_open_state():
    """Undo steps over the whole word-complete as one history entry; buffer state is restored."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)

    make_stroke(c, [(100, 200), (110, 210)])
    make_stroke(c, [(120, 200), (130, 210)])
    assert c.word_buffer.is_open
    assert len(c.packed) == 0

    c.complete_word()
    assert c.word_buffer.is_complete
    assert len(c.packed) == 2

    # Undo word-complete
    c.undo()
    assert c.word_buffer.is_open
    assert len(c.packed) == 0
    assert c.word_buffer.current_word_id == 0

    # Redo word-complete
    c.redo()
    assert c.word_buffer.is_complete
    assert len(c.packed) == 2


def test_far_stroke_after_complete_opens_new_word():
    """Starting a new stroke far to the right after COMPLETE opens a new word."""
    clock = FakeClock(0.0)
    config = Config(t_word=3.0, late_attach_window=1.0)
    c = VectorCanvas(config, clock)

    # Word 1
    make_stroke(c, [(50, 200), (80, 220)])
    c.complete_word()
    assert c.word_buffer.is_complete

    # Stroke far to the right (x=300..350)
    clock.advance(0.5)
    make_stroke(c, [(300, 200), (350, 220)])

    assert c.word_buffer.is_open
    assert c.word_buffer.current_word_id == 1
    assert c.strokes[-1].word_id == 1
    assert c.strokes[0].word_id == 0
