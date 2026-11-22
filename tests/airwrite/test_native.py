import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF
from airwrite.config import Config
from airwrite.tracker import TrackingWorker, TrackResult, Reason
from airwrite.whiteboard_ui import WhiteboardCanvas, WhiteboardWindow
from airwrite.pen_controller import State


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeWorker:
    error = None
    def take(self): return None
    def configure(self, config): self.config = config
    def close(self): self.closed = True


def sample(t, active=False, valid=True, x=0.3):
    return TrackResult(valid, Reason.OK if valid else Reason.NO_HAND,
                       (x, 0.4) if valid else None, 0.2, 0.2 if active else 0.5, t)


@pytest.mark.parametrize("mode", ["space", "pinch"])
def test_native_bridge_and_mailbox_epoch(app, mode):
    window = WhiteboardWindow(Config(trigger_mode=mode), FakeWorker(), False)
    window.timer.stop()
    window.consume(sample(0))
    window.space_held = True
    for n in range(1, 6): window.consume(sample(n/30, True))
    assert window.pen.state == State.WRITING
    # Invalid samples were overwritten in the mailbox: epoch must retain loss.
    for n in range(6, 12): window.consume(sample(n/30, True, x=0.7), epoch=5)
    assert window.pen.state == State.HOVER and window.canvas.active is None
    assert len(window.canvas.strokes) == 1
    window.space_held = False
    window.consume(sample(12/30, False, x=0.7), epoch=5)
    window.space_held = True
    for n in range(13, 18): window.consume(sample(n/30, True, x=0.7), epoch=5)
    window.space_held = False
    window.consume(sample(18/30, False, x=0.7), epoch=5)
    assert len(window.canvas.strokes) == 2
    assert window.canvas.strokes[1].points[0][0] > window.canvas.strokes[0].points[-1][0] + 400
    window.close()


def test_qpainter_dots_history_and_export(app, tmp_path):
    canvas = WhiteboardCanvas(Config(canvas_width=100, canvas_height=100))
    for points in [[(20,20)], [(50,50),(51.5,50)], [(10,70),(10,90),(30,90)]]:
        canvas.start()
        for p in points: canvas.append(p)
        canvas.end()
    assert canvas.committed.pixelColor(20,20).red() < 100
    assert canvas.committed.pixelColor(50,50).red() < 100
    assert canvas.committed.pixelColor(10,90).red() < 100
    canvas.undo()
    assert len(canvas.strokes) == 2
    canvas.redo()
    canvas.save(tmp_path/'qt.png')
    assert (tmp_path/'qt.png').is_file()
    canvas.clear()
    assert canvas.committed.pixelColor(20,20).red() == 255


def test_mailbox_retains_invalid_epoch():
    worker = TrackingWorker(Config())
    worker.publish(sample(0, valid=False), None, 30)
    worker.publish(sample(1/30), None, 30)
    result = worker.take()
    assert result[0].valid and result[3] == 1
    assert worker.take() is None


def test_native_runtime_bypasses_legacy_modules(app):
    assert not any(name in sys.modules for name in ('core.action_bus', 'core.safety', 'models.stgcn', 'anatomy.anatomy_mode'))


def test_real_space_handler_ignores_auto_repeat_release(app):
    from PySide6.QtCore import Qt, QEvent
    from PySide6.QtGui import QKeyEvent
    window = WhiteboardWindow(Config(trigger_mode='space'), FakeWorker(), False)
    window.timer.stop()
    window.isActiveWindow = lambda: True
    window.consume(sample(0))
    down = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    repeated_up = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, ' ', True)
    up = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    window.eventFilter(window, down)
    window.consume(sample(1/30, True))
    window.eventFilter(window, repeated_up)
    assert window.space_held and window.pen.state == State.WRITING
    window.eventFilter(window, up)
    assert not window.space_held and window.pen.state == State.HOVER
    assert window.canvas.active is None and len(window.canvas.strokes) == 1
    window.close()


def test_directshow_camera_configuration(monkeypatch):
    import cv2
    from airwrite.tracker import LatestFrameCapture
    opened, settings = [], {}
    class Camera:
        def set(self, key, value): settings[key] = value
    def factory(index, backend):
        opened.append((index, backend))
        return Camera()
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    monkeypatch.setattr(sys, "platform", "win32")
    capture = LatestFrameCapture(2)
    capture.factory(2)
    assert opened == [(2, cv2.CAP_DSHOW)]
    assert settings[cv2.CAP_PROP_FPS] == 30


def test_tip_leaving_frame_invalidates_lock():
    import numpy as np
    from airwrite.tracker import Detection, HandTracker
    config = Config(trigger_mode="space")
    lm = np.full((21, 3), 0.5)
    lm[0, 1], lm[9, 1], lm[8, 0] = 0.6, 0.4, 1.1
    result = HandTracker(config).update([Detection(lm, 0.99, "Right")], 0, 0)
    assert not result.valid and result.reason == Reason.NO_HAND


def test_native_four_step_wizard_applies_tuning(app, tmp_path):
    from core.calibration import CalibrationStep, load_setup
    config = Config(setup_file=str(tmp_path/'my_setup.json'))
    window = WhiteboardWindow(config, FakeWorker(), False)
    window.timer.stop()
    window.calibrate()
    for n in range(61):
        window.consume(TrackResult(True,Reason.OK,(.5+.01*(-1)**n,.5),.2,.5,n/30))
    assert window.wizard.step == CalibrationStep.REACH
    assert window.pen.state == State.PAUSED and not window.canvas.strokes
    for n in range(61,81):
        window.consume(TrackResult(True,Reason.OK,(.2 if n%2 else .8,.2 if n%3 else .8),.2,.5,n/30))
    window.advance_calibration()
    assert window.wizard.step == CalibrationStep.SAVE
    window.advance_calibration()
    assert not window.calibrating and config.min_cutoff == .90
    assert window.filter.x.timestamp is None and window.pen.require_fresh_trigger
    assert load_setup(config).reach_box == config.reach_box
    window.close()


@pytest.mark.parametrize('mode',['pinch','space'])
def test_release_resets_filter_without_appending_tail(app, mode):
    from PySide6.QtCore import Qt,QEvent
    from PySide6.QtGui import QKeyEvent
    window = WhiteboardWindow(Config(trigger_mode=mode), FakeWorker(), False)
    window.timer.stop()
    window.consume(sample(0))
    window.space_held = True
    for n in range(1,6): window.consume(sample(n/30,True))
    last = window.canvas.active[-1]
    if mode == 'pinch':
        window.consume(sample(6/30,False,x=.8))
    else:
        window.isActiveWindow = lambda: True
        event = QKeyEvent(QEvent.Type.KeyRelease,Qt.Key.Key_Space,Qt.KeyboardModifier.NoModifier)
        window.eventFilter(window,event)
    assert window.filter.x.timestamp is None and window.filter.y.timestamp is None
    assert window.canvas.active is None
    assert window.canvas.strokes[-1].points[-1] == last
    window.close()
