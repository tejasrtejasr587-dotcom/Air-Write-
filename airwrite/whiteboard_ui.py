"""Native PySide6 whiteboard. Only the GUI thread touches QPainter/QWidgets.

Capture and inference run independently; invalid epochs and a GUI watchdog
prevent the latest-result mailbox from hiding an interruption in tracking.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional
import math
import time
import cv2
from PySide6.QtCore import Qt, QTimer, QPointF, QEvent
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget, QMainWindow, QLabel, QPushButton, QComboBox, QHBoxLayout, QVBoxLayout
from .canvas import Stroke, smooth_path
from .filters import OneEuro2D, map_reach, preview_point
from .pen_controller import PenController, PinchTrigger, State
from .practice_ui import MyPenPanel, GuidedPracticePanel, GuideWidget
from .tracker import TrackingWorker, TrackResult, Reason
from core.calibration import CalibrationWizard, CalibrationStep
from core.profile_storage import ProfileStorage
from core.personalization import PersonalizationEngine, PersonalProfile


class WhiteboardCanvas(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.strokes, self.redo_strokes = [], []
        self.active = None
        self.cursor = None
        self.setMinimumSize(480, 320)
        self.rebuild()

    def blank(self):
        image = QImage(self.config.canvas_width, self.config.canvas_height, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QColor(*reversed(self.config.background_bgr)))
        return image

    def paint_stroke(self, image, points, finished=True):
        if not points:
            return
        stroke = Stroke(tuple(points))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(*reversed(self.config.ink_bgr))
        if stroke.is_dot(self.config):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(*points[0]), self.config.pen_width / 2, self.config.pen_width / 2)
        else:
            painter.setPen(QPen(color, self.config.pen_width, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            samples = smooth_path(points, self.config) if finished else points
            path = QPainterPath(QPointF(*samples[0]))
            for point in samples[1:]:
                path.lineTo(QPointF(*point))
            painter.drawPath(path)
        painter.end()

    def rebuild(self):
        self.committed = self.blank()
        for stroke in self.strokes:
            self.paint_stroke(self.committed, stroke.points)
        self.live = self.committed.copy()
        self.update()

    def start(self):
        self.end()
        self.active = []
        self.live = self.committed.copy()

    def append(self, point):
        point = tuple(map(float, point))
        self.active.append(point)
        # Paint only the newest segment: live rendering cost does not grow with
        # stroke history. The finished stroke replaces this raster on release.
        if len(self.active) == 1:
            self.paint_stroke(self.live, [point], False)
        else:
            painter = QPainter(self.live)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(*reversed(self.config.ink_bgr)), self.config.pen_width,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(*self.active[-2]), QPointF(*point))
            painter.end()
        self.update()

    def end(self):
        if self.active:
            stroke = Stroke(tuple(self.active))
            self.strokes.append(stroke)
            self.redo_strokes.clear()
            self.paint_stroke(self.committed, stroke.points)
        self.active = None
        self.live = self.committed.copy()
        self.update()

    def undo(self):
        self.end()
        if self.strokes:
            self.redo_strokes.append(self.strokes.pop())
            self.rebuild()

    def redo(self):
        if self.redo_strokes:
            self.strokes.append(self.redo_strokes.pop())
            self.rebuild()

    def clear(self):
        self.active = None
        self.strokes.clear()
        self.redo_strokes.clear()
        self.rebuild()

    def save(self, path):
        self.end()
        if not self.committed.save(str(path), "PNG"):
            raise OSError(f"Cannot save {path}")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("white"))
        painter.drawImage(self.rect(), self.live)
        if self.cursor is not None:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#73a6ba"), 1))
            x, y = self.cursor
            painter.drawEllipse(QPointF(x * self.width() / self.config.canvas_width,
                                       y * self.height() / self.config.canvas_height), 6, 6)
        painter.end()


class WhiteboardWindow(QMainWindow):
    def __init__(self, config, worker=None, start_worker=True):
        super().__init__()
        self.config = config
        self.worker = worker or TrackingWorker(config)
        self.pen, self.pinch = PenController(config), PinchTrigger(config)
        self.filter = OneEuro2D(config)
        self.canvas = WhiteboardCanvas(config)
        self.space_held = False
        self.last_epoch = 0
        self.last_capture = time.monotonic()
        self.last_result = None
        self.calibrating = False
        self.wizard = None
        self.record = None
        self.profile_storage = ProfileStorage()
        self.profile = self.profile_storage.load()
        self.engine = PersonalizationEngine(self.profile)
        self.current_exercise: Optional[Exercise] = None
        self.guide_widget: Optional[GuideWidget] = None
        self.setWindowTitle("Airwrite — native whiteboard")
        self.resize(1280, 800)
        self.hud = QLabel("Waiting for camera — release the trigger before writing")
        self.preview = QLabel("Camera starting…")
        self.preview.setFixedSize(config.preview_width, round(config.preview_width * 3 / 4))
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.installEventFilter(self)
        self.finger = QComboBox()
        self.finger.addItems(list(config.fingers))
        self.finger.setCurrentText(config.pen_finger)
        self.trigger = QComboBox()
        self.trigger.addItems(["pinch", "space"])
        self.trigger.setCurrentText(config.trigger_mode)
        self.finger.currentTextChanged.connect(lambda value: self.setting("pen_finger", value))
        self.trigger.currentTextChanged.connect(lambda value: self.setting("trigger_mode", value))
        toolbar = QHBoxLayout()
        for label, action in [("Pause / Resume", self.pause_toggle), ("Undo", lambda: self.edit("undo")),
                              ("Redo", lambda: self.edit("redo")), ("Clear", lambda: self.edit("clear")),
                              ("Save PNG", lambda: self.edit("save")), ("Calibrate", self.calibrate)]:
            button = QPushButton(label)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(action)
            toolbar.addWidget(button)
        toolbar.addWidget(self.finger)
        toolbar.addWidget(self.trigger)
        self.guide_widget = GuideWidget(config)
        self.guide_widget.setMinimumSize(400, 300)
        body = QHBoxLayout()
        body.addWidget(self.canvas, 1)
        body.addWidget(self.guide_widget, 1)
        body.addWidget(self.preview)
        main = QHBoxLayout()
        main.addLayout(body, 1)
        self.pen_panel = MyPenPanel(config, self.profile, self.engine)
        self.pen_panel.on_settings_changed = self._on_pen_settings_changed
        main.addWidget(self.pen_panel)
        self.practice_panel = GuidedPracticePanel(config, self.profile, self.engine)
        self.practice_panel.set_guide_widget(self.guide_widget)
        self.practice_panel.on_exercise_complete = self._on_exercise_event
        self.practice_panel.on_settings_changed = self._on_pen_settings_changed
        main.addWidget(self.practice_panel)
        layout = QVBoxLayout()
        layout.addLayout(toolbar)
        layout.addLayout(main, 1)
        self.calibration_status = QLabel()
        self.calibration_status.setWordWrap(True)
        self.calibration_next = QPushButton("Finish trace")
        self.calibration_next.clicked.connect(self.advance_calibration)
        self.calibration_cancel = QPushButton("Cancel calibration")
        self.calibration_cancel.clicked.connect(self.cancel_calibration)
        layout.addWidget(self.calibration_status)
        layout.addWidget(self.calibration_next)
        layout.addWidget(self.calibration_cancel)
        for widget in (self.calibration_status, self.calibration_next, self.calibration_cancel):
            widget.hide()
        layout.addWidget(self.hud)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(config.ui_poll_ms)
        QApplication.instance().installEventFilter(self)
        if start_worker:
            self.worker.start()

    def apply(self, event):
        if event.end:
            self.canvas.end()
        if event.reset_filter:
            self.filter.reset()
        if event.start:
            self.canvas.start()

    def interrupt(self):
        paused = self.pen.state == State.PAUSED
        self.apply(self.pen.pause())
        if not paused:
            self.apply(self.pen.resume())

    def setting(self, name, value):
        self.interrupt()
        setattr(self.config, name, value)
        self.worker.configure(self.config)
        if self.calibrating:
            self.calibrate()  # changing tip invalidates its previous RMS measurement
        if hasattr(self, "pen_panel") and self.pen_panel.on_settings_changed:
            self.pen_panel.on_settings_changed()

    def _on_pen_settings_changed(self):
        """Called when My Pen panel changes settings. Apply between strokes."""
        self.interrupt()

    def _on_exercise_event(self, event: str, exercise: Exercise | None):
        """Called by GuidedPracticePanel on exercise lifecycle events."""
        if event == "started":
            self.current_exercise = exercise
            self.status.setText(f"Started: {exercise.target.name}. Draw the target now.")
        elif event == "next":
            self._next_exercise(exercise)
        elif event == "retry":
            self._retry_exercise(exercise)

    def _next_exercise(self, exercise: Exercise | None) -> None:
        if not exercise:
            idx = self.practice_panel.exercise_combo.currentIndex() + 1
            if idx < self.practice_panel.exercise_combo.count():
                self.practice_panel.exercise_combo.setCurrentIndex(idx)
            self._update_guide_from_selection()
        else:
            self.practice_panel._advance_combo()

    def _retry_exercise(self, exercise: Exercise | None) -> None:
        if exercise:
            exercise.start()

    def _update_guide_from_selection(self) -> None:
        eid = self.practice_panel.exercise_combo.currentData()
        self.practice_panel._update_guide()

    def consume(self, result, epoch=0):
        if epoch != self.last_epoch:
            for _ in range(max(1, epoch - self.last_epoch)):
                self.apply(self.pen.update(False, self.space_held))
            self.last_epoch = epoch
        self.last_capture, self.last_result = result.timestamp, result
        if self.calibrating:
            if epoch != getattr(self, "calibration_epoch", epoch):
                self.wizard.update(TrackResult(False, Reason.STALE, None, 0, math.inf, result.timestamp))
            self.calibration_epoch = epoch
            self.wizard.update(result)
            self.update_calibration_controls()
        if self.record:
            point = map_reach(result.point_xy, self.config) if result.valid else ("", "")
            self.record.writerow([result.timestamp, *point, int(result.valid), "", ""])
        if self.pen.state == State.PAUSED:
            return
        trigger = (self.space_held if self.config.trigger_mode == "space" else
                   self.pinch.update(result.pinch_ratio) if result.valid else self.pinch.active)
        event = self.pen.update(result.valid, trigger)
        self.apply(event)
        self.canvas.cursor = map_reach(result.point_xy, self.config) if result.valid else None
        if event.append:
            self.canvas.cursor = self.filter.update(self.canvas.cursor, result.timestamp)
            self.canvas.append(self.canvas.cursor)
        self.canvas.update()

    def tick(self):
        packet = self.worker.take()
        now = time.monotonic()
        if packet:
            result, frame, fps, epoch = packet
            if (now - result.timestamp) * 1000 > self.config.stale_ms:
                result = TrackResult(False, Reason.STALE, None, 0, math.inf, result.timestamp)
            self.consume(result, epoch)
            if frame is not None:
                image = frame
                image = cv2.resize(image, (self.preview.width(), self.preview.height()))
                x0, y0, x1, y1 = (self.config.calibration_guide if self.calibrating and self.wizard.step in
                                  (CalibrationStep.ACQUIRE, CalibrationStep.HOLD) else self.config.reach_box)
                a, b = preview_point((x0, y0), self.config.mirror), preview_point((x1, y1), self.config.mirror)
                cv2.rectangle(image, (round(a[0]*image.shape[1]), round(a[1]*image.shape[0])),
                              (round(b[0]*image.shape[1]), round(b[1]*image.shape[0])), (70,180,80), 1)
                qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_BGR888).copy()
                self.preview.setPixmap(QPixmap.fromImage(qimage))
            self.hud.setText(f"{self.pen.state.value} | {result.reason.value} | {fps:.1f} FPS | "
                             f"age {(now-result.timestamp)*1000:.0f} ms | {self.config.pen_finger} | {self.config.trigger_mode}")
        elif (now - self.last_capture) * 1000 > self.config.stale_ms:
            self.consume(TrackResult(False, Reason.STALE, None, 0, math.inf, self.last_capture), self.last_epoch)
            self.hud.setText(self.worker.error or f"{self.pen.state.value} | STALE — waiting for fresh camera frames")

    def pause_toggle(self):
        if self.calibrating:
            return
        self.apply(self.pen.resume() if self.pen.state == State.PAUSED else self.pen.pause())
        self.canvas.cursor = None

    def edit(self, action):
        self.interrupt()
        try:
            if action == "save":
                self.canvas.save(self.config.output)
                self.hud.setText(f"Saved {self.config.output}")
            else:
                getattr(self.canvas, action)()
        except OSError as exc:
            self.hud.setText(str(exc))

    def calibrate(self):
        self.apply(self.pen.pause())
        self.canvas.cursor = None
        self.space_held = False
        self.calibrating = True
        self.wizard = CalibrationWizard(self.config)
        self.calibration_epoch = self.last_epoch
        self.trigger.setEnabled(False)
        self.update_calibration_controls()

    def update_calibration_controls(self):
        self.calibration_status.setText(self.wizard.message)
        self.calibration_next.setText("Save setup" if self.wizard.step == CalibrationStep.SAVE else "Finish trace")
        self.calibration_next.setEnabled(self.wizard.step in (CalibrationStep.REACH, CalibrationStep.SAVE))
        for widget in (self.calibration_status, self.calibration_next, self.calibration_cancel):
            widget.show()

    def advance_calibration(self):
        try:
            if self.wizard.step == CalibrationStep.REACH:
                self.wizard.finish_trace()
                self.update_calibration_controls()
            elif self.wizard.step == CalibrationStep.SAVE:
                tuned = self.wizard.save()
                self.config.reach_box, self.config.min_cutoff = tuned.reach_box, tuned.min_cutoff
                self.filter.reset()
                self.worker.configure(self.config)
                self.cancel_calibration()
                self.hud.setText(self.wizard.message)
        except (ValueError, OSError) as exc:
            self.calibration_status.setText(str(exc))

    def cancel_calibration(self):
        self.calibrating = False
        self.trigger.setEnabled(True)
        for widget in (self.calibration_status, self.calibration_next, self.calibration_cancel):
            widget.hide()
        self.apply(self.pen.resume())

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.ApplicationDeactivate:
            self.space_held = False
            self.apply(self.pen.pause())
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and self.isActiveWindow():
            if event.key() == Qt.Key.Key_Space:
                if not event.isAutoRepeat():
                    self.space_held = kind == QEvent.Type.KeyPress
                    if not self.space_held and self.config.trigger_mode == "space" and self.pen.state == State.WRITING:
                        self.apply(self.pen.update(True, False))
                return True
            if kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
                key, mods = event.key(), event.modifiers()
                if key == Qt.Key.Key_Escape and self.calibrating:
                    self.cancel_calibration()
                    return True
                if key == Qt.Key.Key_P:
                    self.pause_toggle()
                elif key == Qt.Key.Key_C:
                    self.calibrate() if mods & Qt.KeyboardModifier.ShiftModifier else self.edit("clear")
                elif key == Qt.Key.Key_S:
                    self.edit("save")
                elif mods & Qt.KeyboardModifier.ControlModifier and key in (Qt.Key.Key_Z, Qt.Key.Key_Y):
                    self.edit("undo" if key == Qt.Key.Key_Z else "redo")
                else:
                    return super().eventFilter(obj, event)
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        self.timer.stop()
        self.apply(self.pen.pause())
        QApplication.instance().removeEventFilter(self)
        self.worker.close()
        event.accept()


def run_native(config, record_path=None):
    app = QApplication.instance() or QApplication([])
    window = WhiteboardWindow(config)
    window.show()
    if record_path:
        import csv
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("w", newline="", encoding="utf-8") as file:
            window.record = csv.writer(file)
            window.record.writerow(["t", "x", "y", "valid", "target_x", "target_y"])
            return app.exec()
    return app.exec()
