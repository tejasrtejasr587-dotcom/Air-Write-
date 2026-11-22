"""Guided practice UI: My Pen panel and SYMBOLS → LETTERS → WORDS → SENTENCES → FREE WRITING.

Camera-free where possible; integrates with the native Qt window. Reuses the
existing PenController, OneEuro filter and tracking worker - no second state
machine.
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QPainterPath
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                               QComboBox, QDoubleSpinBox, QCheckBox, QGroupBox, QFrame,
                               QSlider, QScrollArea, QSizePolicy)

from airwrite.config import Config
from airwrite.filters import map_reach
from airwrite.pen_controller import State
from core.personalization import (PersonalProfile, PersonalizationEngine, TuningCandidate,
                                  EvaluationResult, MovementSummary)
from core.practice_curriculum import (Stage, Exercise, ExerciseStatus, StrokeGuide,
                                      SYMBOL_EXERCISES, LETTER_EXERCISES, WORD_EXERCISES,
                                      SENTENCE_EXERCISES, ALL_LETTERS)
from core.stroke_metrics import measure_session


class Preset(str, Enum):
    STABLE = "Stable"
    BALANCED = "Balanced"
    RESPONSIVE = "Responsive"
    MY_PROFILE = "My learned profile"

    @classmethod
    def values(cls) -> list[str]:
        return [cls.STABLE, cls.BALANCED, cls.RESPONSIVE, cls.MY_PROFILE]

    def apply_to(self, config: Config, profile: Optional[PersonalProfile] = None) -> None:
        if self == Preset.STABLE:
            config.min_cutoff = 1.5; config.beta = 0.05; config.d_cutoff = 1.5
            config.gain_x = 1.0; config.gain_y = 1.0; config.linked_gain = True
        elif self == Preset.BALANCED:
            config.min_cutoff = 1.0; config.beta = 0.02; config.d_cutoff = 1.0
            config.gain_x = 1.0; config.gain_y = 1.0; config.linked_gain = True
        elif self == Preset.RESPONSIVE:
            config.min_cutoff = 0.6; config.beta = 0.01; config.d_cutoff = 0.6
            config.gain_x = 1.0; config.gain_y = 1.0; config.linked_gain = True
        elif self == Preset.MY_PROFILE and profile is not None:
            config.min_cutoff = profile.min_cutoff; config.beta = profile.beta
            config.d_cutoff = profile.d_cutoff
            config.gain_x = profile.gain_x; config.gain_y = profile.gain_y
            config.linked_gain = profile.linked_gain


class MyPenPanel(QGroupBox):
    """My Pen controls: sensitivity, stabilization, response, writing area,
    appearance, practice pace, presets. All changes affect behavior immediately
    and are applied between strokes (interrupts active stroke)."""

    def __init__(self, config: Config, profile: PersonalProfile,
                 engine: PersonalizationEngine, parent=None):
        super().__init__("My Pen", parent)
        self.config = config
        self.profile = profile
        self.engine = engine
        self.on_settings_changed = None
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._build_ui()
        self._sync_from_config()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.preset = QComboBox()
        self.preset.addItems(Preset.values())
        self.preset.currentTextChanged.connect(self._on_preset)
        preset_row.addWidget(self.preset)
        preset_row.addStretch()
        layout.addLayout(preset_row)

        sens = QGroupBox("Movement sensitivity"); sens_layout = QVBoxLayout(sens)
        self.linked_cb = QCheckBox("Link X and Y sensitivity (smaller hand move = more canvas distance)")
        self.linked_cb.setChecked(self.config.linked_gain)
        self.linked_cb.stateChanged.connect(self._on_linked)
        sens_layout.addWidget(self.linked_cb)
        self.gain_x_sb = self._gain_spin("Horizontal sensitivity", self.config.gain_x,
                                         lambda v: self._set_gain("x", v))
        self.gain_y_sb = self._gain_spin("Vertical sensitivity", self.config.gain_y,
                                         lambda v: self._set_gain("y", v))
        sens_layout.addWidget(self.gain_x_sb)
        sens_layout.addWidget(self.gain_y_sb)
        self.gain_hint = QLabel("Higher sensitivity: smaller hand movement covers more canvas.")
        self.gain_hint.setWordWrap(True); self.gain_hint.setStyleSheet("color:#666; font-size:12px;")
        sens_layout.addWidget(self.gain_hint)
        layout.addWidget(sens)

        stab = QGroupBox("Slow-movement stabilization"); stab_layout = QVBoxLayout(stab)
        self.min_cutoff_sb = self._spin("Minimum cutoff (Hz)", self.config.min_cutoff,
                                        0.4, 3.0, 0.1,
                                        lambda v: setattr(self.config, "min_cutoff", v),
                                        "Filters small stationary/slow fluctuations more strongly.")
        stab_layout.addWidget(self.min_cutoff_sb)
        layout.addWidget(stab)

        resp = QGroupBox("Fast-movement response"); resp_layout = QVBoxLayout(resp)
        self.beta_sb = self._spin("Speed coefficient beta", self.config.beta,
                                  0.0, 0.10, 0.005,
                                  lambda v: setattr(self.config, "beta", v),
                                  "Higher beta = ink follows faster movement more closely.")
        resp_layout.addWidget(self.beta_sb)
        self.d_cutoff_sb = self._spin("Derivative cutoff (Hz)", self.config.d_cutoff,
                                      0.4, 3.0, 0.1,
                                      lambda v: setattr(self.config, "d_cutoff", v),
                                      "Controls velocity estimation responsiveness.")
        resp_layout.addWidget(self.d_cutoff_sb)
        layout.addWidget(resp)

        area = QGroupBox("Writing area (comfortable reach box)"); area_layout = QVBoxLayout(area)
        self.reach_hint = QLabel("Drag/adjust the green box in the preview. Clipping shows at edges.")
        self.reach_hint.setWordWrap(True); self.reach_hint.setStyleSheet("color:#666; font-size:12px;")
        area_layout.addWidget(self.reach_hint)
        layout.addWidget(area)

        pen = QGroupBox("Pen appearance"); pen_layout = QVBoxLayout(pen)
        self.width_sb = self._spin("Pen width (px)", self.config.pen_width,
                                   1.0, 12.0, 0.5,
                                   lambda v: setattr(self.config, "pen_width", v),
                                   "Ink width on canvas.")
        pen_layout.addWidget(self.width_sb)
        self.cursor_sb = self._spin("Cursor size (px)", self.config.pen_cursor_size,
                                    4.0, 20.0, 1.0,
                                    lambda v: setattr(self.config, "pen_cursor_size", v),
                                    "Visible index-fingertip marker in preview.")
        pen_layout.addWidget(self.cursor_sb)
        layout.addWidget(pen)

        pace = QGroupBox("Practice pace"); pace_layout = QVBoxLayout(pace)
        self.pace_sb = self._spin("Animated guide speed", self.config.practice_pace,
                                  0.25, 3.0, 0.25,
                                  lambda v: setattr(self.config, "practice_pace", v),
                                  "Speed of the demonstration/guide only. Independent of cursor sensitivity.")
        pace_layout.addWidget(self.pace_sb)
        layout.addWidget(pace)

        layout.addStretch()

    def _gain_spin(self, label: str, value: float, callback) -> QDoubleSpinBox:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        sb = QDoubleSpinBox()
        sb.setRange(0.25, 4.0); sb.setSingleStep(0.1); sb.setDecimals(2)
        sb.setValue(value)
        sb.valueChanged.connect(callback)
        row.addWidget(sb)
        self.layout().addLayout(row)
        return sb

    def _spin(self, label: str, value: float, lo: float, hi: float, step: float,
              callback, hint: str) -> QDoubleSpinBox:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi); sb.setSingleStep(step); sb.setDecimals(3)
        sb.setValue(value)
        sb.valueChanged.connect(callback)
        row.addWidget(sb)
        self.layout().addLayout(row)
        hint_lbl = QLabel(hint)
        hint_lbl.setWordWrap(True); hint_lbl.setStyleSheet("color:#666; font-size:12px;")
        self.layout().addWidget(hint_lbl)
        return sb

    def _sync_from_config(self) -> None:
        self.linked_cb.setChecked(self.config.linked_gain)
        self.gain_x_sb.setValue(self.config.gain_x)
        self.gain_y_sb.setValue(self.config.gain_y)
        self.gain_y_sb.setEnabled(not self.config.linked_gain)
        self.min_cutoff_sb.setValue(self.config.min_cutoff)
        self.beta_sb.setValue(self.config.beta)
        self.d_cutoff_sb.setValue(self.config.d_cutoff)
        self.width_sb.setValue(self.config.pen_width)
        self.cursor_sb.setValue(self.config.pen_cursor_size)
        self.pace_sb.setValue(self.config.practice_pace)

    def _on_linked(self, state) -> None:
        self.config.linked_gain = (state == Qt.CheckState.Checked)
        self.gain_y_sb.setEnabled(not self.config.linked_gain)
        if self.config.linked_gain:
            self.config.gain_y = self.config.gain_x
            self.gain_y_sb.setValue(self.config.gain_y)
        self._interrupt_and_apply()

    def _set_gain(self, axis: str, value: float) -> None:
        if axis == "x":
            self.config.gain_x = value
            if self.config.linked_gain:
                self.config.gain_y = value
                self.gain_y_sb.setValue(value)
        else:
            self.config.gain_y = value
        self._interrupt_and_apply()

    def _on_preset(self, text: str) -> None:
        preset = Preset(text)
        preset.apply_to(self.config, self.profile)
        self._sync_from_config()
        self._interrupt_and_apply()

    def _interrupt_and_apply(self) -> None:
        """Changes apply between strokes: end stroke, reset filter, require re-arm."""
        self.config.validate()
        if self.on_settings_changed is not None:
            self.on_settings_changed()


# Minimal training infrastructure
class TrainingSample:
    """Recorded observation: timestamp, raw/filtered coordinates, validity."""
    __slots__ = ["t","x","y","valid","reason","trigger","stroke_id",
                 "target_x","target_y","raw_x","raw_y","filt_x","filt_y"]
    def __init__(self, t=0.0, x=0.0, y=0.0, valid=True, reason="", trigger=False,
                 stroke_id=None, target_x=None, target_y=None,
                 raw_x=None, raw_y=None, filt_x=None, filt_y=None):
        self.t=t; self.x=x; self.y=y; self.valid=valid; self.reason=reason
        self.trigger=trigger; self.stroke_id=stroke_id
        self.target_x=target_x; self.target_y=target_y
        self.raw_x=raw_x if raw_x is not None else x
        self.raw_y=raw_y if raw_y is not None else y
        self.filt_x=filt_x if filt_x is not None else x
        self.filt_y=filt_y if filt_y is not None else y


class TrainingResult:
    """Outcome of a training exercise: samples, metrics, profile candidate."""
    __slots__ = ["exercise_id","stage","samples","sample_count","valid_count",
                 "duration","interrupted","candidate","comparison"]
    def __init__(self, exercise_id="", stage=Stage.SYMBOLS, samples=None,
                 sample_count=0, valid_count=0, duration=0.0, interrupted=False,
                 candidate=None, comparison=None):
        self.exercise_id=exercise_id; self.stage=stage; self.samples=samples or []
        self.sample_count=sample_count; self.valid_count=valid_count
        self.duration=duration; self.interrupted=interrupted
        self.candidate=candidate; self.comparison=comparison


class GuideWidget(QWidget):
    """Draws the single-line stroke guide and a start-point indicator."""
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.guide: Optional[StrokeGuide] = None
        self.ghost_path: list[tuple[float, float]] = []
        self.show_arrows = True
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_guide(self, guide: Optional[StrokeGuide]) -> None:
        self.guide = guide
        self.update()

    def set_ghost(self, points: list[tuple[float, float]]) -> None:
        self.ghost_path = points
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#fafafa"))
        if self.guide is None:
            painter.setPen(QPen(QColor("#cccccc"), 1))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Select an exercise to see the guide")
            return
        pts = self.guide.points
        if len(pts) < 2:
            return
        w, h = self.width(), self.height()
        path = QPainterPath()
        first = True
        for x, y in pts:
            px, py = x * w, y * h
            if first:
                path.moveTo(px, py); first = False
            else:
                path.lineTo(px, py)
        painter.setPen(QPen(QColor("#4a90d9"), 2, Qt.PenStyle.DashLine))
        painter.drawPath(path)
        # Start point marker
        sx, sy = pts[0]
        painter.setPen(QPen(QColor("#285f4e"), 2))
        painter.setBrush(QColor("#285f4e"))
        painter.drawEllipse(QPointF(sx * w, sy * h), 7, 7)
        painter.setPen(QPen(QColor("white"), 1))
        painter.drawEllipse(QPointF(sx * w, sy * h), 4, 4)
        # Ghost path (optional animated guide trace)
        if self.ghost_path and len(self.ghost_path) > 1:
            gpath = QPainterPath(QPointF(self.ghost_path[0][0] * w, self.ghost_path[0][1] * h))
            for x, y in self.ghost_path[1:]:
                gpath.lineTo(x * w, y * h)
            painter.setPen(QPen(QColor("#ff9800"), 1, Qt.PenStyle.DotLine))
            painter.drawPath(gpath)



class GuidedPracticePanel(QFrame):
    def __init__(self, config: Config, profile: PersonalProfile,
                 engine: PersonalizationEngine, parent=None):
        super().__init__(parent)
        self.config = config
        self.profile = profile
        self.engine = engine
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setMinimumWidth(340)
        self.current_exercise: Optional[Exercise] = None
        self.guide_widget: Optional[GuideWidget] = None
        self.on_exercise_complete = None
        self.on_settings_changed = None
        self._build_ui()
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Guided Practice"))
        self.stage_combo = QComboBox()
        self.stage_combo.addItems([s.value.title() for s in Stage])
        self.stage_combo.currentTextChanged.connect(self._on_stage)
        layout.addWidget(self.stage_combo)
        self.exercise_combo = QComboBox()
        self.exercise_combo.currentTextChanged.connect(self._on_exercise_selected)
        layout.addWidget(self.exercise_combo)
        self.exercise_label = QLabel("")
        self.exercise_label.setWordWrap(True)
        self.exercise_label.setStyleSheet("font-weight:600;")
        layout.addWidget(self.exercise_label)
        self.guide_placeholder = QLabel("Guide display area")
        self.guide_placeholder.setMinimumHeight(200)
        self.guide_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.guide_placeholder)
        ctrl = QHBoxLayout()
        self.btn_start = QPushButton("Start")
        self.btn_start.clicked.connect(self._start_exercise)
        self.btn_retry = QPushButton("Retry")
        self.btn_retry.clicked.connect(self._retry)
        self.btn_retry.setEnabled(False)
        self.btn_next = QPushButton("Next")
        self.btn_next.clicked.connect(self._next)
        self.btn_skip = QPushButton("Skip")
        self.btn_skip.clicked.connect(self._skip)
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.clicked.connect(self._pause)
        for b in (self.btn_start, self.btn_retry, self.btn_next, self.btn_skip, self.btn_pause):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            ctrl.addWidget(b)
        layout.addLayout(ctrl)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#666; font-size:12px;")
        layout.addWidget(self.status)
        self.progress = QLabel("")
        layout.addWidget(self.progress)
        prof = QHBoxLayout()
        self.btn_compare = QPushButton("Compare current vs suggested")
        self.btn_compare.clicked.connect(self._compare)
        self.btn_adopt = QPushButton("Use suggested")
        self.btn_adopt.clicked.connect(self._adopt)
        self.btn_adopt.setEnabled(False)
        self.btn_keep = QPushButton("Keep current")
        self.btn_keep.clicked.connect(self._keep)
        self.btn_rollback = QPushButton("Restore previous")
        self.btn_rollback.clicked.connect(self._rollback)
        self.btn_rollback.setEnabled(False)
        for b in (self.btn_compare, self.btn_adopt, self.btn_keep, self.btn_rollback):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            prof.addWidget(b)
        layout.addLayout(prof)
        self.compare_text = QLabel("")
        self.compare_text.setWordWrap(True)
    def set_guide_widget(self, widget: GuideWidget) -> None:
        self.guide_widget = widget
        self._update_guide()

    def _refresh_exercise_list(self) -> None:
        self.exercise_combo.clear()
        stage = Stage(self.stage_combo.currentText().lower())
        if stage == Stage.SYMBOLS:
            items = SYMBOL_EXERCISES
        elif stage == Stage.LETTERS:
            items = [(l, LETTER_EXERCISES[l][0]) for l in ALL_LETTERS if l in LETTER_EXERCISES]
        elif stage == Stage.WORDS:
            items = [(k, v[0]) for k, v in WORD_EXERCISES.items()]
        elif stage == Stage.SENTENCES:
            items = [(k, v[0]) for k, v in SENTENCE_EXERCISES.items()]
        else:
            items = [("free_writing", None)]
        for eid, guide in items:
            self.exercise_combo.addItem(eid.replace("_", " ").title(), eid)
        self._update_exercise_label()

    def _on_stage(self) -> None:
        self._refresh_exercise_list()
        self._clear_exercise()

    def _on_exercise_selected(self) -> None:
        self._clear_exercise()
        self._update_exercise_label()
        self._update_guide()

    def _clear_exercise(self) -> None:
        self.current_exercise = None
        self.btn_retry.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_skip.setEnabled(False)
        self.status.setText("")
        if self.guide_widget:
            self.guide_widget.set_guide(None)

    def _update_exercise_label(self) -> None:
        eid = self.exercise_combo.currentData()
        if not eid:
            self.exercise_label.setText("")
            return
        stage = Stage(self.stage_combo.currentText().lower())
        if stage == Stage.SYMBOLS:
            guide = next((g for i, g in SYMBOL_EXERCISES if i == eid), None)
        elif stage == Stage.LETTERS:
            guide = LETTER_EXERCISES.get(eid, [None])[0] if eid in LETTER_EXERCISES else None
        elif stage == Stage.WORDS:
            guide = WORD_EXERCISES.get(eid, [None])[0] if eid in WORD_EXERCISES else None
        elif stage == Stage.SENTENCES:
            guide = SENTENCE_EXERCISES.get(eid, [None])[0] if eid in SENTENCE_EXERCISES else None
        else:
            guide = None
        if guide:
            self.exercise_label.setText(guide.name)
    def _update_guide(self) -> None:
        eid = self.exercise_combo.currentData()
        if not eid:
            return
        stage = Stage(self.stage_combo.currentText().lower())
        if stage == Stage.SYMBOLS:
            guide = next((g for i, g in SYMBOL_EXERCISES if i == eid), None)
        elif stage == Stage.LETTERS:
            guide = LETTER_EXERCISES.get(eid, [None])[0] if eid in LETTER_EXERCISES else None
        elif stage == Stage.WORDS:
            guide = WORD_EXERCISES.get(eid, [None])[0] if eid in WORD_EXERCISES else None
        elif stage == Stage.SENTENCES:
            guide = SENTENCE_EXERCISES.get(eid, [None])[0] if eid in SENTENCE_EXERCISES else None
        else:
            guide = None
        if self.guide_widget and guide:
            self.guide_widget.set_guide(guide)
            self.btn_start.setEnabled(True)

    def _start_exercise(self) -> None:
        eid = self.exercise_combo.currentData()
        stage = Stage(self.stage_combo.currentText().lower())
        guide = self._current_guide()
        if guide is None:
            return
        self.current_exercise = Exercise(stage=stage, exercise_id=eid, target=guide)
        self.current_exercise.start()
        self.btn_start.setEnabled(False)
        self.btn_retry.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.btn_skip.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self.status.setText(f"Started: {guide.name}. Draw the target now.")
        if self.on_exercise_complete:
            self.on_exercise_complete("started", self.current_exercise)

    def _current_guide(self) -> Optional[StrokeGuide]:
        eid = self.exercise_combo.currentData()
        if not eid:
            return None
        stage = Stage(self.stage_combo.currentText().lower())
        if stage == Stage.SYMBOLS:
            return next((g for i, g in SYMBOL_EXERCISES if i == eid), None)
        elif stage == Stage.LETTERS:
            return LETTER_EXERCISES.get(eid, [None])[0] if eid in LETTER_EXERCISES else None
        elif stage == Stage.WORDS:
            return WORD_EXERCISES.get(eid, [None])[0] if eid in WORD_EXERCISES else None
        elif stage == Stage.SENTENCES:
            return SENTENCE_EXERCISES.get(eid, [None])[0] if eid in SENTENCE_EXERCISES else None
        return None

    def _retry(self) -> None:
        if self.current_exercise:
            self.current_exercise.start()
            self.btn_retry.setEnabled(False)
            self.btn_next.setEnabled(False)
            self.status.setText(f"Retrying: {self.current_exercise.target.name}")

    def _next(self) -> None:
        if self.on_exercise_complete:
            self.on_exercise_complete("next", self.current_exercise)
        self._advance_combo()

    def _skip(self) -> None:
        if self.current_exercise:
            self.current_exercise.finish(interrupted=True)
        self.status.setText("Skipped.")
        self._advance_combo()

    def _pause(self) -> None:
        self.status.setText("Paused.")

    def _advance_combo(self) -> None:
        idx = self.exercise_combo.currentIndex() + 1
        if idx < self.exercise_combo.count():
            self.exercise_combo.setCurrentIndex(idx)
        self.current_exercise = None
        self.btn_start.setEnabled(True)
        self.btn_retry.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.btn_skip.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self._update_guide()

    def _compare(self) -> None:
        if self.current_exercise and self.current_exercise.valid_sample_count() > 0:
            self.engine.record_trial(
                self.current_exercise.exercise_id,
                self.current_exercise.samples,
                "current", purpose="training")
        candidate = self.engine.generate_candidate(self.current_exercise.samples if self.current_exercise else [])
        comparison = self.engine.compare(candidate)
        lines = [
            f"Current: jitter={comparison['current']['stationary_rms_px']:.4f} px, "
            f"rejection={comparison['current']['rejection_rate']:.0%}",
            f"Suggested: jitter={comparison['suggested']['stationary_rms_px']:.4f} px, "
            f"delay={comparison['suggested']['added_delay_ms']:.0f} ms",
            f"Beats current: {comparison['beats_current']}",
        ]
        self.compare_text.setText("\n".join(lines))
        self.btn_adopt.setEnabled(comparison["beats_current"])
        self._last_candidate = candidate

    def _adopt(self) -> None:
        if hasattr(self, "_last_candidate"):
            self.engine.adopt(self._last_candidate)
            self.profile = self.engine.profile
            self.btn_adopt.setEnabled(False)
            self.btn_rollback.setEnabled(True)
            self.status.setText("Adopted suggested settings.")
            if self.on_settings_changed:
                self.on_settings_changed()

    def _keep(self) -> None:
        self.status.setText("Kept current settings.")
        self.btn_adopt.setEnabled(False)

    def _rollback(self) -> None:
        restored = self.engine.rollback()
        if restored:
            self.profile = restored
            self.btn_rollback.setEnabled(False)
            self.status.setText("Restored previous profile.")
            if self.on_settings_changed:
                self.on_settings_changed()
        else:
            self.exercise_label.setText("Free writing — no reference guide")

        self.compare_text.setStyleSheet("color:#4a90d9; font-size:11px;")
        layout.addWidget(self.compare_text)
        layout.addStretch()
        self._refresh_exercise_list()
