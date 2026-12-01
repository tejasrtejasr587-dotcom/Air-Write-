"""Server-side Calibration State Machine (Single Source of Truth for Phase 2A).

Coordinates camera acquisition watchdogs and wraps legacy `core.calibration.CalibrationWizard`
for hold-still RMS jitter measurement and reach-box validation without rewriting legacy math.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from enum import Enum
import hashlib
import json
import logging
import time
import numpy as np

from core.calibration import CalibrationStep, CalibrationWizard, tuned_config
from core.calibration_errors import ERROR_HINTS, error_payload, extract_error_code

logger = logging.getLogger("airwrite.calibration")


class CalState(str, Enum):
    IDLE = "IDLE"
    STARTING_CAMERA = "STARTING_CAMERA"
    WAITING_FIRST_FRAME = "WAITING_FIRST_FRAME"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ALLOWED_TRANSITIONS: dict[CalState, frozenset[CalState]] = {
    CalState.IDLE: frozenset({CalState.IDLE, CalState.STARTING_CAMERA, CalState.FAILED}),
    CalState.STARTING_CAMERA: frozenset({
        CalState.STARTING_CAMERA,
        CalState.WAITING_FIRST_FRAME,
        CalState.RUNNING,
        CalState.PAUSED,
        CalState.FAILED,
        CalState.IDLE,
    }),
    CalState.WAITING_FIRST_FRAME: frozenset({
        CalState.WAITING_FIRST_FRAME,
        CalState.RUNNING,
        CalState.PAUSED,
        CalState.FAILED,
        CalState.IDLE,
    }),
    CalState.RUNNING: frozenset({
        CalState.RUNNING,
        CalState.PAUSED,
        CalState.COMPLETE,
        CalState.FAILED,
        CalState.IDLE,
        CalState.STARTING_CAMERA,
    }),
    CalState.PAUSED: frozenset({
        CalState.PAUSED,
        CalState.RUNNING,
        CalState.STARTING_CAMERA,
        CalState.FAILED,
        CalState.IDLE,
    }),
    CalState.COMPLETE: frozenset({
        CalState.COMPLETE,
        CalState.RUNNING,
        CalState.STARTING_CAMERA,
        CalState.IDLE,
        CalState.FAILED,
    }),
    CalState.FAILED: frozenset({CalState.FAILED, CalState.STARTING_CAMERA, CalState.IDLE}),
    CalState.CANCELLED: frozenset({CalState.IDLE, CalState.STARTING_CAMERA}),
}


class CalStep(str, Enum):
    ACQUIRE = "ACQUIRE"
    HOLD = "HOLD"
    REACH = "REACH"
    COMPLETE = "COMPLETE"


BASIC_STEPS: tuple[tuple[CalStep, str], ...] = (
    (CalStep.ACQUIRE, "1. Hand in guide"),
    (CalStep.HOLD, "2. Hold steady (jitter)"),
    (CalStep.REACH, "3. Trace writing area"),
)


class CalibrationStateMachine:
    """Single source of truth for calibration lifecycle and basic steps."""

    def __init__(self, config, clock=time.monotonic):
        self.config = config
        self.clock = clock
        self.state = CalState.IDLE
        self.step: CalStep | None = None
        self.wizard = CalibrationWizard(config)
        self.error: dict | None = None
        self.last_outcome: str | None = None
        self.phase_started_at: float | None = None
        self.result: dict | None = None
        self.applied_record: dict | None = None
        self.session_id = 0
        self.history: list[str] = []

        # Real observed per-frame metrics (never faked)
        self._valid_window: deque[bool] = deque(maxlen=30)
        self.palm_scale: float = 0.0
        self.brightness: float | None = None
        self.resume_settle_s: float = 0.4  # UNVALIDATED post-resume settle window
        self._paused_step: CalStep | None = None
        self._resume_from_pause: bool = False
        self._resume_settle_start: float | None = None
        self._first_resume_track_ts: float | None = None

    @property
    def fsm_state(self) -> str:
        """Canonical 6-state view (STARTING_CAM/COMPLETED normalized for consumers)."""
        if self.state in (CalState.STARTING_CAMERA, CalState.WAITING_FIRST_FRAME):
            return "STARTING_CAM"
        if self.state == CalState.COMPLETE:
            return "COMPLETED"
        return self.state.value

    def _transition(self, target: CalState) -> None:
        allowed = ALLOWED_TRANSITIONS.get(self.state, frozenset())
        if target not in allowed:
            raise ValueError(f"INVALID_TRANSITION: {self.state.value} -> {target.value}")
        self.state = target

    def _record_state(self, label: str) -> None:
        self.history.append(label)
        if len(self.history) > 50:
            self.history.pop(0)

    def _reset_session(self) -> None:
        self.wizard = CalibrationWizard(self.config)
        self.error = None
        self.result = None
        self._valid_window.clear()
        self.palm_scale = 0.0
        self._paused_step = None
        self._resume_from_pause = False
        self._resume_settle_start = None
        self._first_resume_track_ts = None

    def begin(self, now: float | None = None) -> dict:
        """Start calibration from IDLE/FAILED/COMPLETE, or resume if PAUSED; idempotent when active."""
        if self.state == CalState.PAUSED:
            return self.resume(now=now)
        if self.state == CalState.STARTING_CAMERA:
            return {"ok": True, "idempotent": True, "state": self.state.value}
        if self.state in (CalState.WAITING_FIRST_FRAME, CalState.RUNNING):
            return {"ok": True, "idempotent": True, "state": self.state.value}
        self._transition(CalState.STARTING_CAMERA)
        self.session_id += 1
        self._reset_session()
        self.step = None
        self.last_outcome = None
        self.phase_started_at = self.clock() if now is None else float(now)
        self._record_state("STARTING_CAMERA")
        logger.info("calibration begin session=%s -> STARTING_CAMERA", self.session_id)
        return {"ok": True, "idempotent": False, "state": self.state.value}

    def retry(self, now: float | None = None) -> dict:
        """Restart calibration cleanly after failure, completion, pause, or interruption."""
        self.session_id += 1
        self._reset_session()
        self._transition(CalState.STARTING_CAMERA)
        self.step = None
        self.last_outcome = None
        self.phase_started_at = self.clock() if now is None else float(now)
        self._record_state("RETRY->STARTING_CAMERA")
        logger.info("calibration retry session=%s -> STARTING_CAMERA", self.session_id)
        return {"ok": True, "state": self.state.value}

    def pause(self) -> dict:
        """Pause calibration without closing camera; preserve completed steps, drop partial hold dwell."""
        if self.state == CalState.PAUSED:
            return {
                "ok": True,
                "idempotent": True,
                "state": self.state.value,
                "step": self.step.value if self.step else None,
            }
        if self.state not in (CalState.RUNNING, CalState.STARTING_CAMERA, CalState.WAITING_FIRST_FRAME):
            raise ValueError(f"INVALID_STATE: Cannot pause calibration from state {self.state.value}.")
        paused_step = self.step or CalStep.ACQUIRE
        if paused_step == CalStep.HOLD and self.wizard.jitter is None:
            # Discard partial in-progress dwell while preserving completed ACQUIRE step.
            self.wizard.reset_hold("Calibration paused during hold. Click Resume Calibration to continue.")
        elif paused_step == CalStep.REACH:
            self.wizard.message = (
                f"Calibration paused during reach trace ({self.wizard.trace_count} samples kept). "
                "Click Resume Calibration to continue."
            )
        else:
            self.wizard.message = "Calibration paused. Click Resume Calibration to continue."
        self._paused_step = paused_step
        self.step = paused_step
        self._resume_from_pause = False
        self._resume_settle_start = None
        self._first_resume_track_ts = None
        self.phase_started_at = None
        self._transition(CalState.PAUSED)
        self._record_state(f"PAUSED:{paused_step.value}")
        logger.info("calibration paused session=%s step=%s", self.session_id, paused_step.value)
        return {"ok": True, "idempotent": False, "state": self.state.value, "step": paused_step.value}

    def begin_camera_reconnect(self, now: float | None = None) -> dict:
        """Reconnect camera cleanly while keeping PAUSED step and completed progress intact."""
        if self.state != CalState.PAUSED:
            raise ValueError("INVALID_STATE: Camera reconnect from pause requires PAUSED state.")
        self._resume_from_pause = True
        self._transition(CalState.STARTING_CAMERA)
        self.phase_started_at = self.clock() if now is None else float(now)
        self._record_state("RECONNECT->STARTING_CAMERA")
        return {"ok": True, "reconnecting": True, "state": self.state.value, "step": self._paused_step.value if self._paused_step else None}

    def resume(self, now: float | None = None, *, settle_seconds: float | None = None) -> dict:
        """Resume calibration on the exact paused step with a fresh settle window."""
        if self.state == CalState.RUNNING:
            return {
                "ok": True,
                "idempotent": True,
                "state": self.state.value,
                "step": self.step.value if self.step else None,
            }
        if self.state != CalState.PAUSED:
            raise ValueError(f"INVALID_STATE: Cannot resume calibration from state {self.state.value}.")
        t = float(self.clock() if now is None else now)
        settle = self.resume_settle_s if settle_seconds is None else max(0.0, float(settle_seconds))
        target_step = self._paused_step or self.step or CalStep.ACQUIRE
        step_map = {
            CalStep.ACQUIRE: CalibrationStep.ACQUIRE,
            CalStep.HOLD: CalibrationStep.HOLD,
            CalStep.REACH: CalibrationStep.REACH,
        }
        if target_step in step_map:
            self.wizard.step = step_map[target_step]
        self.wizard.last_timestamp = None
        self.step = target_step
        self._resume_from_pause = False
        self._first_resume_track_ts = None
        self._resume_settle_start = t if settle > 0 else None
        self.resume_settle_s = settle
        self.phase_started_at = None
        self._transition(CalState.RUNNING)
        self.wizard.message = f"Resumed step {target_step.value.lower()} — settling ({settle:.1f}s)..."
        self._record_state(f"RESUME->{target_step.value}")
        logger.info("calibration resumed session=%s step=%s settle=%.2fs", self.session_id, target_step.value, settle)
        return {
            "ok": True,
            "idempotent": False,
            "state": self.state.value,
            "step": target_step.value,
            "settle_seconds": settle,
        }

    def cancel(self) -> dict:
        """Always succeeds; releases active run and returns to IDLE."""
        prev = self.state.value
        self._record_state(f"{prev}->CANCELLED->IDLE")
        self._reset_session()
        self.state = CalState.IDLE
        self.step = None
        self.phase_started_at = None
        self.last_outcome = CalState.CANCELLED.value
        logger.info("calibration cancel from=%s -> IDLE", prev)
        return {"ok": True, "state": self.state.value, "last_outcome": self.last_outcome}

    def on_camera_opened(self) -> None:
        """Transition STARTING_CAMERA -> WAITING_FIRST_FRAME once device opens."""
        if self.state == CalState.STARTING_CAMERA:
            self._transition(CalState.WAITING_FIRST_FRAME)
            self.phase_started_at = self.clock()
            self._record_state("WAITING_FIRST_FRAME")
            logger.info("calibration session=%s -> WAITING_FIRST_FRAME", self.session_id)

    def on_first_frame(self, brightness: float | None = None) -> None:
        """Transition WAITING_FIRST_FRAME -> RUNNING (Step 1 or resumed paused step)."""
        if brightness is not None:
            self.brightness = brightness
        if self.state in (CalState.STARTING_CAMERA, CalState.WAITING_FIRST_FRAME):
            if self._resume_from_pause:
                self.state = CalState.PAUSED
                self.resume()
                return
            self.wizard = CalibrationWizard(self.config)
            self._transition(CalState.RUNNING)
            self.step = CalStep.ACQUIRE
            self.phase_started_at = self.clock()
            self._record_state("RUNNING:ACQUIRE")
            logger.info("calibration session=%s -> RUNNING(ACQUIRE)", self.session_id)

    def fail(self, code: str, detail: str | None = None) -> dict:
        """Transition to FAILED with canonical code and hint."""
        self.state = CalState.FAILED
        self.step = None
        self.phase_started_at = None
        self._resume_from_pause = False
        self._resume_settle_start = None
        self._first_resume_track_ts = None
        self.error = error_payload(code, detail)
        self._record_state(f"FAILED:{self.error['code']}")
        logger.warning("calibration failed code=%s hint=%s detail=%s",
                       self.error["code"], self.error["hint"], detail or "")
        return dict(self.error)

    def tick_watchdog(self, now: float | None = None) -> str | None:
        """Evaluate camera open and first-frame watchdogs against injected clock."""
        t = self.clock() if now is None else now
        if self.phase_started_at is None:
            return None
        elapsed = t - self.phase_started_at
        if self.state == CalState.STARTING_CAMERA:
            if elapsed >= self.config.camera_open_timeout_s:
                self.fail("CAMERA_OPEN_TIMEOUT", f"No camera open after {elapsed:.2f}s")
                return "CAMERA_OPEN_TIMEOUT"
        elif self.state == CalState.WAITING_FIRST_FRAME:
            if elapsed >= self.config.first_frame_timeout_s:
                self.fail("CAMERA_NO_FRAMES", f"No frames received after {elapsed:.2f}s")
                return "CAMERA_NO_FRAMES"
        return None

    def _sync_step_from_wizard(self) -> None:
        if self.state != CalState.RUNNING:
            return
        mapping = {
            CalibrationStep.ACQUIRE: CalStep.ACQUIRE,
            CalibrationStep.HOLD: CalStep.HOLD,
            CalibrationStep.REACH: CalStep.REACH,
            CalibrationStep.SAVE: CalStep.COMPLETE,
            CalibrationStep.DONE: CalStep.COMPLETE,
        }
        self.step = mapping.get(self.wizard.step, CalStep.ACQUIRE)

    def on_track(self, track, brightness: float | None = None) -> None:
        """Feed one TrackResult and raw brightness to the active step."""
        if brightness is not None:
            self.brightness = brightness
        self._valid_window.append(bool(track.valid))
        if track.valid and float(track.palm_scale) > 0.0:
            self.palm_scale = float(track.palm_scale)
        if self.state == CalState.WAITING_FIRST_FRAME:
            self.on_first_frame(brightness=brightness)
        if self.state != CalState.RUNNING:
            return
        if self._resume_settle_start is not None:
            now_clk = float(self.clock())
            clk_elapsed = now_clk - self._resume_settle_start
            track_elapsed = 0.0
            if np.isfinite(track.timestamp):
                if self._first_resume_track_ts is None:
                    self._first_resume_track_ts = float(track.timestamp)
                track_elapsed = float(track.timestamp) - self._first_resume_track_ts
                self.wizard.last_timestamp = track.timestamp
            if max(clk_elapsed, track_elapsed) + 1e-9 < self.resume_settle_s:
                return
            self._resume_settle_start = None
            self._first_resume_track_ts = None
            self.wizard.last_timestamp = None
        if self.step not in (CalStep.ACQUIRE, CalStep.HOLD, CalStep.REACH):
            return
        self.wizard.update(track)
        self._sync_step_from_wizard()

    def _live_jitter(self) -> float | None:
        if self.wizard.jitter is not None:
            return float(self.wizard.jitter)
        if self.step == CalStep.HOLD and len(self.wizard.samples) >= 2:
            xy = np.asarray([pt for _, pt in self.wizard.samples], dtype=float)
            residual = xy - xy.mean(axis=0)
            return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        return None

    @property
    def jitter(self) -> float | None:
        return self.wizard.jitter

    def _reach_status(self) -> tuple[bool, str | None, str | None]:
        """Validate live reach trace against Config thresholds without mutating wizard."""
        w = self.wizard
        c = self.config
        if w.step != CalibrationStep.REACH:
            return False, "INVALID_STATE", ERROR_HINTS["INVALID_STATE"]
        if w.trace_count < c.calibration_min_trace_samples or w.trace_min is None or w.trace_max is None:
            return False, "REACH_TOO_FEW_SAMPLES", ERROR_HINTS["REACH_TOO_FEW_SAMPLES"]
        if not np.isfinite(w.trace_min).all() or not np.isfinite(w.trace_max).all():
            return False, "REACH_INVALID", ERROR_HINTS["REACH_INVALID"]
        if np.any(w.trace_min < 0) or np.any(w.trace_max > 1):
            return False, "REACH_INVALID", ERROR_HINTS["REACH_INVALID"]
        if np.any((w.trace_max - w.trace_min) < c.calibration_min_reach):
            return False, "REACH_TOO_SMALL", ERROR_HINTS["REACH_TOO_SMALL"]
        if np.any(w.trace_min >= w.trace_max):
            return False, "REACH_INVALID", ERROR_HINTS["REACH_INVALID"]
        return True, None, None

    def next(self) -> dict:
        """Advance from a passed step; enforces order strictly."""
        if self.state != CalState.RUNNING:
            raise ValueError("INVALID_STATE: Calibration is not in an active step.")
        if self.step in (CalStep.ACQUIRE, CalStep.HOLD):
            code = "HOLD_INCOMPLETE" if self.step == CalStep.HOLD else "INVALID_STATE"
            raise ValueError(f"{code}: Complete {self.step.value.lower()} before advancing.")
        if self.step == CalStep.REACH:
            passed, code, hint = self._reach_status()
            if not passed:
                raise ValueError(f"{code}: {hint}")
            try:
                self.wizard.finish_trace()
            except ValueError as exc:
                raise ValueError(f"REACH_INVALID: {exc}") from exc
            tuned = tuned_config(self.config, self.wizard.jitter, self.wizard.reach_box)
            self.result = {
                "level": "BASIC",
                "rms_jitter": float(self.wizard.jitter),
                "rms_x": float(self.wizard.rms_xy[0]) if self.wizard.rms_xy is not None else None,
                "rms_y": float(self.wizard.rms_xy[1]) if self.wizard.rms_xy is not None else None,
                "palm_scale": float(self.palm_scale),
                "hold_duration_seconds": float(self.wizard.hold_duration or 0.0),
                "sample_count": len(self.wizard.samples),
                "trace_count": int(self.wizard.trace_count),
                "reach_box": list(tuned.reach_box),
                "reach_quad": [list(pt) for pt in self.wizard.reach_quad] if self.wizard.reach_quad is not None else None,
                "baseline_palm_scale": float(self.palm_scale),
                "min_cutoff": float(tuned.min_cutoff),
                "beta": float(tuned.beta),
                "d_cutoff": float(tuned.d_cutoff),
            }
            self.state = CalState.COMPLETE
            self.step = CalStep.COMPLETE
            self.wizard.message = self._instruction_text({"state": "NEEDS_SHORT_CAL"})
            self._record_state("COMPLETE")
            logger.info("calibration session=%s -> COMPLETE (jitter=%.6f, reach=%s)",
                        self.session_id, self.result["rms_jitter"], self.result["reach_box"])
            return dict(self.result)
        raise ValueError("INVALID_STATE: Cannot advance from current step.")

    def back(self) -> dict:
        """Return to the previous step cleanly."""
        if self.state == CalState.COMPLETE:
            self.result = None
            self.wizard.step = CalibrationStep.REACH
            self.wizard.message = "Step 3/4: Continue tracing your writing area, then click Finish Reach Trace."
            self.state = CalState.RUNNING
            self.step = CalStep.REACH
            self._record_state("BACK->REACH")
            return {"ok": True, "state": self.state.value, "step": self.step.value}
        if self.state == CalState.RUNNING:
            if self.step == CalStep.REACH:
                self.wizard.trace_min = None
                self.wizard.trace_max = None
                self.wizard.trace_count = 0
                self.wizard.reach_box = None
                self.wizard.jitter = None
                self.wizard.rms_xy = None
                self.wizard.step = CalibrationStep.HOLD
                self.wizard.reset_hold("Step 2/4: Hold your fingertip steady inside the green guide for 2 seconds.")
                self.step = CalStep.HOLD
                self._record_state("BACK->HOLD")
                return {"ok": True, "state": self.state.value, "step": self.step.value}
            if self.step == CalStep.HOLD:
                self.wizard = CalibrationWizard(self.config)
                self.step = CalStep.ACQUIRE
                self._record_state("BACK->ACQUIRE")
                return {"ok": True, "state": self.state.value, "step": self.step.value}
        raise ValueError("INVALID_STATE: Cannot go back from the current state.")

    def build_short_calibration_record(self, fingerprint: dict, wall_timestamp: float) -> dict:
        """Build persisted short_calibration metadata record without mutating state yet."""
        if self.state != CalState.COMPLETE or self.result is None:
            raise ValueError("APPLY_NOT_READY: Complete all calibration steps before applying.")
        palm_val = float(self.result.get("palm_scale", self.palm_scale))
        applied_parameters = {
            "reach_box": list(self.result["reach_box"]),
            "reach_quad": self.result.get("reach_quad"),
            "min_cutoff": float(self.result["min_cutoff"]),
            "beta": float(self.result["beta"]),
            "d_cutoff": float(self.result["d_cutoff"]),
            "palm_scale": palm_val,
            "baseline_palm_scale": palm_val,
            "trigger_mode": self.config.trigger_mode,
            "pen_finger": self.config.pen_finger,
            "coordinate_space": self.config.coordinate_space,
        }
        fp_copy = dict(fingerprint)
        hash_input = json.dumps(
            {"applied_parameters": applied_parameters, "fingerprint": fp_copy},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        config_hash = hashlib.sha256(hash_input).hexdigest()
        return {
            "level": "BASIC",
            "passed": True,
            "timestamp": float(wall_timestamp),
            "fingerprint": fp_copy,
            "rms_jitter": float(self.result["rms_jitter"]),
            "reach_box": list(self.result["reach_box"]),
            "min_cutoff": float(self.result["min_cutoff"]),
            "palm_scale": palm_val,
            "per_step_metrics": {
                "hold": {
                    "rms_jitter": self.result["rms_jitter"],
                    "rms_x": self.result["rms_x"],
                    "rms_y": self.result["rms_y"],
                    "palm_scale": palm_val,
                    "sample_count": self.result["sample_count"],
                    "hold_duration_seconds": self.result["hold_duration_seconds"],
                },
                "reach": {
                    "reach_box": list(self.result["reach_box"]),
                    "trace_count": self.result["trace_count"],
                },
            },
            "applied_parameters": applied_parameters,
            "config_hash": config_hash,
        }

    def mark_applied(self, record: dict) -> None:
        """Transition COMPLETE -> IDLE once profile storage save succeeded."""
        self.applied_record = record
        self.last_outcome = "APPLIED"
        self.state = CalState.IDLE
        self.step = None
        self.phase_started_at = None
        self.wizard.message = "Basic calibration applied. Writing board unlocked."
        self._record_state("APPLIED->IDLE")

    @property
    def countdown_s(self) -> float:
        now = self.clock()
        if self.state == CalState.STARTING_CAMERA and self.phase_started_at is not None:
            return round(max(0.0, self.config.camera_open_timeout_s - (now - self.phase_started_at)), 2)
        if self.state == CalState.WAITING_FIRST_FRAME and self.phase_started_at is not None:
            return round(max(0.0, self.config.first_frame_timeout_s - (now - self.phase_started_at)), 2)
        if self.state == CalState.RUNNING and self.step == CalStep.HOLD:
            if self.wizard.hold_start is not None and self.wizard.last_timestamp is not None:
                held = max(0.0, self.wizard.last_timestamp - self.wizard.hold_start)
                return round(max(0.0, self.config.calibration_hold_seconds - held), 2)
            return round(self.config.calibration_hold_seconds, 2)
        return 0.0

    def _timeout_info(self) -> tuple[float, float]:
        now = self.clock()
        elapsed = (now - self.phase_started_at) if self.phase_started_at is not None else 0.0
        if self.state == CalState.STARTING_CAMERA:
            t_max = float(self.config.camera_open_timeout_s)
        elif self.state == CalState.WAITING_FIRST_FRAME:
            t_max = float(self.config.first_frame_timeout_s)
        else:
            t_max = 0.0
        remaining = round(max(0.0, t_max - elapsed), 2) if t_max > 0 else 0.0
        return round(t_max, 2), round(elapsed, 2), remaining

    def _steps_payload(self) -> list[dict]:
        order = [s for s, _ in BASIC_STEPS]
        cur_idx = order.index(self.step) if self.step in order else (-1 if self.state != CalState.COMPLETE else len(order))
        out = []
        for idx, (s, label) in enumerate(BASIC_STEPS):
            if self.state == CalState.COMPLETE or (self.state == CalState.IDLE and self.last_outcome == "APPLIED"):
                status = "done"
            elif self.state in (CalState.RUNNING, CalState.PAUSED) and idx < cur_idx:
                status = "done"
            elif self.state == CalState.PAUSED and idx == cur_idx:
                status = "paused"
            elif self.state == CalState.RUNNING and idx == cur_idx:
                status = "active"
            else:
                status = "pending"
            out.append({"id": s.value, "label": label, "status": status})
        return out

    def _actions_payload(self) -> tuple[dict, list[str]]:
        if self.state == CalState.IDLE:
            return {"action": "begin", "label": "Start Calibration", "enabled": True}, ["begin", "cancel"]
        if self.state == CalState.STARTING_CAMERA:
            return {"action": "begin", "label": "Starting camera...", "enabled": False, "pending": True}, ["pause", "cancel"]
        if self.state == CalState.WAITING_FIRST_FRAME:
            return {"action": "begin", "label": "Waiting for first frame...", "enabled": False, "pending": True}, ["pause", "cancel"]
        if self.state == CalState.PAUSED:
            return {"action": "resume", "label": "Resume Calibration", "enabled": True}, ["resume", "retry", "cancel"]
        if self.state == CalState.FAILED:
            return {"action": "retry", "label": "Retry", "enabled": True}, ["retry", "cancel"]
        if self.state == CalState.COMPLETE:
            return {"action": "apply", "label": "Apply Calibration", "enabled": True}, ["apply", "back", "retry", "cancel"]
        # RUNNING
        if self.step == CalStep.ACQUIRE:
            return {"action": "next", "label": "Place fingertip in green guide", "enabled": False}, ["pause", "cancel"]
        if self.step == CalStep.HOLD:
            return {"action": "next", "label": f"Hold steady ({self.countdown_s:.1f}s)", "enabled": False}, ["pause", "back", "cancel"]
        if self.step == CalStep.REACH:
            passed, _, _ = self._reach_status()
            return {"action": "next", "label": "Finish Reach Trace", "enabled": passed}, ["next", "pause", "back", "cancel"]
        return {"action": "begin", "label": "Start Calibration", "enabled": True}, ["cancel"]

    def _instruction_text(self, gate_info: dict) -> str:
        if self.state == CalState.IDLE:
            if self.last_outcome == CalState.CANCELLED.value:
                return "Optional calibration closed. Writing board stays unlocked with default setup."
            if self.last_outcome == "APPLIED":
                return "Optional calibration applied and saved to profile."
            return "Using default setup — optional calibration available."
        if self.state == CalState.STARTING_CAMERA:
            return f"Opening camera device (timeout in {self.countdown_s:.1f}s)..."
        if self.state == CalState.WAITING_FIRST_FRAME:
            return f"Camera opened. Waiting for first video frame (timeout in {self.countdown_s:.1f}s)..."
        if self.state == CalState.PAUSED:
            return self.wizard.message or "Calibration paused. Camera preview stays live — click Resume Calibration."
        if self.state == CalState.FAILED and self.error:
            return f"[{self.error['code']}] {self.error['hint']}"
        if self.state == CalState.COMPLETE and self.result:
            r = self.result
            return (
                f"Optional calibration ready: RMS jitter {r['rms_jitter']:.5f}, "
                f"cutoff {r['min_cutoff']:.2f} Hz. Click Apply Calibration to save to your profile."
            )
        return self.wizard.message

    def snapshot(self, gate_info: dict, tip_xy: tuple[float, float] | None = None,
                 tracker_error: dict | None = None, finger_overlay: dict | None = None) -> dict:
        self.tick_watchdog()
        t_max, elapsed, remaining = self._timeout_info()
        primary_action, available_actions = self._actions_payload()
        visible_pct = (
            round(100.0 * sum(1 for v in self._valid_window if v) / len(self._valid_window), 1)
            if self._valid_window else 0.0
        )
        live_jitter = self._live_jitter()
        reach_box = None
        trace_box = None
        if self.wizard.reach_box is not None:
            reach_box = list(self.wizard.reach_box)
        elif self.wizard.trace_min is not None and self.wizard.trace_max is not None:
            trace_box = [
                float(self.wizard.trace_min[0]),
                float(self.wizard.trace_min[1]),
                float(self.wizard.trace_max[0]),
                float(self.wizard.trace_max[1]),
            ]
        # Quality heuristic solely for progress feedback UI (not persisted threshold): UNVALIDATED
        quality_pct = visible_pct
        step_passed = False
        reach_hint = None
        if self.state == CalState.RUNNING and self.step == CalStep.REACH:
            step_passed, _, reach_hint = self._reach_status()
        elif self.state == CalState.COMPLETE:
            step_passed = True

        gx0, gy0, gx1, gy1 = self.config.calibration_guide
        effective_error = self.error or tracker_error
        return {
            "ok": True,
            "state": self.state.value,
            "fsm_state": self.fsm_state,
            "allowed_transitions": sorted(s.value for s in ALLOWED_TRANSITIONS.get(self.state, ())),
            "paused_step": self._paused_step.value if self._paused_step else None,
            "settling": self._resume_settle_start is not None,
            "last_outcome": self.last_outcome,
            "applied": bool(self.state == CalState.IDLE and self.last_outcome == "APPLIED"),
            "applied_record": dict(self.applied_record) if self.applied_record is not None else None,
            "step": self.step.value if self.step else None,
            "step_label": next((lbl for s, lbl in BASIC_STEPS if s == self.step), self.step.value if self.step else None),
            "steps": self._steps_payload(),
            "step_passed": step_passed,
            "instruction": reach_hint if (self.state == CalState.RUNNING and self.step == CalStep.REACH and not step_passed and self.wizard.trace_count > 0) else self._instruction_text(gate_info),
            "primary_action": primary_action,
            "available_actions": available_actions,
            "countdown_s": self.countdown_s,
            "timeout_s": t_max,
            "elapsed_s": elapsed,
            "remaining_timeout_s": remaining,
            "live": {
                "visible_pct": visible_pct,
                "jitter": round(live_jitter, 6) if live_jitter is not None else None,
                "palm_scale": round(self.palm_scale, 4),
                "brightness": round(self.brightness, 1) if self.brightness is not None else None,
                "sample_count": len(self.wizard.samples),
                "target_samples": int(self.config.calibration_samples),
                "trace_count": int(self.wizard.trace_count),
                "quality": quality_pct,
            },
            "overlay": {
                "targets": [{"kind": "guide", "x0": gx0, "y0": gy0, "x1": gx1, "y1": gy1}],
                "reach_box": reach_box or trace_box or list(self.config.reach_box),
                "trace_box": trace_box,
                "tip_xy": list(tip_xy) if tip_xy is not None else None,
                "finger_overlay": finger_overlay,
            },
            "result": dict(self.result) if self.result is not None else None,
            "error": dict(effective_error) if effective_error is not None else None,
            "gate": gate_info,
            "code_hints": dict(ERROR_HINTS),
        }
