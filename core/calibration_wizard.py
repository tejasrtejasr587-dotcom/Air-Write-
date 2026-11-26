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
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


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

    def begin(self) -> dict:
        """Start calibration from IDLE/FAILED/COMPLETE; idempotent during camera startup."""
        if self.state == CalState.STARTING_CAMERA:
            return {"ok": True, "idempotent": True, "state": self.state.value}
        if self.state in (CalState.WAITING_FIRST_FRAME, CalState.RUNNING):
            return {"ok": True, "idempotent": True, "state": self.state.value}
        self.session_id += 1
        self._reset_session()
        self.state = CalState.STARTING_CAMERA
        self.step = None
        self.last_outcome = None
        self.phase_started_at = self.clock()
        self._record_state("STARTING_CAMERA")
        logger.info("calibration begin session=%s -> STARTING_CAMERA", self.session_id)
        return {"ok": True, "idempotent": False, "state": self.state.value}

    def retry(self) -> dict:
        """Restart calibration cleanly after failure, completion, or interruption."""
        self.session_id += 1
        self._reset_session()
        self.state = CalState.STARTING_CAMERA
        self.step = None
        self.last_outcome = None
        self.phase_started_at = self.clock()
        self._record_state("RETRY->STARTING_CAMERA")
        logger.info("calibration retry session=%s -> STARTING_CAMERA", self.session_id)
        return {"ok": True, "state": self.state.value}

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
            self.state = CalState.WAITING_FIRST_FRAME
            self.phase_started_at = self.clock()
            self._record_state("WAITING_FIRST_FRAME")
            logger.info("calibration session=%s -> WAITING_FIRST_FRAME", self.session_id)

    def on_first_frame(self, brightness: float | None = None) -> None:
        """Transition WAITING_FIRST_FRAME -> RUNNING(ACQUIRE) when raw frames arrive."""
        if brightness is not None:
            self.brightness = brightness
        if self.state in (CalState.STARTING_CAMERA, CalState.WAITING_FIRST_FRAME):
            self.wizard = CalibrationWizard(self.config)
            self.state = CalState.RUNNING
            self.step = CalStep.ACQUIRE
            self.phase_started_at = self.clock()
            self._record_state("RUNNING:ACQUIRE")
            logger.info("calibration session=%s -> RUNNING(ACQUIRE)", self.session_id)

    def fail(self, code: str, detail: str | None = None) -> dict:
        """Transition to FAILED with canonical code and hint."""
        self.state = CalState.FAILED
        self.step = None
        self.phase_started_at = None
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
        self.palm_scale = float(track.palm_scale) if track.valid else 0.0
        if self.state == CalState.WAITING_FIRST_FRAME:
            self.on_first_frame(brightness=brightness)
        if self.state != CalState.RUNNING:
            return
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
                "hold_duration_seconds": float(self.wizard.hold_duration or 0.0),
                "sample_count": len(self.wizard.samples),
                "trace_count": int(self.wizard.trace_count),
                "reach_box": list(tuned.reach_box),
                "min_cutoff": float(tuned.min_cutoff),
                "beta": float(tuned.beta),
                "d_cutoff": float(tuned.d_cutoff),
            }
            self.state = CalState.COMPLETE
            self.step = CalStep.COMPLETE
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
        applied_parameters = {
            "reach_box": list(self.result["reach_box"]),
            "min_cutoff": float(self.result["min_cutoff"]),
            "beta": float(self.result["beta"]),
            "d_cutoff": float(self.result["d_cutoff"]),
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
            "per_step_metrics": {
                "hold": {
                    "rms_jitter": self.result["rms_jitter"],
                    "rms_x": self.result["rms_x"],
                    "rms_y": self.result["rms_y"],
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
            if self.state == CalState.COMPLETE:
                status = "done"
            elif self.state == CalState.RUNNING and idx < cur_idx:
                status = "done"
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
            return {"action": "begin", "label": "Starting camera...", "enabled": False, "pending": True}, ["cancel"]
        if self.state == CalState.WAITING_FIRST_FRAME:
            return {"action": "begin", "label": "Waiting for first frame...", "enabled": False, "pending": True}, ["cancel"]
        if self.state == CalState.FAILED:
            return {"action": "retry", "label": "Retry", "enabled": True}, ["retry", "cancel"]
        if self.state == CalState.COMPLETE:
            return {"action": "apply", "label": "Apply Calibration", "enabled": True}, ["apply", "back", "retry", "cancel"]
        # RUNNING
        if self.step == CalStep.ACQUIRE:
            return {"action": "next", "label": "Place fingertip in green guide", "enabled": False}, ["cancel"]
        if self.step == CalStep.HOLD:
            return {"action": "next", "label": f"Hold steady ({self.countdown_s:.1f}s)", "enabled": False}, ["back", "cancel"]
        if self.step == CalStep.REACH:
            passed, _, _ = self._reach_status()
            return {"action": "next", "label": "Finish Reach Trace", "enabled": passed}, ["next", "back", "cancel"]
        return {"action": "begin", "label": "Start Calibration", "enabled": True}, ["cancel"]

    def _instruction_text(self, gate_info: dict) -> str:
        if self.state == CalState.IDLE:
            if self.last_outcome == CalState.CANCELLED.value:
                return "Calibration cancelled. Press Start Calibration when ready."
            return gate_info.get("reason") or "Press Start Calibration to open camera and begin basic calibration."
        if self.state == CalState.STARTING_CAMERA:
            return f"Opening camera device (timeout in {self.countdown_s:.1f}s)..."
        if self.state == CalState.WAITING_FIRST_FRAME:
            return f"Camera opened. Waiting for first video frame (timeout in {self.countdown_s:.1f}s)..."
        if self.state == CalState.FAILED and self.error:
            return f"[{self.error['code']}] {self.error['hint']}"
        if self.state == CalState.COMPLETE and self.result:
            r = self.result
            return (
                f"Basic calibration ready: RMS jitter {r['rms_jitter']:.5f}, "
                f"cutoff {r['min_cutoff']:.2f} Hz. Click Apply Calibration to unlock the board."
            )
        return self.wizard.message

    def snapshot(self, gate_info: dict, tip_xy: tuple[float, float] | None = None,
                 tracker_error: dict | None = None) -> dict:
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
            "last_outcome": self.last_outcome,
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
            },
            "result": dict(self.result) if self.result is not None else None,
            "error": dict(effective_error) if effective_error is not None else None,
            "gate": gate_info,
            "code_hints": dict(ERROR_HINTS),
        }
