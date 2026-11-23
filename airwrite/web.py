"""Loopback-only browser UI. Tracking/filtering/rendering remain in Python.

The browser sends controls, never landmarks. The existing capture worker keeps
only the latest frame. A separate inference worker keeps HTTP/key-up responsive.
Only one browser tab controls a session; its heartbeat expires on disconnect.
"""
from __future__ import annotations

from urllib.parse import urlsplit, parse_qs
from .vector_canvas import VectorCanvas
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from uuid import uuid4
import webbrowser
import cv2
import numpy as np
from .config import Config
from core.calibration import CalibrationWizard, CalibrationStep
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage
from core.web_practice import WebPractice
from core.dual_view import (
    WindowsInkProvider,
    RecognizerRegistry,
    RecognitionScheduler,
    ViewMode,
)
from core.typography import TypographyConfig, list_available_fonts
from .filters import preview_point
from .session import InkSession
from .pen_controller import State
from .tracker import HandTracker, LatestFrameCapture, MediaPipeDetector, Reason


def encoded_image(image, extension=".png") -> bytes:
    ok, result = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError("Image encoding failed")
    return result.tobytes()


class WebRuntime:
    def __init__(self, config: Config, clock=time.monotonic,
                 detector_factory=MediaPipeDetector, capture_factory=LatestFrameCapture,
                 profile_library=None):
        self.config, self.clock = config, clock
        self.detector_factory, self.capture_factory = detector_factory, capture_factory
        self.session = InkSession(config, VectorCanvas(config, self.clock))
        self.session.pause()
        self.tracker = HandTracker(config)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True, name="airwrite-inference")
        self.enabled = False
        self.camera_ready = False
        self.space_held = False
        self.owner = None
        self.last_contact = self.clock()
        self.last_frame = None
        self.frame = None
        self.preview_lock = threading.Lock()
        self.preview_cache = None
        self.preview_epoch = -1
        self.preview_time = float('-inf')
        self.frame_count = 0
        self.fps = self.detect_ms = self.wait_ms = 0.0
        self.reason = Reason.NO_HAND
        self.calibrating = False
        self.wizard = None
        self.message = "Start your camera, then release and apply the drawing trigger."
        self.error = None
        self.base_config = replace(config)
        self.library = profile_library if profile_library is not None else ProfileLibrary()
        self.profiles = self.library.list_profiles()
        self.profile = None
        self.profile_settings = None
        self.practice = None
        self.tuning_busy = False
        self.tuning_report = {}
        self.free_session = None
        self.canvases = {}
        self.tip_xy = None
        self.active_capture = None
        self.epoch = 0

        self.registry = RecognizerRegistry()
        default_provider, reason = self.registry.get_default()
        self.provider = default_provider
        self.provider_unavailable_reason = reason

        if self.provider is not None:
            self.scheduler = RecognitionScheduler(self.provider, on_result=self._on_recognition_result, clock=self.clock)
        else:
            self.scheduler = None
        self.session.canvas.scheduler = self.scheduler

        try:
            active = self.library.active
            if active:
                self._activate_profile(active)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            self.error = self.message = f"Could not open the last profile: {exc}. Choose a profile to continue."

    def current_fingerprint(self) -> dict:
        cap = getattr(self, "active_capture", None)
        width = getattr(cap, "actual_width", self.config.camera_width) if cap else self.config.camera_width
        height = getattr(cap, "actual_height", self.config.camera_height) if cap else self.config.camera_height
        fps = getattr(cap, "actual_fps", 30.0) if cap else 30.0
        return {
            "camera_id": self.config.camera,
            "width": width,
            "height": height,
            "fps": fps,
            "mode": getattr(self.config, "tracking_mode", "HAND"),
        }

    @property
    def gate_info(self) -> dict:
        if not getattr(self.config, "enforce_access_gate", True):
            return {
                "state": "READY",
                "missing_steps": [],
                "reason": "Access gate is disabled in configuration.",
                "stale": False,
                "assisted": False,
                "next_action": {"id": "open_board", "label": "Open Whiteboard"},
            }
        if self.profile is None or self.profile_settings is None:
            return {
                "state": "NO_PROFILE",
                "missing_steps": ["create_profile"],
                "reason": "No active profile. Create or select a profile to continue.",
                "stale": False,
                "assisted": False,
                "next_action": {"id": "create_profile", "label": "Create Profile"},
            }
        stored = self.profile_settings
        short_cal = getattr(stored, "short_calibration", None)
        if not short_cal or not short_cal.get("passed"):
            missing = short_cal.get("missing_steps", ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]) if short_cal else ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
            return {
                "state": "NEEDS_SHORT_CAL",
                "missing_steps": missing,
                "reason": "Short calibration required before using writing canvas.",
                "stale": False,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        # Check camera/mode fingerprint
        cur_fp = self.current_fingerprint()
        cal_fp = short_cal.get("fingerprint", {})
        fp_mismatch = any(cal_fp.get(k) != cur_fp.get(k) for k in ("camera_id", "width", "height", "mode") if k in cal_fp)
        if fp_mismatch:
            return {
                "state": "NEEDS_SHORT_CAL",
                "missing_steps": ["recalibration_fingerprint_mismatch"],
                "reason": f"Camera/mode fingerprint mismatch (was {cal_fp}, now {cur_fp}). Short recalibration required.",
                "stale": True,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        # Check age
        cal_time = short_cal.get("timestamp", 0.0)
        age_days = (time.time() - cal_time) / 86400.0 if cal_time else 0.0
        max_age = getattr(self.config, "calibration_max_age_days", 30.0)
        if age_days > max_age and getattr(self.config, "enforce_calibration_age", True):
            return {
                "state": "NEEDS_SHORT_CAL",
                "missing_steps": ["recalibration_expired"],
                "reason": f"Calibration expired ({age_days:.1f} days old > {max_age} days). Recalibration required.",
                "stale": True,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        # Check full calibration
        full_cal = getattr(stored, "full_calibration", None)
        if full_cal and full_cal.get("passed") and not getattr(stored, "is_assisted", False):
            return {
                "state": "FULL_CAL_DONE",
                "missing_steps": [],
                "reason": "Full calibration complete. Personalization features unlocked.",
                "stale": age_days > max_age,
                "assisted": False,
                "next_action": {"id": "open_board", "label": "Open Whiteboard"},
            }
        return {
            "state": "READY",
            "missing_steps": [],
            "reason": "Profile calibrated and ready.",
            "stale": age_days > max_age,
            "assisted": getattr(stored, "is_assisted", False),
            "next_action": {"id": "open_board", "label": "Open Whiteboard"},
        }

    def _on_recognition_result(self, word_id, state):
        with self.lock:
            pass

    def _activate_profile(self, entry):
        folder = self.library.folder(entry["id"])
        stored = ProfileStorage(folder / PROFILE_FILENAME).load()
        config = replace(self.base_config, pen_finger="index", trigger_mode=stored.trigger_mode,
                         reach_box=stored.reach_box, min_cutoff=stored.min_cutoff,
                         beta=stored.beta, d_cutoff=stored.d_cutoff, gain_x=stored.gain_x,
                         gain_y=stored.gain_y, linked_gain=stored.linked_gain,
                         preferred_handedness=stored.hand,
                         setup_file=str(folder / "my_setup.json"),
                         calibration_file=str(folder / "airwrite-config.json"),
                         output=str(folder / "exports" / "airwriting.png")).validate()
        practice = WebPractice(config, folder)
        new_session = InkSession(config, VectorCanvas(config, self.clock))
        new_session.pause()
        self.library.select(entry["id"])
        if self.profile is not None:
            old_canvas = self.session.canvas
            if old_canvas.strokes or old_canvas.redo_strokes:
                self.canvases[self.profile["id"]] = old_canvas
        elif self.session.canvas.strokes or self.session.canvas.redo_strokes:
            # Preserve any guest strokes into the newly activated profile
            new_session.canvas = self.session.canvas
        restored = self.canvases.pop(entry["id"], None)
        if restored is not None:
            restored.config = config
            new_session.canvas = restored
        new_session.canvas.scheduler = self.scheduler
        self.config, self.session, self.tracker = config, new_session, HandTracker(config)
        self.practice, self.profile_settings = practice, stored
        self.tuning_report = {}
        self.profile = dict(entry, folder=str(folder))
        self.profiles = self.library.list_profiles()
        self.epoch += 1
        self.frame = self.last_frame = self.tip_xy = self.wizard = None
        self.camera_ready = self.calibrating = self.space_held = False
        self.error = None
        self.message = f"Active profile: {entry['name']}."

    def _save_settings(self, config, **changes):
        if not self.profile:
            return
        settings = replace(self.profile_settings, name=self.profile["name"],
                           reach_box=config.reach_box, min_cutoff=config.min_cutoff,
                           beta=config.beta, d_cutoff=config.d_cutoff,
                           trigger_mode=config.trigger_mode, **changes)
        ProfileStorage(Path(self.profile["folder"]) / PROFILE_FILENAME).save(settings)
        self.profile_settings = settings

    def _tune_profile(self, action):
        if not self.profile or self.enabled or self.free_session is not None:
            raise ValueError("Select your profile, exit practice and stop the camera before tuning.")
        if action == "profile_fit":
            config, folder = replace(self.config), Path(self.profile["folder"])
            def fit_recordings():
                try:
                    result = WebPractice(config, folder).fit()
                except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                    result = {"message": f"Could not evaluate these recordings: {exc}"}
                finally:
                    with self.lock:
                        self.tuning_report = result
                        self.tuning_busy = False
            self.tuning_report = {"message": "Comparing settings on your saved dot and line attempts."}
            self.tuning_busy = True
            threading.Thread(target=fit_recordings, daemon=True, name="airwrite-profile-fit").start()
            return
        if action == "profile_apply":
            if not self.tuning_report.get("recommended"):
                raise ValueError("Run tuning and review the suggested settings first.")
            report = self.tuning_report
            config = replace(self.config, min_cutoff=report["min_cutoff"], beta=report["beta"]).validate()
            self._save_settings(config,
                                previous_settings=dict(min_cutoff=self.config.min_cutoff, beta=self.config.beta),
                                training_trial_ids=tuple(report["training_trial_ids"]),
                                validation_trial_ids=tuple(report["validation_trial_ids"]))
            message = "Suggested settings saved to your profile."
        else:
            old = self.profile_settings.previous_settings
            if not old:
                raise ValueError("No previous tuning settings to restore.")
            config = replace(self.config, min_cutoff=old["min_cutoff"], beta=old["beta"]).validate()
            self._save_settings(config, previous_settings=None)
            message = "Previous settings restored."
        self.config.min_cutoff, self.config.beta = config.min_cutoff, config.beta
        self.session.filter.reset()
        self.tuning_report = {"message": message}

    def _practice_command(self, action, target_id=None):
        if self.profile is None:
            raise ValueError("Create or select a profile before starting practice.")
        practice = self.practice
        if action == "practice_start":
            if self.free_session is not None:
                return
            if self.calibrating or not self.camera_ready or not self.enabled:
                raise ValueError("Start your camera and finish calibration before practicing.")
            # Keep the free-writing canvas and its preferences until practice ends.
            practice_config = replace(self.config, pen_finger="index", trigger_mode="space")
            practice = WebPractice(practice_config, Path(self.profile["folder"]))
            if not (practice.completed or practice.finished or practice.can_save):
                practice.start()
            self.session.interrupt()
            self.free_session = self.session
            self.session = InkSession(practice_config, VectorCanvas(practice_config, self.clock, practice=True))
            if not practice.recording:
                self.session.pause()
                for stroke in practice.strokes:
                    self.session.canvas.start()
                    for point in stroke:
                        self.session.canvas.append(point)
                    self.session.canvas.end()
            self.config, self.practice = practice_config, practice
            self.tracker = HandTracker(practice_config)
        elif self.free_session is None:
            raise ValueError("Start a practice exercise first.")
        elif action == "practice_exit":
            self._interrupt_practice("practice_exit")
            self.session.pause()
            self.session, self.free_session = self.free_session, None
            self.config = self.session.config
            self.tracker = HandTracker(self.config)
            if self.enabled:
                self.session.interrupt()
            else:
                self.session.pause()
            self.message = "Practice closed. Your saved attempts are in your profile."
        elif action == "practice_save":
            if not practice.state()["can_save"]:
                raise ValueError("Write with your index finger before saving this attempt.")
            practice.finish()
            self.session.pause()
            self.message = f"Practice attempt saved for {self.profile['name']}."
        elif action in ("practice_retry", "practice_next", "practice_target"):
            if not self.enabled or not self.camera_ready:
                raise ValueError("Start your camera before continuing practice.")
            if action == "practice_next":
                practice.next()
            elif action == "practice_target":
                practice.choose(target_id)
            else:
                practice.retry()
            if not practice.state()["completed"]:
                practice.start()
                self.session.interrupt()
                self.session.canvas.clear()
                self.session.resume()
        else:
            raise ValueError("Unknown practice command")
        self.epoch += 1
        self.space_held = False

    def _observe_track(self, track):
        self.tip_xy = track.point_xy if track.valid else None
        gate = self.gate_info
        if gate["state"] not in ("READY", "FULL_CAL_DONE") and self.free_session is None:
            return
        event = self.session.update(track, self.space_held)
        if self.free_session is not None and event is not None:
            self.practice.observe(track.timestamp, self.tip_xy,
                                  self.session.cursor if event.append else None,
                                  track.valid, track.reason.value, self.space_held, event.append)

    def _interrupt_practice(self, reason):
        if self.free_session is not None:
            self.practice.interrupt(reason)

    def start(self):
        self.worker.start()

    def close(self):
        self.stop_event.set()
        if hasattr(self, "scheduler") and self.scheduler is not None:
            self.scheduler.close()
        if self.worker.is_alive():
            self.worker.join(timeout=self.config.capture_join_seconds * 2)
        with self.lock:
            self._interrupt_practice("server_stopped")

    def check_browser(self):
        """Called under lock, also directly exercised with a fake clock."""
        if not self.owner:
            return
        if (self.clock() - self.last_contact) * 1000 > self.config.browser_timeout_ms:
            if self.enabled:
                self._interrupt_practice("browser_disconnected")
                self.epoch += 1
                self.session.pause()
                self.space_held = False
                self.enabled = False
                self.calibrating = False
                self.message = "Browser disconnected. Start the camera again to continue."
            self.owner = None

    def command(self, payload):
        action, client = payload.get("action"), payload.get("client")
        if not isinstance(client, str) or not 1 <= len(client) <= 100:
            raise ValueError("A browser client ID is required")
        with self.lock:
            self.check_browser()
            if self.owner is not None and self.owner != client:
                raise PermissionError("Another tab controls the camera. Close it before continuing here.")
            if action == "heartbeat":
                if self.owner == client or self.owner is None:
                    self.last_contact = self.clock()
                return
            self.owner, self.last_contact = client, self.clock()
            session, c = self.session, self.config
            if "profile_id" in payload and payload["profile_id"] != (self.profile or {}).get("id"):
                raise ValueError("The active profile changed. Check the name and try again.")
            if self.tuning_busy:
                raise ValueError("Wait for profile tuning to finish.")
            if action in ("profile_fit", "profile_apply", "profile_restore"):
                self._tune_profile(action)
            elif action in ("profile_create", "profile_select", "profile_rename", "profile_delete", "profile_export", "profile_import", "profile_rollback", "profile_delete_samples"):
                if self.enabled or self.free_session is not None or self.calibrating:
                    raise ValueError("Exit practice and stop the camera before changing profiles.")
                if action == "profile_create":
                    fields = {k: payload[k] for k in ("handedness", "writing_language", "tracking_mode",
                                                      "preferred_pen_finger", "pen_trigger", "lighting_tag",
                                                      "notes", "camera_fingerprint") if k in payload}
                    entry = self.library.create(payload.get("name"), **fields)
                    self._activate_profile(entry)
                elif action == "profile_select":
                    entry = next((p for p in self.library.list_profiles() if p["id"] == payload.get("id")), None)
                    if entry is None:
                        raise ValueError("Unknown profile")
                    self._activate_profile(entry)
                elif action == "profile_rename":
                    pid = payload.get("id") or (self.profile or {}).get("id")
                    if not pid:
                        raise ValueError("No profile to rename")
                    entry = self.library.rename(pid, payload.get("name"))
                    self._activate_profile(entry)
                elif action == "profile_delete":
                    pid = payload.get("id") or (self.profile or {}).get("id")
                    if not pid:
                        raise ValueError("No profile to delete")
                    self.library.delete(pid)
                    self.profiles = self.library.list_profiles()
                    if self.profile and self.profile["id"] == pid:
                        self.profile = None
                        self.profile_settings = None
                    if self.profiles:
                        self._activate_profile(self.profiles[0])
                    else:
                        self.message = "All profiles deleted. Create a new profile to continue."
                elif action == "profile_export":
                    pid = payload.get("id") or (self.profile or {}).get("id")
                    if not pid:
                        raise ValueError("No profile to export")
                    zip_path = self.library.export_profile(pid, payload.get("output_path"))
                    self.message = f"Profile exported to {zip_path}"
                elif action == "profile_import":
                    path = payload.get("path")
                    if not path:
                        raise ValueError("Import path required")
                    entry = self.library.import_profile(path)
                    self._activate_profile(entry)
                elif action == "profile_rollback":
                    pid = (self.profile or {}).get("id")
                    if not pid:
                        raise ValueError("No active profile")
                    storage = ProfileStorage(Path(self.profile["folder"]) / PROFILE_FILENAME)
                    if storage.rollback():
                        self._activate_profile(self.profile)
                        self.message = "Profile restored from previous backup."
                    else:
                        raise ValueError("No backup available to roll back.")
                elif action == "profile_delete_samples":
                    pid = (self.profile or {}).get("id")
                    if not pid:
                        raise ValueError("No active profile")
                    storage = ProfileStorage(Path(self.profile["folder"]) / PROFILE_FILENAME)
                    count = storage.delete_all_samples()
                    self._activate_profile(self.profile)
                    self.message = f"Deleted {count} stored samples. Sample keeping disabled."
            elif isinstance(action, str) and action.startswith("practice_"):
                self._practice_command(action, payload.get("target_id"))
            elif self.free_session is not None and action in ("settings", "calibrate", "clear", "undo", "redo", "save"):
                raise ValueError("Finish practice before editing the free-writing canvas or settings.")
            elif action == 'view_mode':
                if self.free_session is not None:
                    raise ValueError('Exit practice before changing view mode.')
                session.canvas.set_view_mode(payload.get('mode'))
            elif action == 'edit_word_text':
                if self.free_session is not None:
                    raise ValueError('Exit practice before editing word text.')
                session.canvas.edit_word_text(int(payload['word_id']), str(payload.get('text', '')))
            elif action == 'typography_settings':
                if self.free_session is not None:
                    raise ValueError('Exit practice before changing typography settings.')
                tc = session.canvas.typography_config
                updates = {k: payload[k] for k in ('font_family', 'tracking_min_em', 'tracking_max_em', 'alignment', 'confidence_threshold', 'overlay_ink_opacity') if k in payload}
                session.canvas.typography_config = replace(tc, **updates)
            elif action in ('align_toggle', 'line_mode', 'align_now', 'commit_word', 'word_complete'):
                if self.free_session is not None:
                    raise ValueError('Exit practice before changing alignment.')
                canvas = session.canvas
                if action == 'line_mode' and payload.get('mode') not in ('inplace','snap'):
                    raise ValueError('Unknown line mode')
                session.interrupt()
                if action == 'align_toggle': canvas.enabled = not canvas.enabled
                elif action == 'line_mode': canvas.mode = payload['mode']
                elif action == 'align_now': canvas.enabled = True
                if action == 'word_complete':
                    canvas.complete_word()
                else:
                    canvas.commit()
                canvas.invalidate()
            elif action == "start":
                self.epoch += 1
                self.enabled, self.error = True, None
                self.camera_ready = False
                self.space_held = False
                self.calibrating = False
                if self.free_session is None or self.practice.recording:
                    session.resume()
                self.message = "Starting camera. Release the trigger before writing."
            elif action == "camera_start":
                self.epoch += 1
                self.enabled, self.error = True, None
                self.camera_ready = False
                self.space_held = False
                self.calibrating = False
                session.pause()
                self.message = "Starting camera for calibration."
            elif action in ("stop", "camera_stop"):
                self._interrupt_practice("camera_stopped")
                self.epoch += 1
                self.enabled, self.space_held = False, False
                self.calibrating = False
                self.owner = None
                session.pause()
                self.message = "Camera stopped. Your canvas is kept."
            elif action == "space":
                if not isinstance(payload.get("held"), bool):
                    raise ValueError("held must be true or false")
                self.space_held = payload["held"]
                if not self.space_held and c.trigger_mode == "space" and session.pen.state == State.WRITING:
                    session.apply(session.pen.update(True, False))
                    self._interrupt_practice("pen_up")
            elif action == "pause":
                self._interrupt_practice("paused")
                self.space_held = False
                session.pause()
                self.message = "Paused. Resume, release the trigger, then apply it again."
            elif action == "resume":
                if not self.enabled:
                    raise ValueError("Start the camera first")
                if self.calibrating:
                    raise ValueError("Finish or cancel calibration first")
                if self.free_session is not None and not self.practice.recording:
                    raise ValueError("Retry this exercise or choose the next one.")
                session.resume()
                self.message = "Release the trigger, then apply it to write."
            elif action == "settings":
                values = {k: payload[k] for k in ("pen_finger", "trigger_mode", "mirror", "beta") if k in payload}
                if "mirror" in values and not isinstance(values["mirror"], bool):
                    raise ValueError("mirror must be a boolean")
                candidate = replace(c, **values).validate()
                if self.profile and candidate.pen_finger != "index":
                    raise ValueError("Your personal profile tracks your index fingertip.")
                self._save_settings(candidate)
                self.tuning_report = {}
                session.interrupt()
                self.space_held = False
                for key in values:
                    setattr(c, key, getattr(candidate, key))
                if self.calibrating:
                    self.wizard = CalibrationWizard(c)
                self.message = "Settings updated. Release the trigger before writing."
            elif action in ("clear", "undo", "redo", "save"):
                session.interrupt()
                if action == "save":
                    target = Path(c.output)
                    if self.profile:
                        target = target.with_name(f"ink-{uuid4().hex}.png")
                    session.canvas.save(target)
                    self.message = f"Saved {target}"
                else:
                    getattr(session.canvas, action)()
                    self.message = {"clear": "Canvas cleared.", "undo": "Undone.", "redo": "Redone."}[action]
            elif action == "calibrate":
                if not self.camera_ready:
                    raise ValueError("Start the camera and wait for a preview first")
                session.pause()
                self.space_held = False
                self.calibrating = True
                self.wizard = CalibrationWizard(c)
                self.message = self.wizard.message
            elif action == "calibration_cancel":
                self.calibrating = False
                session.resume()
                self.message = "Calibration cancelled. Release the trigger before writing."
            elif action == "calibration_next":
                if not self.calibrating:
                    raise ValueError("Start calibration first")
                if self.wizard.step == CalibrationStep.REACH:
                    self.wizard.finish_trace()
                elif self.wizard.step == CalibrationStep.SAVE:
                    tuned = self.wizard.save()
                    c.reach_box, c.min_cutoff = tuned.reach_box, tuned.min_cutoff
                    self._save_settings(c)
                    self.tuning_report = {}
                    session.filter.reset()
                    self.calibrating = False
                    session.resume()
                else:
                    raise ValueError("Complete acquisition and the steady hold first")
                self.message = self.wizard.message
            else:
                raise ValueError("Unknown command")

    def preview_jpeg(self):
        with self.preview_lock:
            with self.lock:
                if not self.enabled or not self.camera_ready or self.frame is None:
                    return None
                epoch = self.epoch
                if self.preview_epoch == epoch and self.clock()-self.preview_time < .125:
                    return self.preview_cache
                frame, tip_xy, c = self.frame, self.tip_xy, self.config
                box = c.calibration_guide if self.calibrating and self.wizard.step in (CalibrationStep.ACQUIRE, CalibrationStep.HOLD) else c.reach_box
                x0,y0 = preview_point(box[:2],c.mirror); x1,y1 = preview_point(box[2:],c.mirror)
            h,w = frame.shape[:2]; w2 = min(w,c.preview_width,480); h2 = max(1,round(h*w2/w))
            image = cv2.resize(frame,(w2,h2),interpolation=cv2.INTER_AREA)
            xy = lambda x,y: (round(x*(w2-1)),round(y*(h2-1)))
            cv2.rectangle(image,xy(x0,y0),xy(x1,y1),(90,190,80),1)
            if tip_xy is not None: cv2.circle(image,xy(*tip_xy),4,(75,182,95),-1,cv2.LINE_AA)
            ok, encoded = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,62])
            self.preview_cache = encoded.tobytes() if ok else None
            self.preview_time, self.preview_epoch = self.clock(), epoch
            return self.preview_cache

    def snapshot(self, known=None):
        with self.lock:
            c = self.config
            canvas = self.session.canvas
            if not self.space_held: canvas.tick()
            vectors = canvas.payload(known)
            practice_state = None
            if self.free_session is not None:
                practice_state = self.practice.state()
                practice_state["targets"] = [{key: target[key] for key in ("id", "stage", "text")}
                                             for target in self.practice.curriculum]
            return dict(state=self.session.pen.state.value, reason=self.reason.value,
                        gate=self.gate_info,
                        profiles=self.profiles, profile=self.profile,
                        practice=practice_state,
                        tuning=dict(busy=self.tuning_busy, message=self.tuning_report.get("message", ""),
                                    can_apply=bool(self.tuning_report.get("recommended")),
                                    can_restore=bool(self.profile_settings and self.profile_settings.previous_settings)),
                        practice_count=self.practice.saved_count if self.practice else 0,
                        enabled=self.enabled, camera_ready=self.camera_ready, error=self.error,
                        message=self.message, frame_count=self.frame_count, fps=round(self.fps, 1), inference_ms=round(self.detect_ms,1), lock_wait_ms=round(self.wait_ms,1),
                        latency_ms=round((self.clock() - self.last_frame) * 1000) if self.last_frame is not None else None,
                        trigger=c.trigger_mode, finger=c.pen_finger, mirror=c.mirror, beta=c.beta,
                        width=c.canvas_width, height=c.canvas_height, strokes=len(self.session.canvas.strokes),
                        can_undo=bool(self.session.canvas.strokes or self.session.canvas.active),
                        can_redo=bool(self.session.canvas.redo_strokes), calibrating=self.calibrating,
                        owner=self.owner, preview='/api/preview.jpg' if self.enabled and self.camera_ready else None,
                        cursor=canvas.pad([self.session.cursor])[0] if self.session.cursor is not None else None,
                        ink_color='#%02x%02x%02x' % tuple(reversed(c.ink_bgr)), **vectors,
                        recognizer=dict(
                            name=self.provider.name if self.provider else "none",
                            available=self.provider.available()[0] if self.provider else False,
                            reason=self.provider.available()[1] if self.provider else self.provider_unavailable_reason
                        ),
                        calibration_step=self.wizard.step.value if self.calibrating else None,
                        poll_ms=c.browser_poll_ms, heartbeat_ms=c.browser_heartbeat_ms)

    def png(self):
        with self.lock:
            return encoded_image(self.session.canvas.render())

    def _run(self):
        detector = capture = None
        last_processed = self.clock()
        try:
            while not self.stop_event.wait(self.config.ui_poll_ms / 1000):
                with self.lock:
                    self.check_browser()
                    enabled = self.enabled
                    epoch = self.epoch
                if not enabled:
                    if capture is not None:
                        capture.close(self.config.capture_join_seconds)
                        capture = None
                    with self.lock:
                        self.active_capture = None
                        self.camera_ready, self.fps = False, 0.0
                    continue
                try:
                    if detector is None:
                        detector = self.detector_factory(self.config)
                    if capture is None:
                        capture = self.capture_factory(self.config.camera).start()
                        with self.lock:
                            self.active_capture = capture
                            self.tracker = HandTracker(self.config)
                            self.last_frame = self.clock()
                    if capture.error:
                        raise RuntimeError(capture.error)
                    packet = capture.take()
                    if packet is None:
                        with self.lock:
                            if self.enabled and self.last_frame is not None and epoch == self.epoch and (self.clock() - self.last_frame) * 1000 > self.config.stale_ms:
                                track = self.tracker.invalid(Reason.STALE, self.last_frame, self.clock())
                                self.reason, self.fps = track.reason, 0.0
                                if self.calibrating:
                                    self.wizard.update(track)
                                    self.message = self.wizard.message
                                if self.free_session is not None:
                                    if self.session.pen.state != State.SUSPENDED:
                                        self._interrupt_practice("stale_frame")
                                    self.session.update(track, self.space_held)
                                    self.tip_xy = None
                                else:
                                    self._observe_track(track)
                        continue
                    timestamp, frame = packet
                    # Inference deliberately runs outside the session lock so
                    # key-up, blur and stop commands remain responsive.
                    stale = (self.clock() - timestamp) * 1000 > self.config.stale_ms
                    inference_start = self.clock()
                    detections = None if stale else detector.detect(frame, timestamp)
                    inference_done = self.clock()
                    with self.lock:
                        self.check_browser()
                        if not self.enabled or self.epoch != epoch:
                            continue
                        now = self.clock()
                        self.detect_ms = (inference_done-inference_start)*1000
                        self.wait_ms = (now-inference_done)*1000
                        track = (self.tracker.invalid(Reason.STALE, timestamp, now) if detections is None
                                 else self.tracker.update(detections, timestamp, now))
                        self.frame_count += 1
                        self.frame, self.last_frame = frame, timestamp
                        self.camera_ready = True
                        self.reason = track.reason
                        if self.calibrating:
                            self.wizard.update(track)
                            self.message = self.wizard.message
                        self._observe_track(track)
                        self.fps = 1 / max(now - last_processed, np.finfo(float).eps)
                        last_processed = now
                except Exception as exc:
                    with self.lock:
                        self._interrupt_practice("camera_error")
                        self.enabled, self.camera_ready, self.space_held = False, False, False
                        self.session.pause()
                        self.error = str(exc)
                        self.message = f"Camera unavailable: {exc}"
        finally:
            if capture is not None:
                capture.close(self.config.capture_join_seconds)
            if detector is not None:
                detector.close()


ROUTE_GROUPS = {
    "A": {
        "/",
        "/api/state",
        "/api/gate",
        "/api/fonts",
        "/favicon.ico",
        "/typography.js",
        "/airwrite/typography.js",
        "/wizard.js",
        "/airwrite/wizard.js",
        "/wizard.css",
        "/airwrite/wizard.css",
    },
    "B": {
        "/api/preview.jpg",
        "/api/calibration/state",
        "/api/calibration/command",
    },
    "C": {
        "/api/ink.png",
        "/api/diagram",
        "/api/recognize",
    }
}

COMMAND_GROUPS = {
    "A": {
        "heartbeat",
        "profile_create", "profile_list", "profile_select",
        "profile_rename", "profile_delete", "profile_export", "profile_import",
        "profile_rollback", "profile_delete_samples"
    },
    "B": {
        "camera_start", "camera_stop", "stop", "pause"
    },
    "C": {
        "space", "clear", "undo", "redo", "save",
        "edit_word_text", "align_toggle", "line_mode", "align_now",
        "commit_word", "word_complete", "view_mode", "typography_settings",
        "practice_start", "practice_save", "practice_retry", "practice_next",
        "practice_target", "practice_exit", "profile_fit", "profile_apply", "profile_restore",
        "calibrate", "calibration_cancel", "calibration_next", "resume", "settings"
    }
}


def make_server(runtime: WebRuntime, port: int):
    page = Path(__file__).with_name("web.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return  # Suppress per-frame HTTP access logs.

        def reply(self, status, content, content_type="application/json"):
            body = json.dumps(content).encode() if isinstance(content, dict) else content
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; font-src 'self' data:; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def local_request(self):
            port = self.server.server_port
            hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

        def do_GET(self):
            if not self.local_request():
                return self.reply(403, {"error": "Only local browser requests are accepted"})
            route = self.path.split("?", 1)[0]
            
            # Group A: Always allowed
            if route == "/":
                return self.reply(200, page, "text/html; charset=utf-8")
            if route == "/api/state":
                params = parse_qs(urlsplit(self.path).query)
                known = params.get('revision', [None])[0]
                client = params.get('client', [None])[0]
                with runtime.lock:
                    if client and (runtime.owner == client or runtime.owner is None):
                        runtime.last_contact = runtime.clock()
                return self.reply(200, runtime.snapshot(known))
            if route == "/api/gate":
                return self.reply(200, runtime.gate_info)
            if route in ("/typography.js", "/airwrite/typography.js"):
                js_file = Path(__file__).resolve().parent / "typography.js"
                return self.reply(200, js_file.read_bytes(), "application/javascript")
            if route in ("/wizard.js", "/airwrite/wizard.js"):
                js_file = Path(__file__).resolve().parent / "wizard.js"
                return self.reply(200, js_file.read_bytes(), "application/javascript")
            if route in ("/wizard.css", "/airwrite/wizard.css"):
                css_file = Path(__file__).resolve().parent / "wizard.css"
                return self.reply(200, css_file.read_bytes(), "text/css")
            if route.startswith("/assets/fonts/"):
                filename = route.split("/assets/fonts/", 1)[1]
                fonts_dir = (Path(__file__).resolve().parent.parent / "assets" / "fonts").resolve()
                font_file = (fonts_dir / filename).resolve()
                if fonts_dir in font_file.parents and font_file.is_file():
                    mime = "font/ttf" if filename.endswith(".ttf") else "font/woff2" if filename.endswith(".woff2") else "application/octet-stream"
                    return self.reply(200, font_file.read_bytes(), mime)
                else:
                    return self.reply(404, {"error": "Font not found"})
            if route == "/api/fonts":
                fonts_dir = Path(__file__).resolve().parent.parent / "assets" / "fonts"
                available = [
                    {"family": f.family, "filename": f.filename, "license_status": f.license_status}
                    for f in list_available_fonts(fonts_dir)
                ]
                return self.reply(200, {"fonts": available})
            if route == "/favicon.ico":
                return self.reply(204, b"", "image/x-icon")
                
            # Group B: Calibration / Camera
            if route == "/api/preview.jpg":
                with runtime.lock:
                    if runtime.owner:
                        runtime.last_contact = runtime.clock()
                image = runtime.preview_jpeg()
                return self.reply(200 if image else 204, image or b'', 'image/jpeg')
            if route == "/api/calibration/state":
                gate = runtime.gate_info
                return self.reply(200, {"ok": True, "active": False, "step": None, "gate": gate, "metrics": {}})
                
            # Group C: Board / Ink / Writing (Locked until READY)
            if route in ("/api/ink.png", "/api/diagram", "/api/recognize"):
                gate = runtime.gate_info
                if gate["state"] not in ("READY", "FULL_CAL_DONE"):
                    return self.reply(423, {"error": "Locked: calibration required", **gate})
                if route == "/api/ink.png":
                    return self.reply(200, runtime.png(), "image/png")
                else:
                    return self.reply(200, {"ok": True, "state": gate["state"]})
                    
            # Unknown routes default to LOCKED
            gate = runtime.gate_info
            return self.reply(423, {"error": f"Route '{route}' locked: unknown route", **gate})

        def drain_body(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= 65536:
                    self.rfile.read(length)
            except Exception:
                pass

        def do_POST(self):
            # Custom header + no CORS blocks cross-origin form/fetch mutations;
            # Host validation also prevents DNS-rebinding to this local service.
            if not self.local_request() or self.headers.get("X-Airwrite") != "1":
                self.drain_body()
                return self.reply(403, {"error": "Only local application controls are accepted"})
            route = self.path.split("?", 1)[0]
            
            # Group B POST route
            if route == "/api/calibration/command":
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length)) if length > 0 else {}
                gate = runtime.gate_info
                return self.reply(200, {"ok": True, "gate": gate})

            # Group C POST routes
            if route in ("/api/diagram", "/api/recognize"):
                gate = runtime.gate_info
                if gate["state"] not in ("READY", "FULL_CAL_DONE"):
                    return self.reply(423, {"error": "Locked: calibration required", **gate})
                return self.reply(200, {"ok": True, "state": gate["state"]})

            if route != "/api/command":
                gate = runtime.gate_info
                return self.reply(423, {"error": f"Route '{route}' locked: unknown route", **gate})

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("A JSON object is required")
                action = payload.get("action")
                gate = runtime.gate_info
                
                # Check compatibility alias for 'start'
                if action == "start":
                    if gate["state"] in ("READY", "FULL_CAL_DONE"):
                        runtime.command(payload)
                    elif runtime.profile is not None:
                        runtime.command(dict(payload, action="camera_start"))
                    else:
                        return self.reply(423, {"error": "Action 'start' requires active profile", **gate})
                    return self.reply(200, {"ok": True})

                if action in COMMAND_GROUPS["A"]:
                    runtime.command(payload)
                elif action in COMMAND_GROUPS["B"]:
                    if runtime.profile is None:
                        return self.reply(423, {"error": f"Action '{action}' requires active profile", **gate})
                    runtime.command(payload)
                elif action in COMMAND_GROUPS["C"]:
                    if gate["state"] not in ("READY", "FULL_CAL_DONE"):
                        return self.reply(423, {"error": f"Action '{action}' locked: calibration required", **gate})
                    runtime.command(payload)
                else:
                    return self.reply(423, {"error": f"Command '{action}' locked: unknown command", **gate})
                    
                self.reply(200, {"ok": True})
            except PermissionError as exc:
                self.reply(409, {"error": str(exc)})
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.reply(400, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(config: Config, port: int, open_browser=False) -> int:
    runtime = WebRuntime(config)
    try:
        server = make_server(runtime, port)
    except OSError as exc:
        print(f"Cannot start localhost:{port}: {exc}. Choose another --port.", flush=True)
        return 1
    runtime.start()
    url = f"http://localhost:{server.server_port}"
    print(f"Airwrite ready at {url} â€” camera starts from the page. Ctrl+C stops the server.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Local server stopped.", flush=True)
    finally:
        server.server_close()
        runtime.close()
    return 0
