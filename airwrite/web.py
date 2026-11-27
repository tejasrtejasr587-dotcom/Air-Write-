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
import logging
from pathlib import Path
import threading
import time
from uuid import uuid4
import webbrowser
import cv2
import numpy as np
from .config import Config
from core.calibration_errors import (
    ERROR_HINTS,
    classify_camera_error,
    classify_tracker_error,
    error_payload,
    extract_error_code,
)
from core.camera_devices import (
    choose_default_camera,
    enumerate_cameras,
    resolve_camera,
    selector_from_fingerprint,
)
from core.calibration_wizard import CalState, CalibrationStateMachine
from core.dataset import (
    ConsentRequiredError,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    FINGER_LANDMARK_MAP,
    RecorderPhase,
    SelfReportedFields,
    audit_session_qc,
    build_replay_payload,
    build_session_plan,
    compute_dataset_dashboard,
    load_dataset_config,
    new_pseudonymous_writer_id,
)
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage
from core.web_practice import WebPractice
from core.dual_view import (
    WindowsInkProvider,
    RecognitionStatus,
    RecognizerRegistry,
    RecognitionScheduler,
    ViewMode,
    WordGeometry,
)
from core.line_aligner import Mark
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
    def __init__(self, config: Config, clock=time.monotonic, wall_clock=time.time,
                 detector_factory=MediaPipeDetector, capture_factory=LatestFrameCapture,
                 profile_library=None, camera_enumerator=None,
                 dataset_root=None, dataset_config=None):
        self.config, self.clock, self.wall_clock = config, clock, wall_clock
        self.detector_factory, self.capture_factory = detector_factory, capture_factory
        self.camera_enumerator = camera_enumerator
        if dataset_config is not None:
            self.dataset_config = dataset_config.validate()
        else:
            ds_cfg_file = getattr(config, "dataset_config_file", None)
            self.dataset_config = load_dataset_config(ds_cfg_file)
            if dataset_root is None and getattr(config, "dataset_data_root", None):
                self.dataset_config = replace(self.dataset_config, data_root=config.dataset_data_root).validate()
        resolved_ds_root = dataset_root if dataset_root is not None else self.dataset_config.resolved_data_root()
        self.dataset_storage = DatasetStorage(data_root=resolved_ds_root, config=self.dataset_config)
        self.session = InkSession(config, VectorCanvas(config, self.clock))
        self.session.pause()
        self.tracker = HandTracker(config)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True, name="airwrite-inference")
        self.capture_worker = threading.Thread(target=self._run_capture, daemon=True, name="airwrite-capture-pump")
        self.preview_worker = threading.Thread(target=self._run_preview, daemon=True, name="airwrite-preview")
        self.enabled = False
        self.camera_ready = False
        self.space_held = False
        self.owner = None
        self.last_contact = self.clock()
        self.last_frame = None
        self.frame = None
        self.raw_lock = threading.Lock()
        self.raw_seq = 0
        self.raw_frame = None
        self.raw_timestamp = None
        self.preview_event = threading.Event()
        self.preview_lock = threading.Lock()
        self.preview_cache = None
        self.preview_width = None
        self.preview_height = None
        self.preview_encode_ms = None
        self.preview_revision = 0
        self.preview_epoch = -1
        self.preview_time = float('-inf')
        self.frame_count = 0
        self.fps = self.detect_ms = self.wait_ms = 0.0
        self.reason = Reason.NO_HAND
        self.calibrating = False
        self.calibration = CalibrationStateMachine(config, clock=self.clock)
        self.wizard = self.calibration.wizard
        self.tracker_error: dict | None = None
        self.message = "Start your camera, then release and apply the drawing trigger."
        self.error = None
        self.last_capture_fingerprint: dict | None = None
        self._open_holder = None
        self._open_epoch = -1
        self.capture_wake = threading.Event()
        self.base_config = replace(config)
        self.library = profile_library if profile_library is not None else ProfileLibrary()
        self.profiles = self.library.list_profiles()
        self.profile = None
        self.profile_settings = None
        self.practice = None
        self.collect: DatasetRecorder | None = None
        self.collect_free_session = None
        self.tuning_busy = False
        self.tuning_report = {}
        self.free_session = None
        self.canvases = {}
        self.tip_xy = None
        self.active_capture = None
        self.epoch = 0
        self.available_cameras: list[dict] = []
        self.selected_camera: dict | None = None
        self.camera_selector: dict | None = self._initial_selector_from_config(config)
        self.camera_error: dict | None = None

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

        if (self.camera_enumerator is not None or self.config.auto_select_camera
                or self.config.camera_device_id or self.config.camera_name):
            self._refresh_and_resolve_camera_locked(force=True)

    @staticmethod
    def _initial_selector_from_config(config: Config) -> dict | None:
        if getattr(config, "camera_device_id", None) or getattr(config, "camera_name", None):
            return {
                "device_id": getattr(config, "camera_device_id", None),
                "name": getattr(config, "camera_name", None),
                "index": config.camera,
                "selected_by_user": True,
            }
        if getattr(config, "camera_explicit", False):
            return {"index": config.camera, "selected_by_user": True}
        return None

    def _can_enumerate_cameras(self, allow_live_enumeration: bool = False) -> bool:
        return bool(
            allow_live_enumeration
            or self.camera_enumerator is not None
            or self.config.auto_select_camera
            or self.config.camera_device_id
            or self.config.camera_name
        )

    def _refresh_and_resolve_camera_locked(self, force: bool = False, allow_live_enumeration: bool = False):
        if not self._can_enumerate_cameras(allow_live_enumeration=allow_live_enumeration):
            return None
        if not force and self.available_cameras and self.selected_camera is not None:
            return None
        devices = enumerate_cameras(self.camera_enumerator)
        self.available_cameras = [d.to_dict() for d in devices]
        if getattr(self.base_config, "camera_explicit", False):
            active_sel = self._initial_selector_from_config(self.base_config)
            explicit_idx = not (getattr(self.base_config, "camera_device_id", None)
                                or getattr(self.base_config, "camera_name", None))
        else:
            active_sel = self.camera_selector
            explicit_idx = False
        res = resolve_camera(
            devices,
            selector=active_sel,
            preferred_index=self.config.camera,
            explicit_index=explicit_idx,
        )
        if res.error_code or res.device is None:
            self.camera_error = error_payload(res.error_code or "CAMERA_NOT_FOUND", res.error_detail)
            if active_sel:
                self.selected_camera = {
                    "device_id": active_sel.get("device_id"),
                    "instance_key": active_sel.get("instance_key"),
                    "name": active_sel.get("name") or active_sel.get("camera_name"),
                    "index": active_sel.get("index"),
                    "missing": True,
                    "selected_by_user": bool(active_sel.get("selected_by_user")),
                }
            else:
                self.selected_camera = None
            return res

        self.camera_error = None
        self.config.camera = res.index
        self.config.camera_device_id = res.device.device_id
        self.config.camera_name = res.device.name
        self.session.config.camera = res.index
        self.selected_camera = dict(
            res.device.to_dict(),
            matched_by=res.matched_by,
            selected_by_user=bool((active_sel or {}).get("selected_by_user")),
        )
        if active_sel is not None:
            self.camera_selector = res.device.to_selector(selected_by_user=bool(active_sel.get("selected_by_user")))
        self.calibration.config = self.config
        return res

    def camera_catalog(self, refresh: bool = False) -> dict:
        with self.lock:
            if refresh or not self.available_cameras:
                if not (self.enabled or self.calibrating):
                    self._refresh_and_resolve_camera_locked(force=True, allow_live_enumeration=True)
                elif not self.available_cameras:
                    devices = enumerate_cameras(self.camera_enumerator)
                    self.available_cameras = [d.to_dict() for d in devices]
            return {
                "ok": True,
                "cameras": list(self.available_cameras),
                "selected": dict(self.selected_camera) if self.selected_camera else None,
                "error": dict(self.camera_error) if self.camera_error else None,
                "camera": self._camera_status_locked(),
            }

    def _camera_status_locked(self) -> dict:
        sel = self.selected_camera
        return {
            "index": self.config.camera,
            "device_id": sel.get("device_id") if sel else self.config.camera_device_id,
            "instance_key": sel.get("instance_key") if sel else None,
            "name": sel.get("name") if sel else self.config.camera_name,
            "is_virtual": sel.get("is_virtual") if sel else None,
            "kind": sel.get("kind") if sel else None,
            "missing": bool(sel.get("missing")) if sel else False,
            "selected_by_user": bool(sel.get("selected_by_user")) if sel else False,
            "error": dict(self.camera_error) if self.camera_error else None,
        }

    def _capture_fingerprint_locked(self, capture=None, frame=None) -> dict:
        width = getattr(capture, "actual_width", frame.shape[1] if frame is not None else self.config.camera_width)
        height = getattr(capture, "actual_height", frame.shape[0] if frame is not None else self.config.camera_height)
        fps = getattr(capture, "actual_fps", 30.0)
        fp = {
            "camera_id": self.config.camera,
            "width": width,
            "height": height,
            "fps": fps,
            "mode": getattr(self.config, "tracking_mode", "HAND"),
        }
        sel = self.selected_camera
        if sel:
            if sel.get("device_id"):
                fp["device_id"] = sel["device_id"]
            if sel.get("instance_key"):
                fp["instance_key"] = sel["instance_key"]
            if sel.get("name"):
                fp["camera_name"] = sel["name"]
            if sel.get("is_virtual") is not None:
                fp["is_virtual"] = bool(sel["is_virtual"])
        elif self.config.camera_device_id or self.config.camera_name:
            if self.config.camera_device_id:
                fp["device_id"] = self.config.camera_device_id
            if self.config.camera_name:
                fp["camera_name"] = self.config.camera_name
        return fp

    def current_fingerprint(self) -> dict:
        cap = getattr(self, "active_capture", None) or self.last_capture_fingerprint
        if isinstance(cap, dict):
            return dict(cap)
        return self._capture_fingerprint_locked(capture=cap)

    def _writer_id_locked(self) -> str | None:
        if self.profile is None or self.profile_settings is None:
            return None
        wid = getattr(self.profile_settings, "dataset_writer_id", None)
        if wid:
            return str(wid)
        return new_pseudonymous_writer_id(self.profile["id"])

    def dataset_consent_state(self) -> dict:
        with self.lock:
            cfg = self.dataset_config
            ver = cfg.consent_version
            from core.dataset.privacy import get_consent_text
            consent_text = get_consent_text(ver)
            wid = self._writer_id_locked()
            if wid is None:
                return {
                    "consent_version": ver,
                    "consent_text": consent_text,
                    "writer_id": None,
                    "accepted": False,
                    "revoked": False,
                    "recording_allowed": False,
                    "timestamp": None,
                    "self_reported": SelfReportedFields().to_dict(),
                    "session_count": 0,
                    "blocked_reason": "NO_PROFILE",
                }
            record = None
            try:
                record = self.dataset_storage.load_consent(wid)
            except Exception:
                record = None
            active = bool(record is not None and record.is_active())
            sessions = self.dataset_storage.list_sessions(writer_id=wid)
            return {
                "consent_version": ver,
                "consent_text": consent_text,
                "writer_id": wid,
                "accepted": bool(record and record.accepted),
                "revoked": bool(record and record.revoked),
                "recording_allowed": active,
                "timestamp": record.timestamp if record else None,
                "self_reported": record.self_reported.to_dict() if record else SelfReportedFields().to_dict(),
                "session_count": len(sessions),
                "blocked_reason": None if active else "CONSENT_REQUIRED",
            }

    def require_dataset_recording(self) -> str:
        with self.lock:
            wid = self._writer_id_locked()
            if wid is None:
                raise ConsentRequiredError("CONSENT_REQUIRED: Create or select a profile first.")
            self.dataset_storage.require_consent(wid)
            return wid

    def _dataset_recognizer(self, use_recognizer: bool = False):
        if not use_recognizer or self.provider is None:
            return None
        if callable(self.provider) and not hasattr(self.provider, "recognize"):
            return self.provider
        avail_fn = getattr(self.provider, "available", None)
        if callable(avail_fn):
            ok, _reason = avail_fn()
            if not ok:
                return None
        provider = self.provider

        def _recognize(strokes: list[list[tuple[float, float]]]) -> str | None:
            pts = [p for s in strokes for p in s]
            if not pts:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            left, right = float(min(xs)), float(max(xs))
            top, bottom = float(min(ys)), float(max(ys))
            marks = [
                Mark(
                    id=i,
                    raw_points=tuple((float(x), float(y)) for x, y in stroke),
                    word_id=1,
                    accent=False,
                    is_dot=len(stroke) < 2,
                    ended=0.0,
                )
                for i, stroke in enumerate(strokes)
                if stroke
            ]
            if not marks:
                return None
            geom = WordGeometry(
                word_id=1,
                stroke_ids=tuple(m.id for m in marks),
                bbox=(left, top, right, bottom),
                baseline_y=bottom,
                x_height_px=max(1.0, (bottom - top) * 0.6),
                ink_width_px=max(1.0, right - left),
                geometry_version=1,
            )
            res = provider.recognize(geom, marks)
            if res.status in (RecognitionStatus.OK, RecognitionStatus.LOW_CONFIDENCE) and res.best_text:
                return str(res.best_text)
            return None

        return _recognize

    def dataset_dashboard(self, include_synthetic: bool = True, use_recognizer: bool = False) -> dict:
        rec = self._dataset_recognizer(use_recognizer=use_recognizer)
        data = compute_dataset_dashboard(
            data_root=self.dataset_storage.root,
            config=self.dataset_config,
            include_synthetic=bool(include_synthetic),
            recognizer=rec,
        )
        data["ok"] = True
        return data

    def dataset_replay(
        self,
        writer_id: str,
        session_id: str,
        sample_id: str,
        *,
        finger: str = "index",
        use_recognizer: bool = False,
    ) -> dict:
        if not writer_id or not session_id or not sample_id:
            raise ValueError("writer_id, session_id, and sample_id are required")
        sess = self.dataset_storage.load_session(writer_id, session_id)
        rec = self._dataset_recognizer(use_recognizer=use_recognizer)
        payload = build_replay_payload(sess, sample_id, finger=finger, recognizer=rec)
        payload["ok"] = True
        return payload

    @property
    def gate_info(self) -> dict:
        if not getattr(self.config, "enforce_access_gate", True):
            return {
                "state": "READY",
                "calibration_level": "FULL",
                "full_cal_locked": False,
                "missing_steps": [],
                "reason": "Access gate is disabled in configuration.",
                "stale": False,
                "assisted": False,
                "next_action": {"id": "open_board", "label": "Open Whiteboard"},
            }
        if self.profile is None or self.profile_settings is None:
            return {
                "state": "NO_PROFILE",
                "calibration_level": "NONE",
                "full_cal_locked": True,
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
                "calibration_level": "NONE",
                "full_cal_locked": True,
                "missing_steps": missing,
                "reason": "Short calibration required before using writing canvas.",
                "stale": False,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        # Check camera/mode fingerprint (prefer stable OS device identity over mutable index)
        cur_fp = self.current_fingerprint()
        cal_fp = short_cal.get("fingerprint", {})
        cal_ident = cal_fp.get("instance_key") or cal_fp.get("device_id")
        cur_ident = cur_fp.get("instance_key") or cur_fp.get("device_id")
        if cal_ident and cur_ident:
            fp_mismatch = (str(cal_ident).lower() != str(cur_ident).lower()) or any(
                cal_fp.get(k) != cur_fp.get(k) for k in ("width", "height", "mode") if k in cal_fp
            )
        else:
            fp_mismatch = any(
                cal_fp.get(k) != cur_fp.get(k)
                for k in ("camera_id", "device_id", "width", "height", "mode")
                if k in cal_fp and (k != "device_id" or cur_fp.get("device_id"))
            )
        if fp_mismatch:
            return {
                "state": "NEEDS_SHORT_CAL",
                "calibration_level": "NONE",
                "full_cal_locked": True,
                "missing_steps": ["recalibration_fingerprint_mismatch"],
                "reason": f"Camera/mode fingerprint mismatch (was {cal_fp}, now {cur_fp}). Short recalibration required.",
                "stale": True,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        # Check age
        cal_time = short_cal.get("timestamp", 0.0)
        age_days = (self.wall_clock() - cal_time) / 86400.0 if cal_time else 0.0
        max_age = getattr(self.config, "calibration_max_age_days", 30.0)
        if age_days > max_age and getattr(self.config, "enforce_calibration_age", True):
            return {
                "state": "NEEDS_SHORT_CAL",
                "calibration_level": "NONE",
                "full_cal_locked": True,
                "missing_steps": ["recalibration_expired"],
                "reason": f"Calibration expired ({age_days:.1f} days old > {max_age} days). Recalibration required.",
                "stale": True,
                "assisted": getattr(stored, "is_assisted", False),
                "next_action": {"id": "start_calibration", "label": "Start Calibration"},
            }
        level = short_cal.get(
            "level",
            "FULL" if short_cal.get("steps_completed") == ["S0", "S1", "S2", "S3", "S4", "S5", "S6"] else "BASIC",
        )
        # Check full calibration (locked while level == "BASIC" or assisted)
        full_cal = getattr(stored, "full_calibration", None)
        if full_cal and full_cal.get("passed") and not getattr(stored, "is_assisted", False) and level == "FULL":
            return {
                "state": "FULL_CAL_DONE",
                "calibration_level": level,
                "full_cal_locked": False,
                "missing_steps": [],
                "reason": "Full calibration complete. Personalization features unlocked.",
                "stale": age_days > max_age,
                "assisted": False,
                "next_action": {"id": "open_board", "label": "Open Whiteboard"},
            }
        locked_reason = (
            "Basic calibration only. Full short calibration (S0 to S6) is not available yet."
            if level == "BASIC"
            else (
                "Assisted mode locks full personalization."
                if getattr(stored, "is_assisted", False)
                else "Complete full short calibration to unlock personalization."
            )
        )
        return {
            "state": "READY",
            "calibration_level": level,
            "full_cal_locked": True,
            "full_calibration_reason": locked_reason,
            "missing_steps": [],
            "reason": "Basic calibration ready." if level == "BASIC" else "Profile calibrated and ready.",
            "stale": age_days > max_age,
            "assisted": getattr(stored, "is_assisted", False),
            "next_action": {"id": "open_board", "label": "Open Whiteboard"},
        }

    def _on_recognition_result(self, word_id, state):
        with self.lock:
            pass

    def _clear_live_buffers_locked(self):
        self.frame = self.last_frame = self.tip_xy = None
        with self.raw_lock:
            self.raw_frame = self.raw_timestamp = None
            self.raw_seq += 1
        self.preview_cache = self.preview_width = self.preview_height = self.preview_encode_ms = None
        self.camera_ready = False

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
        self._clear_live_buffers_locked()
        self.calibrating = self.space_held = False
        self.last_capture_fingerprint = None
        self.tracker_error = None
        saved_sel = selector_from_fingerprint(getattr(stored, "camera_fingerprint", None)) or selector_from_fingerprint(
            (getattr(stored, "short_calibration", None) or {}).get("fingerprint")
        )
        if getattr(self.base_config, "camera_explicit", False):
            self.camera_selector = self._initial_selector_from_config(self.base_config)
        else:
            self.camera_selector = saved_sel
        if self._can_enumerate_cameras():
            self._refresh_and_resolve_camera_locked(force=True)
        self.calibration = CalibrationStateMachine(self.config, clock=self.clock)
        self.wizard = self.calibration.wizard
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

    def _collect_command(self, action, payload):
        if self.profile is None or self.profile_settings is None:
            raise ValueError("INVALID_STATE: Create or select a profile before collecting dataset recordings.")
        wid = self.require_dataset_recording()
        if action in ("collect_start", "collect_resume"):
            if self.free_session is not None:
                raise ValueError("INVALID_STATE: Exit guided practice before starting Collect Data.")
            if self.collect is not None:
                return
            if self.calibrating or not self.enabled or not self.camera_ready:
                raise ValueError("CAMERA_NOT_LIVE: Start the camera and finish calibration before starting Collect Data.")
            if action == "collect_resume":
                sid = payload.get("session_id")
                if not sid:
                    sessions = self.dataset_storage.list_sessions(writer_id=wid)
                    if not sessions:
                        raise ValueError("INVALID_STATE: No previous dataset session found to resume.")
                    sessions.sort(key=lambda r: float(r.get("created_at", 0.0)))
                    sid = sessions[-1]["session_id"]
                recorder = DatasetRecorder.resume(
                    self.dataset_storage,
                    wid,
                    str(sid),
                    clock=self.clock,
                    wall_clock=self.wall_clock,
                )
                collect_cfg = recorder.app_config
            else:
                proto = str(payload.get("protocol_id", "PILOT")).upper()
                seed = int(payload.get("seed", 0))
                sess_idx = int(payload.get("session_index", len(self.dataset_storage.list_sessions(writer_id=wid))))
                trig = str(payload.get("trigger", self.dataset_config.trigger)).upper()
                dist_tag = str(payload.get("distance_tag", "normal"))
                light_tag = str(payload.get("lighting_tag", getattr(self.profile_settings, "lighting_tag", "normal")))
                dcfg = replace(
                    self.dataset_config,
                    trigger=trig,
                    hand=self.profile_settings.handedness,
                    mirror_state=bool(self.config.mirror),
                ).validate()
                plan = build_session_plan(
                    proto,
                    seed=seed,
                    session_index=sess_idx,
                    config=dcfg,
                    distance_tag=dist_tag,
                    lighting_tag=light_tag,
                )
                pen_finger = "index" if trig == "HOLD_SPACE" else self.config.pen_finger
                trig_mode = "space" if trig == "HOLD_SPACE" else "pinch"
                collect_cfg = replace(self.config, pen_finger=pen_finger, trigger_mode=trig_mode)
                fp = self._capture_fingerprint_locked()
                recorder = DatasetRecorder(
                    self.dataset_storage,
                    writer_id=wid,
                    plan=plan,
                    config=dcfg,
                    app_config=collect_cfg,
                    camera_fingerprint=fp,
                    hand=self.profile_settings.handedness,
                    mirror_state=bool(self.config.mirror),
                    distance_tag=dist_tag,
                    lighting_tag=light_tag,
                    clock=self.clock,
                    wall_clock=self.wall_clock,
                )
            self.session.interrupt()
            self.collect_free_session = self.session
            self.session = InkSession(collect_cfg, VectorCanvas(collect_cfg, self.clock, practice=True))
            self.session.resume()
            self.config = collect_cfg
            self.tracker = HandTracker(collect_cfg)
            self.collect = recorder
            self.message = f"Collect Data started ({recorder.plan.protocol_id}, session {recorder.session_id})."
        elif self.collect is None:
            raise ValueError("INVALID_STATE: Start Collect Data before sending collection commands.")
        elif action == "collect_exit":
            self._close_collect_locked()
            self.message = "Collect Data closed. Earlier samples were persisted safely."
        elif action == "collect_confirm":
            self.collect.confirm_sample()
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
        elif action == "collect_redo":
            self.collect.redo_sample()
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Sample reset for redo."
        elif action == "collect_discard":
            self.collect.discard_sample()
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Sample discarded and moved to next target."
        elif action == "collect_rest":
            self.collect.trigger_rest()
            self.session.pause()
            self.message = f"Rest break started ({self.collect.config.rest_s:.0f}s)."
        elif action == "collect_rest_done":
            self.collect.complete_rest(force=bool(payload.get("force", False)))
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Rest completed; continuing collection block."
        else:
            raise ValueError(f"UNKNOWN_COMMAND: Unknown collect action {action!r}")
        self.epoch += 1
        self.space_held = False

    def _close_collect_locked(self):
        if self.collect is not None:
            try:
                self.collect.close()
            except Exception as exc:
                logger.warning("Failed to flush dataset session on close: %s", exc)
            self.collect = None
        if self.collect_free_session is not None:
            self.session.pause()
            self.session = self.collect_free_session
            self.collect_free_session = None
            self.config = self.session.config
            self.tracker = HandTracker(self.config)
            if self.enabled:
                self.session.interrupt()
            else:
                self.session.pause()

    def _observe_track(self, track, frame_age_ms=0.0):
        self.tip_xy = track.point_xy if track.valid else None
        gate = self.gate_info
        if gate["state"] not in ("READY", "FULL_CAL_DONE") and self.free_session is None:
            return
        event = self.session.update(track, self.space_held)
        if self.free_session is not None and event is not None:
            self.practice.observe(track.timestamp, self.tip_xy,
                                  self.session.cursor if event.append else None,
                                  track.valid, track.reason.value, self.space_held, event.append)
        if self.collect is not None:
            prev_idx = self.collect._prompt_index
            self.collect.observe_frame(
                track,
                self.tracker.last_detection,
                space_held=self.space_held,
                frame_age_ms=frame_age_ms,
                measured_fps=self.fps if self.fps > 0 else None,
            )
            if self.collect._prompt_index != prev_idx:
                self.session.canvas.clear()

    def _interrupt_practice(self, reason):
        if self.free_session is not None:
            self.practice.interrupt(reason)
        if self.collect is not None and reason in ("camera_stopped", "server_stopped", "browser_disconnected", "camera_error", "tracker_error"):
            try:
                self.collect.flush()
            except Exception as exc:
                logger.warning("Failed to flush dataset recorder on %s: %s", reason, exc)

    def start(self):
        if not self.capture_worker.is_alive():
            self.capture_worker.start()
        if not self.preview_worker.is_alive():
            self.preview_worker.start()
        if not self.worker.is_alive():
            self.worker.start()

    def close(self):
        self.stop_event.set()
        self.preview_event.set()
        self.capture_wake.set()
        if hasattr(self, "scheduler") and self.scheduler is not None:
            self.scheduler.close()
        for t in (self.worker, self.capture_worker, self.preview_worker):
            if t.is_alive():
                t.join(timeout=self.config.capture_join_seconds * 2)
        with self.lock:
            self._release_capture_locked()
            self._interrupt_practice("server_stopped")
            self._close_collect_locked()

    def _release_capture_locked(self):
        cap = self.active_capture
        self.active_capture = None
        if cap is not None:
            try:
                cap.close(self.config.capture_join_seconds)
            except Exception:
                pass
            if hasattr(cap, "release"):
                try:
                    cap.release()
                except Exception:
                    pass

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
                if self.calibrating:
                    self.calibration.cancel()
                    self.calibrating = False
                self._release_capture_locked()
                self.message = "Browser disconnected. Start the camera again to continue."
            self.owner = None

    def command(self, payload):
        action, client = payload.get("action"), payload.get("client")
        if not isinstance(client, str) or not 1 <= len(client) <= 100:
            raise ValueError("A browser client ID is required")
        with self.lock:
            self._tick_calibration_watchdogs_locked()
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
                if self.enabled or self.free_session is not None or self.collect is not None or self.calibrating:
                    raise ValueError("Exit practice/collection and stop the camera before changing profiles.")
                if action == "profile_create":
                    fields = {k: payload[k] for k in ("handedness", "writing_language", "tracking_mode",
                                                      "preferred_pen_finger", "pen_trigger", "lighting_tag",
                                                      "notes", "camera_fingerprint") if k in payload}
                    if "camera_fingerprint" not in fields and self.selected_camera and not self.selected_camera.get("missing"):
                        fields["camera_fingerprint"] = self._capture_fingerprint_locked() | {
                            "selected_by_user": bool(self.selected_camera.get("selected_by_user"))
                        }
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
            elif action == "dataset_consent_accept":
                if self.profile is None or self.profile_settings is None:
                    raise ValueError("INVALID_STATE: Create or select a profile before saving dataset consent.")
                if not bool(payload.get("accepted")):
                    raise ConsentRequiredError("CONSENT_REQUIRED: Accept the consent statement to enable dataset recording.")
                wid = self._writer_id_locked()
                sr = SelfReportedFields.from_dict(payload.get("self_reported"))
                rec = self.dataset_storage.save_consent(
                    wid,
                    accepted=True,
                    consent_version=payload.get("consent_version") or self.dataset_config.consent_version,
                    timestamp=self.wall_clock(),
                    self_reported=sr,
                )
                if getattr(self.profile_settings, "dataset_writer_id", None) != wid:
                    self._save_settings(self.config, dataset_writer_id=wid)
                self.error = None
                self.message = f"Dataset consent v{rec.consent_version} saved for pseudonymous writer {wid}."
            elif action == "dataset_delete_my_data":
                if self.profile is None or self.profile_settings is None:
                    raise ValueError("INVALID_STATE: Select a profile before deleting dataset files.")
                if self.enabled or self.calibrating:
                    raise ValueError("INVALID_STATE: Stop the camera before deleting dataset files.")
                wid = self._writer_id_locked()
                result = self.dataset_storage.delete_writer(wid)
                self.error = None
                self.message = f"Deleted {result['files_removed']} dataset file(s) for writer {wid}."
            elif action == "dataset_sample_revise":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                sid = str(payload.get("session_id") or "").strip()
                smp_id = str(payload.get("sample_id") or "").strip()
                rev_action = str(payload.get("revision_action") or "").strip()
                if not wid or not sid or not smp_id or not rev_action:
                    raise ValueError("writer_id, session_id, sample_id, and revision_action are required")
                updated = self.dataset_storage.revise_sample_label(
                    wid,
                    sid,
                    smp_id,
                    action=rev_action,
                    corrected_text=payload.get("corrected_text"),
                    letter_boundaries=payload.get("letter_boundaries"),
                    note=str(payload.get("note") or ""),
                    timestamp=self.wall_clock(),
                )
                self.error = None
                self.message = f"Updated sample {updated.sample_id} ({rev_action.upper()})."
            elif isinstance(action, str) and action.startswith("practice_"):
                self._practice_command(action, payload.get("target_id"))
            elif isinstance(action, str) and action.startswith("collect_"):
                self._collect_command(action, payload)
            elif (self.free_session is not None or self.collect is not None) and action in ("settings", "calibrate", "clear", "undo", "redo", "save"):
                raise ValueError("Finish practice or Collect Data before editing the free-writing canvas or settings.")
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
            elif action == "camera_refresh":
                if self.enabled or self.calibrating or self.free_session is not None or self.collect is not None:
                    raise ValueError("INVALID_STATE: Stop the camera and exit practice/collection before refreshing cameras.")
                self._refresh_and_resolve_camera_locked(force=True, allow_live_enumeration=True)
                if self.camera_error:
                    self.error = f"[{self.camera_error['code']}] {self.camera_error['hint']}"
                    self.message = self.error
                else:
                    sel_label = self.selected_camera.get("label") if self.selected_camera else f"Camera #{c.camera}"
                    self.error = None
                    self.message = f"Found {len(self.available_cameras)} camera(s). Selected: {sel_label}."
            elif action == "camera_select":
                if self.enabled or self.calibrating or self.free_session is not None or self.collect is not None:
                    raise ValueError("INVALID_STATE: Stop the camera and finish practice/collection before switching cameras.")
                if not any(k in payload for k in ("device_id", "instance_key", "name", "index")):
                    raise ValueError("INVALID_STATE: Choose a camera device.")
                devices = enumerate_cameras(self.camera_enumerator)
                self.available_cameras = [d.to_dict() for d in devices]
                req_sel = {
                    "device_id": payload.get("device_id"),
                    "instance_key": payload.get("instance_key"),
                    "name": payload.get("name"),
                    "index": payload.get("index"),
                    "selected_by_user": True,
                }
                res = resolve_camera(devices, selector=req_sel)
                if res.error_code or res.device is None:
                    raise ValueError(f"CAMERA_NOT_FOUND: {res.error_detail or 'Selected camera not found.'}")
                dev = res.device
                self.camera_selector = dev.to_selector(selected_by_user=True)
                self.selected_camera = dict(dev.to_dict(), matched_by=res.matched_by, selected_by_user=True)
                self.camera_error = None
                self.config.camera = dev.index
                self.config.camera_device_id = dev.device_id
                self.config.camera_name = dev.name
                self.session.config.camera = dev.index
                self.last_capture_fingerprint = None
                self.tracker_error = None
                self.error = None
                self.calibration = CalibrationStateMachine(self.config, clock=self.clock)
                self.wizard = self.calibration.wizard
                if self.profile and self.profile_settings is not None:
                    prev_fp = dict(getattr(self.profile_settings, "camera_fingerprint", None) or {})
                    updated_fp = {
                        **prev_fp,
                        "camera_id": dev.index,
                        "device_id": dev.device_id,
                        "instance_key": dev.instance_key,
                        "camera_name": dev.name,
                        "is_virtual": dev.is_virtual,
                        "selected_by_user": True,
                    }
                    self._save_settings(self.config, camera_fingerprint=updated_fp)
                if dev.is_virtual:
                    self.message = f"Selected virtual camera: {dev.label}. If blank, choose a physical webcam."
                else:
                    self.message = f"Selected camera: {dev.label}."
            elif action == "start":
                err = self._resolve_for_capture_start_locked()
                if err is not None:
                    self._interrupt_practice("camera_error")
                    self.enabled = self.camera_ready = self.space_held = False
                    session.pause()
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    raise ValueError(f"{err['code']}: {err.get('detail') or err['hint']}")
                self.epoch += 1
                self._clear_live_buffers_locked()
                self.enabled, self.error, self.tracker_error = True, None, None
                self.space_held = False
                self.calibrating = False
                self._start_mode = "start"
                if self.collect is None and (self.free_session is None or (self.practice and self.practice.recording)):
                    session.resume()
                self.message = "Starting camera. Release the trigger before writing."
                self._kick_capture_locked()
            elif action == "camera_start":
                err = self._resolve_for_capture_start_locked()
                if err is not None:
                    self._interrupt_practice("camera_error")
                    self.enabled = self.camera_ready = self.space_held = False
                    session.pause()
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    raise ValueError(f"{err['code']}: {err.get('detail') or err['hint']}")
                self.epoch += 1
                self._clear_live_buffers_locked()
                self.enabled, self.error, self.tracker_error = True, None, None
                self.space_held = False
                self.calibrating = False
                self._start_mode = "camera_start"
                session.pause()
                self.message = "Starting camera..."
                self._kick_capture_locked()
            elif action in ("stop", "camera_stop"):
                self._interrupt_practice("camera_stopped")
                self.epoch += 1
                self.enabled, self.space_held = False, False
                if self.calibrating:
                    self.calibration.cancel()
                    self.calibrating = False
                self._release_capture_locked()
                self._clear_live_buffers_locked()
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
                if self.collect is not None and self.collect.state().get("phase") == RecorderPhase.REST.value:
                    self.collect.complete_rest()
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
                    self.calibration.config = c
                    self.calibration.retry()
                    self.wizard = self.calibration.wizard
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
            else:
                msg = f"UNKNOWN_COMMAND: Unknown command '{action}'"
                self.error = error_payload("UNKNOWN_COMMAND")["hint"]
                raise ValueError(msg)

    def _tick_calibration_watchdogs_locked(self):
        if self.calibrating:
            expired = self.calibration.tick_watchdog()
            if expired is not None:
                self.enabled = False
                self.camera_ready = False
                self.calibrating = False
                self.space_held = False
                self.epoch += 1
                self._release_capture_locked()
                err = self.calibration.error or error_payload(expired)
                self.error = f"[{err['code']}] {err['hint']}"
                self.message = self.error

    def calibration_state(self) -> dict:
        with self.lock:
            self._tick_calibration_watchdogs_locked()
            return self.calibration.snapshot(
                self.gate_info,
                tip_xy=self.tip_xy,
                tracker_error=self.tracker_error,
            )

    def _resolve_for_capture_start_locked(self) -> dict | None:
        if not self._can_enumerate_cameras():
            return None
        res = self._refresh_and_resolve_camera_locked(force=True)
        if res is not None and (res.error_code or res.index is None):
            return self.camera_error or error_payload("CAMERA_NOT_FOUND", res.error_detail)
        return None

    def _kick_capture_locked(self):
        if self.capture_worker.is_alive():
            self._open_epoch = self.epoch
            self._open_holder = self._open_capture_nonblocking(self.config.camera, self.epoch)
            self.capture_wake.set()
            return self._open_holder
        return None

    def calibration_command(self, payload: dict) -> dict:
        action = payload.get("action")
        client = payload.get("client")
        holder_to_wait = None
        with self.lock:
            if client is not None:
                if not isinstance(client, str) or not 1 <= len(client) <= 100:
                    raise ValueError("INVALID_STATE: A valid client ID is required")
                self.check_browser()
                if self.owner is not None and self.owner != client:
                    raise PermissionError("Another tab controls the camera. Close it before continuing here.")
                self.owner = client
                self.last_contact = self.clock()
            self._tick_calibration_watchdogs_locked()
            if action == "begin":
                res = self.calibration.begin()
                if not res.get("idempotent"):
                    err = self._resolve_for_capture_start_locked()
                    if err is not None:
                        self.calibration.fail(err["code"], err.get("detail"))
                        self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                        self.session.pause()
                        self.error = f"[{err['code']}] {err['hint']}"
                        self.message = self.error
                        res = {"ok": True, "idempotent": False, "state": CalState.FAILED.value}
                    else:
                        self.epoch += 1
                        self._clear_live_buffers_locked()
                        self.enabled = True
                        self.space_held = False
                        self.calibrating = True
                        self.error = None
                        self.tracker_error = None
                        self._start_mode = "calibration"
                        self.session.pause()
                        self.wizard = self.calibration.wizard
                        self.message = "Starting camera for calibration..."
                        holder_to_wait = self._kick_capture_locked()
                result = {**res}
            elif action == "cancel":
                res = self.calibration.cancel()
                self.epoch += 1
                self.enabled = False
                self.calibrating = False
                self.space_held = False
                self._release_capture_locked()
                self._clear_live_buffers_locked()
                self.owner = None
                self.session.pause()
                self.error = None
                self.message = "Calibration cancelled."
                return {**res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy)}
            elif action == "retry":
                res = self.calibration.retry()
                self._release_capture_locked()
                self._clear_live_buffers_locked()
                err = self._resolve_for_capture_start_locked()
                if err is not None:
                    self.calibration.fail(err["code"], err.get("detail"))
                    self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                    self.session.pause()
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    res = {"ok": True, "state": CalState.FAILED.value}
                else:
                    self.epoch += 1
                    self.enabled = True
                    self.calibrating = True
                    self.space_held = False
                    self.error = None
                    self.tracker_error = None
                    self._start_mode = "calibration"
                    self.session.pause()
                    self.wizard = self.calibration.wizard
                    self.message = "Retrying camera for calibration..."
                    holder_to_wait = self._kick_capture_locked()
                result = {**res}
            elif action == "next":
                res = self.calibration.next()
                return {"ok": True, "result": res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy)}
            elif action == "back":
                res = self.calibration.back()
                return {**res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy)}
            elif action == "apply":
                if not self.profile:
                    raise ValueError("GATE_LOCKED: An active profile is required before applying calibration.")
                fp = self.current_fingerprint()
                short_cal = self.calibration.build_short_calibration_record(fp, self.wall_clock())
                params = short_cal["applied_parameters"]
                candidate = replace(
                    self.config,
                    reach_box=tuple(params["reach_box"]),
                    min_cutoff=float(params["min_cutoff"]),
                    beta=float(params["beta"]),
                    d_cutoff=float(params["d_cutoff"]),
                ).validate()
                updated_fp = dict(fp, selected_by_user=bool((self.selected_camera or {}).get("selected_by_user")))
                self._save_settings(candidate, short_calibration=short_cal, camera_fingerprint=updated_fp)
                self.config.reach_box = candidate.reach_box
                self.config.min_cutoff = candidate.min_cutoff
                self.session.config.reach_box = candidate.reach_box
                self.session.config.min_cutoff = candidate.min_cutoff
                self.tuning_report = {}
                self.session.filter.reset()
                self.calibrating = False
                self.calibration.mark_applied(short_cal)
                self.last_capture_fingerprint = fp
                self.error = None
                self.message = "Basic calibration applied. Writing board unlocked."
                if self.enabled:
                    self.session.resume()
                return {
                    "ok": True,
                    "gate": self.gate_info,
                    "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy),
                }
            else:
                raise ValueError(f"UNKNOWN_COMMAND: Unknown calibration action '{action}'")
        if holder_to_wait is not None:
            holder_to_wait["done"].wait(timeout=0.02)
            self.capture_wake.set()
        with self.lock:
            result["calibration"] = self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy)
            return result

    def _encode_raw_preview(self, frame, config, epoch, seq, allow_fallback=False):
        t0 = self.clock()
        h, w = frame.shape[:2]
        max_w = min(int(getattr(config, "preview_max_width", 480)), int(getattr(config, "preview_width", 480)))
        w2 = min(w, max_w)
        h2 = max(1, round(h * w2 / w))
        image = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA) if (w2 != w or h2 != h) else frame
        quality = int(getattr(config, "preview_jpeg_quality", 62))
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        encode_ms = (self.clock() - t0) * 1000.0
        jpeg = encoded.tobytes() if ok else None
        with self.lock:
            if not self.enabled or self.epoch != epoch:
                return None
            self.preview_cache = jpeg
            self.preview_width = w2
            self.preview_height = h2
            self.preview_encode_ms = encode_ms
            self.preview_revision = max(self.preview_revision, seq)
            self.preview_epoch = epoch
            self.preview_time = self.clock()
            return self.preview_cache

    def preview_jpeg(self):
        with self.preview_lock:
            with self.lock:
                if not self.enabled:
                    return None
                if self.preview_cache is not None and self.preview_epoch == self.epoch:
                    if self.raw_seq == 0 or self.raw_seq == self.preview_revision or self.clock() - self.preview_time < 0.125:
                        return self.preview_cache
                raw = self.raw_frame if self.raw_frame is not None else (self.frame if self.camera_ready else None)
                if raw is None:
                    return None
                epoch = self.epoch
                seq = self.raw_seq
                c = self.config
            return self._encode_raw_preview(raw, c, epoch, seq, allow_fallback=True)

    def _run_preview(self):
        last_seq = -1
        last_epoch = -1
        while not self.stop_event.is_set():
            self.preview_event.wait(timeout=0.05)
            self.preview_event.clear()
            if self.stop_event.is_set():
                break
            with self.lock:
                enabled = self.enabled
                epoch = self.epoch
                c = self.config
                with self.raw_lock:
                    seq = self.raw_seq
                    raw = self.raw_frame
            if not enabled or raw is None:
                continue
            if seq == last_seq and epoch == last_epoch:
                continue
            with self.preview_lock:
                self._encode_raw_preview(raw, c, epoch, seq)
                last_seq = seq
                last_epoch = epoch

    def snapshot(self, known=None):
        with self.lock:
            self._tick_calibration_watchdogs_locked()
            c = self.config
            canvas = self.session.canvas
            if not self.space_held: canvas.tick()
            vectors = canvas.payload(known)
            practice_state = None
            if self.free_session is not None:
                practice_state = self.practice.state()
                practice_state["targets"] = [{key: target[key] for key in ("id", "stage", "text")}
                                             for target in self.practice.curriculum]
            if not self.enabled:
                preview_status = "OFF"
            elif self.preview_cache is not None or self.raw_frame is not None or (self.camera_ready and self.frame is not None):
                preview_status = "READY"
            elif self.calibration.state == CalState.FAILED:
                preview_status = "ERROR"
            else:
                preview_status = "WAITING_FIRST_FRAME"
            ts_ref = self.raw_timestamp if self.raw_timestamp is not None else self.last_frame
            frame_age_ms = max(0, round((self.clock() - ts_ref) * 1000)) if (self.enabled and ts_ref is not None) else None
            preview_meta = {
                "status": preview_status,
                "frame_age_ms": frame_age_ms,
                "width": self.preview_width if (self.enabled and preview_status == "READY") else None,
                "height": self.preview_height if (self.enabled and preview_status == "READY") else None,
                "encode_ms": round(self.preview_encode_ms, 2) if (self.enabled and self.preview_encode_ms is not None) else None,
                "revision": self.preview_revision,
            }
            gate = self.gate_info
            cal_state = self.calibration.snapshot(gate, tip_xy=self.tip_xy, tracker_error=self.tracker_error)
            return dict(state=self.session.pen.state.value, reason=self.reason.value,
                        gate=gate,
                        profiles=self.profiles, profile=self.profile,
                        practice=practice_state,
                        tuning=dict(busy=self.tuning_busy, message=self.tuning_report.get("message", ""),
                                    can_apply=bool(self.tuning_report.get("recommended")),
                                    can_restore=bool(self.profile_settings and self.profile_settings.previous_settings)),
                        practice_count=self.practice.saved_count if self.practice else 0,
                        enabled=self.enabled, camera_ready=self.camera_ready, error=self.error,
                        tracker_error=self.tracker_error,
                        message=self.message, frame_count=self.frame_count, fps=round(self.fps, 1), inference_ms=round(self.detect_ms,1), lock_wait_ms=round(self.wait_ms,1),
                        latency_ms=frame_age_ms if frame_age_ms is not None else (round((self.clock() - self.last_frame) * 1000) if self.last_frame is not None else None),
                        trigger=c.trigger_mode, finger=c.pen_finger, mirror=c.mirror, beta=c.beta,
                        width=c.canvas_width, height=c.canvas_height, strokes=len(self.session.canvas.strokes),
                        can_undo=bool(self.session.canvas.strokes or self.session.canvas.active),
                        can_redo=bool(self.session.canvas.redo_strokes), calibrating=self.calibrating,
                        owner=self.owner, preview=preview_meta,
                        calibration=cal_state,
                        camera=self._camera_status_locked(),
                        cameras=list(self.available_cameras),
                        dataset=self.dataset_consent_state(),
                        collect=self.collect.state() if self.collect is not None else None,
                        collect_sessions=(
                            self.dataset_storage.list_sessions(writer_id=self._writer_id_locked())
                            if self.profile is not None and self._writer_id_locked() else []
                        ),
                        cursor=canvas.pad([self.session.cursor])[0] if self.session.cursor is not None else None,
                        ink_color='#%02x%02x%02x' % tuple(reversed(c.ink_bgr)), **vectors,
                        recognizer=dict(
                            name=self.provider.name if self.provider else "none",
                            available=self.provider.available()[0] if self.provider else False,
                            reason=self.provider.available()[1] if self.provider else self.provider_unavailable_reason
                        ),
                        calibration_step=cal_state.get("step"),
                        poll_ms=c.browser_poll_ms, heartbeat_ms=c.browser_heartbeat_ms)

    def png(self):
        with self.lock:
            return encoded_image(self.session.canvas.render())

    def _open_capture_nonblocking(self, camera: int, epoch: int):
        holder = {"capture": None, "error": None, "done": threading.Event()}
        def _opener():
            try:
                cap_obj = self.capture_factory(camera)
                cap_obj.start()
                with self.lock:
                    if self.stop_event.is_set() or not self.enabled or self.epoch != epoch:
                        try:
                            cap_obj.close(self.config.capture_join_seconds)
                        except Exception:
                            pass
                        if hasattr(cap_obj, "release"):
                            try:
                                cap_obj.release()
                            except Exception:
                                pass
                        return
                    holder["capture"] = cap_obj
                    self.active_capture = cap_obj
            except Exception as exc:
                holder["error"] = exc
            finally:
                holder["done"].set()
        threading.Thread(target=_opener, daemon=True, name="airwrite-camera-opener").start()
        return holder

    def _run_capture(self):
        capture = None
        open_holder = None
        last_epoch = -1
        last_frame_clock = self.clock()
        seen_first_frame = False
        try:
            while not self.stop_event.is_set():
                self.capture_wake.wait(timeout=self.config.ui_poll_ms / 1000)
                self.capture_wake.clear()
                if self.stop_event.is_set():
                    break
                with self.lock:
                    self._tick_calibration_watchdogs_locked()
                    self.check_browser()
                    enabled = self.enabled
                    epoch = self.epoch
                    pre_holder = self._open_holder if self._open_epoch == epoch else None
                if not enabled or epoch != last_epoch:
                    if capture is not None:
                        capture.close(self.config.capture_join_seconds)
                        if hasattr(capture, "release"):
                            capture.release()
                        capture = None
                    open_holder = None
                    seen_first_frame = False
                    if not enabled:
                        with self.lock:
                            self.active_capture = None
                            self.camera_ready = False
                            self.fps = 0.0
                        last_epoch = epoch
                        continue
                if epoch != last_epoch:
                    last_epoch = epoch
                    open_holder = pre_holder if pre_holder is not None else self._open_capture_nonblocking(self.config.camera, epoch)
                    if not open_holder["done"].is_set():
                        continue
                if capture is None:
                    if open_holder is None:
                        open_holder = pre_holder if pre_holder is not None else self._open_capture_nonblocking(self.config.camera, epoch)
                    if not open_holder["done"].is_set():
                        continue
                    if open_holder["error"] is not None:
                        exc = open_holder["error"]
                        code = classify_camera_error(exc, getattr(exc, "code", None))
                        with self.lock:
                            if self.enabled and self.epoch == epoch:
                                self._interrupt_practice("camera_error")
                                self.enabled = self.camera_ready = self.space_held = False
                                self.session.pause()
                                err = error_payload(code, str(exc))
                                self.error = f"[{err['code']}] {err['hint']}"
                                self.message = self.error
                                if self.calibrating:
                                    self.calibration.fail(code, str(exc))
                                    self.calibrating = False
                        open_holder = None
                        continue
                    capture = open_holder["capture"]
                    if capture is None:
                        continue
                    with self.lock:
                        self.tracker = HandTracker(self.config)
                        self.last_frame = None
                err_msg = getattr(capture, "error", None)
                if err_msg:
                    code = classify_camera_error(err_msg, getattr(capture, "error_code", None))
                    with self.lock:
                        if self.enabled and self.epoch == epoch:
                            self._release_capture_locked()
                            capture = None
                            self._interrupt_practice("camera_error")
                            self.enabled = self.camera_ready = self.space_held = False
                            self.session.pause()
                            err = error_payload(code, str(err_msg))
                            self.error = f"[{err['code']}] {err['hint']}"
                            self.message = self.error
                            if self.calibrating:
                                self.calibration.fail(code, str(err_msg))
                                self.calibrating = False
                    continue
                if not getattr(capture, "opened", True):
                    continue
                with self.lock:
                    if self.enabled and self.epoch == epoch:
                        if self.calibrating:
                            self.calibration.on_camera_opened()
                        self.last_capture_fingerprint = self._capture_fingerprint_locked(capture)
                packet = capture.take()
                if packet is None:
                    continue
                timestamp, frame = packet
                try:
                    brightness = float(np.mean(frame)) if frame is not None else None
                except Exception:
                    brightness = None
                now = self.clock()
                with self.lock:
                    if not self.enabled or self.epoch != epoch:
                        continue
                    with self.raw_lock:
                        self.raw_seq += 1
                        self.raw_frame = frame
                        self.raw_timestamp = timestamp
                    self.frame = frame
                    self.last_frame = timestamp
                    self.camera_ready = True
                    self.frame_count += 1
                    self.last_capture_fingerprint = self._capture_fingerprint_locked(capture, frame)
                    if seen_first_frame:
                        self.fps = 1 / max(now - last_frame_clock, np.finfo(float).eps)
                    seen_first_frame = True
                    last_frame_clock = now
                    if self.calibrating:
                        self.calibration.on_first_frame(brightness=brightness)
                        self.message = self.calibration.wizard.message
                    elif self.message in ("Starting camera...", "Starting camera for calibration."):
                        self.message = "Camera ready. Preview is active."
                self.preview_event.set()
        finally:
            if capture is not None:
                capture.close(self.config.capture_join_seconds)

    def _run(self):
        detector = None
        last_seq = 0
        try:
            while not self.stop_event.wait(self.config.ui_poll_ms / 1000):
                with self.lock:
                    enabled = self.enabled
                    epoch = self.epoch
                    calibrating = self.calibrating
                    start_mode = getattr(self, "_start_mode", "start")
                    model_path = self.config.model
                if not enabled:
                    continue
                if detector is None:
                    try:
                        if self.detector_factory is MediaPipeDetector and not Path(model_path).is_file():
                            raise FileNotFoundError(f"Model file not found: {model_path}")
                        detector = self.detector_factory(self.config)
                        with self.lock:
                            self.tracker_error = None
                    except Exception as exc:
                        code = classify_tracker_error(exc)
                        err = error_payload(code, str(exc))
                        with self.lock:
                            self.tracker_error = err
                            if self.calibrating and self.enabled and self.epoch == epoch:
                                self.calibration.fail(code, str(exc))
                                self.enabled = self.camera_ready = self.space_held = self.calibrating = False
                                self.epoch += 1
                                self._release_capture_locked()
                                self.session.pause()
                                self.error = f"[{err['code']}] {err['hint']}"
                                self.message = self.error
                            elif start_mode == "start" and self.enabled and self.epoch == epoch:
                                self._interrupt_practice("tracker_error")
                                self.enabled = self.camera_ready = self.space_held = False
                                self.epoch += 1
                                self._release_capture_locked()
                                self.session.pause()
                                self.error = f"[{err['code']}] {exc}"
                                self.message = f"Camera unavailable: {exc}"
                        continue
                with self.raw_lock:
                    seq = self.raw_seq
                    frame = self.raw_frame
                    timestamp = self.raw_timestamp
                if seq == last_seq or frame is None or timestamp is None:
                    with self.lock:
                        if self.enabled and self.last_frame is not None and epoch == self.epoch and (self.clock() - self.last_frame) * 1000 > self.config.stale_ms:
                            track = self.tracker.invalid(Reason.STALE, self.last_frame, self.clock())
                            self.reason = track.reason
                            if self.calibrating:
                                self.calibration.on_track(track)
                                self.message = self.calibration.wizard.message
                            if self.free_session is not None:
                                if self.session.pen.state != State.SUSPENDED:
                                    self._interrupt_practice("stale_frame")
                                self.session.update(track, self.space_held)
                                self.tip_xy = None
                            else:
                                self._observe_track(track, frame_age_ms=float(self.config.stale_ms))
                    continue
                last_seq = seq
                # Inference runs outside self.lock and never blocks the capture or preview threads.
                stale = (self.clock() - timestamp) * 1000 > self.config.stale_ms
                inference_start = self.clock()
                try:
                    detections = None if stale else detector.detect(frame, timestamp)
                except Exception as exc:
                    err = error_payload("TRACKER_INIT_FAILED", str(exc))
                    with self.lock:
                        self.tracker_error = err
                    continue
                inference_done = self.clock()
                try:
                    brightness = float(np.mean(frame))
                except Exception:
                    brightness = None
                with self.lock:
                    if not self.enabled or self.epoch != epoch:
                        continue
                    now = self.clock()
                    self.detect_ms = (inference_done - inference_start) * 1000
                    self.wait_ms = (now - inference_done) * 1000
                    track = (self.tracker.invalid(Reason.STALE, timestamp, now) if detections is None
                             else self.tracker.update(detections, timestamp, now))
                    self.reason = track.reason
                    if self.calibrating:
                        self.calibration.on_track(track, brightness=brightness)
                        self.message = self.calibration.wizard.message
                    self._observe_track(track, frame_age_ms=max(0.0, (now - timestamp) * 1000.0))
        finally:
            if detector is not None:
                detector.close()


ROUTE_GROUPS = {
    "A": {
        "/",
        "/api/state",
        "/api/gate",
        "/api/cameras",
        "/api/dataset/consent",
        "/api/dataset/dashboard",
        "/api/dataset/replay",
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
        "camera_select", "camera_refresh",
        "dataset_consent_accept", "dataset_delete_my_data", "dataset_sample_revise",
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
        "collect_start", "collect_resume", "collect_confirm", "collect_redo",
        "collect_discard", "collect_rest", "collect_rest_done", "collect_exit",
        "resume", "settings"
    }
}

logger = logging.getLogger("airwrite.web")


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
            if route == "/api/cameras":
                params = parse_qs(urlsplit(self.path).query)
                refresh_flag = params.get("refresh", ["0"])[0] in ("1", "true", "yes")
                return self.reply(200, runtime.camera_catalog(refresh=refresh_flag))
            if route == "/api/dataset/consent":
                return self.reply(200, runtime.dataset_consent_state())
            if route == "/api/dataset/dashboard":
                params = parse_qs(urlsplit(self.path).query)
                inc_syn = params.get("include_synthetic", ["1"])[0].lower() not in ("0", "false", "no")
                use_rec = params.get("recognize", ["0"])[0].lower() in ("1", "true", "yes")
                return self.reply(200, runtime.dataset_dashboard(include_synthetic=inc_syn, use_recognizer=use_rec))
            if route == "/api/dataset/replay":
                params = parse_qs(urlsplit(self.path).query)
                wid = params.get("writer_id", [""])[0]
                sid = params.get("session_id", [""])[0]
                smp_id = params.get("sample_id", [""])[0]
                finger = params.get("finger", ["index"])[0]
                use_rec = params.get("recognize", ["0"])[0].lower() in ("1", "true", "yes")
                try:
                    return self.reply(
                        200,
                        runtime.dataset_replay(
                            wid,
                            sid,
                            smp_id,
                            finger=finger,
                            use_recognizer=use_rec,
                        ),
                    )
                except (FileNotFoundError, KeyError) as exc:
                    return self.reply(404, {"ok": False, "error": str(exc)})
                except ValueError as exc:
                    return self.reply(400, {"ok": False, "error": str(exc)})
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
                if image:
                    return self.reply(200, image, 'image/jpeg')
                cal = runtime.calibration_state()
                err = cal.get("error") or error_payload("PREVIEW_NO_FRAME")
                if cal.get("state") in ("IDLE", "STARTING_CAMERA", "WAITING_FIRST_FRAME"):
                    err = error_payload("PREVIEW_NO_FRAME")
                return self.reply(503, {"ok": False, "code": err["code"], "hint": err["hint"], "error": err["hint"]})
            if route == "/api/calibration/state":
                return self.reply(200, runtime.calibration_state())
                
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
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 65536:
                        raise ValueError("INVALID_STATE: Invalid request size")
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise ValueError("INVALID_STATE: A JSON object is required")
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    err = error_payload("INVALID_STATE", str(exc))
                    return self.reply(400, {"ok": False, **err, "error": str(exc)})
                gate = runtime.gate_info
                if getattr(runtime.config, "enforce_access_gate", True) and runtime.profile is None:
                    err = error_payload("GATE_LOCKED")
                    return self.reply(423, {"ok": False, **err, "error": err["hint"], **gate})
                try:
                    res = runtime.calibration_command(payload)
                    return self.reply(200, res)
                except PermissionError as exc:
                    err = error_payload("INVALID_STATE", str(exc))
                    return self.reply(409, {"ok": False, **err, "error": str(exc)})
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    code, detail = extract_error_code(exc, default_code="INVALID_STATE")
                    if code == "UNKNOWN_COMMAND":
                        logger.warning("Unknown calibration command: %r", payload.get("action"))
                    err = error_payload(code, detail)
                    with runtime.lock:
                        runtime.error = f"[{err['code']}] {err['hint']}"
                    return self.reply(400, {"ok": False, **err, "error": detail or err["hint"]})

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
                    logger.warning("Unknown command action=%r", action)
                    err = error_payload("UNKNOWN_COMMAND", f"Unknown command '{action}'")
                    with runtime.lock:
                        runtime.error = f"[{err['code']}] {err['hint']}"
                    return self.reply(400, {"ok": False, **err, "error": f"Unknown command: {action}"})
                    
                self.reply(200, {"ok": True})
            except ConsentRequiredError as exc:
                err = error_payload("CONSENT_REQUIRED", str(exc))
                self.reply(403, {"ok": False, **err, "error": str(exc)})
            except PermissionError as exc:
                self.reply(409, {"error": str(exc)})
            except (ValueError, TypeError, KeyError, OSError) as exc:
                code, detail = extract_error_code(exc, default_code="INVALID_STATE")
                err = error_payload(code, detail)
                self.reply(400, {"ok": False, **err, "error": detail or str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(config: Config, port: int, open_browser=False) -> int:
    runtime_cfg = replace(config)
    if (not getattr(runtime_cfg, "camera_explicit", False)
            and not getattr(runtime_cfg, "camera_device_id", None)
            and not getattr(runtime_cfg, "camera_name", None)):
        runtime_cfg.auto_select_camera = True
    runtime = WebRuntime(runtime_cfg, camera_enumerator=enumerate_cameras)
    logger.info(
        "Detected %d camera(s): %s | selected=%s",
        len(runtime.available_cameras),
        ", ".join(c.get("label", str(c.get("index"))) for c in runtime.available_cameras) or "none",
        (runtime.selected_camera or {}).get("label") or f"index {runtime.config.camera}",
    )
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
