"""Loopback-only browser UI. Tracking/filtering/rendering remain in Python.

The browser sends controls, never landmarks. The existing capture worker keeps
only the latest frame. A separate inference worker keeps HTTP/key-up responsive.
Only one browser tab controls a session; its heartbeat expires on disconnect.
"""
from __future__ import annotations

from urllib.parse import urlsplit, parse_qs
import base64
from .vector_canvas import VectorCanvas
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4
import webbrowser
import cv2
import numpy as np
from .config import (
    Config,
    SMOOTHNESS_PRESETS,
    normalize_cap_strategy,
    normalize_smoothness_preset,
    normalize_tracking_anchor,
    normalize_tracking_mode,
)
from core.cap_tracker import (
    CAP_COLOR_PRESETS,
    CapTracker,
    calibrate_cap_color_patch,
    canonical_tracking_source,
    list_cap_presets,
    preset_cap_target,
)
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
from core.camera_lifecycle import (
    CachedCameraTarget,
    CameraLifecycleManager,
    CameraState,
)
from core.calibration_wizard import CalState, CalibrationStateMachine
from core.finger_overlay import (
    FingerStyleConfig,
    OverlayMode,
    build_finger_overlay,
    calibrate_cap_color,
    detect_colored_cap_roi,
    fuse_tip_with_cap,
    infer_pointing_finger,
)
from core.dataset import (
    ConsentRequiredError,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    FINGER_LANDMARK_MAP,
    RecorderPhase,
    SelfReportedFields,
    StrokeCleanerConfig,
    TrainingStudioManager,
    TriggerType,
    audit_session_qc,
    build_character_coverage,
    build_replay_payload,
    build_session_plan,
    compute_dataset_dashboard,
    list_target_presets,
    load_dataset_config,
    new_pseudonymous_writer_id,
    resolve_target_catalogue,
)
from core.dataset.training_studio import compute_letter_training_status
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage
from core.web_practice import WebPractice
from core.dual_view import (
    WindowsInkProvider,
    RecognitionResult,
    RecognitionStatus,
    RecognizerProvider,
    RecognizerRegistry,
    RecognitionScheduler,
    ViewMode,
    WordGeometry,
)
from core.alphanum_disambiguator import normalize_input_mode
from core.hybrid_recognizer import HybridCascadeRecognizer
from core.recognition import PersonalPredictor
from core.sentence_composer import SentenceComposer
from core.word_predictor import WordPredictor
from core.line_aligner import Mark, extract_alignment_metadata
from core.typography import TypographyConfig, list_available_fonts
from .filters import map_reach, preview_point
from .session import InkSession
from .pen_controller import State
from .tracker import HandTracker, LatestFrameCapture, MediaPipeDetector, Reason, highres_monotonic


def encoded_image(image, extension=".png") -> bytes:
    ok, result = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError("Image encoding failed")
    return result.tobytes()


class _HybridCascadeAdapter(RecognizerProvider):
    """Bridges live RecognitionScheduler -> AdaptiveWebRecognizer (timeout-guarded) -> HybridCascadeRecognizer."""

    def __init__(self, runtime: "WebRuntime", base_provider: RecognizerProvider | None, timeout_s: float = 2.5):
        self.runtime = runtime
        self.base_provider = base_provider
        self.timeout_s = max(0.05, float(timeout_s))

    @property
    def name(self) -> str:
        return "hybrid_cascade"

    def available(self) -> tuple[bool, str]:
        if self.base_provider is not None:
            try:
                ok, reason = self.base_provider.available()
                if ok:
                    return True, f"{reason} + C5 Cascade"
            except Exception:
                pass
        return True, self.runtime.hybrid_recognizer.backend_status()["label"]

    def _call_base_bounded(self, word_geometry: WordGeometry, strokes: list[Mark]) -> list[dict]:
        if self.base_provider is None:
            return []
        box: dict = {"res": None}

        def _run():
            try:
                box["res"] = self.base_provider.recognize(word_geometry, strokes)
            except Exception:
                box["res"] = None

        th = threading.Thread(target=_run, daemon=True, name="airwrite-base-rec")
        th.start()
        th.join(timeout=self.timeout_s)
        if th.is_alive() or box["res"] is None:
            return []
        res = box["res"]
        if res.status in (RecognitionStatus.OK, RecognitionStatus.LOW_CONFIDENCE) and res.candidates:
            return [{"text": str(t), "confidence": float(c)} for t, c in res.candidates]
        return []

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: list[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        t0 = time.perf_counter()
        raw_strokes = [list(m.raw_points) for m in strokes if m.raw_points]
        geom_meta = extract_alignment_metadata(
            strokes,
            baseline=word_geometry.baseline_y,
        )
        with self.runtime.lock:
            mode = self.runtime.recognition_mode
            geoms = self.runtime.session.canvas.word_geometries
            recs = self.runtime.session.canvas.recognition_states
            ordered = sorted(geoms.keys(), key=lambda w: geoms[w].bbox[0]) if geoms else []
            prev_tok = ""
            if word_geometry.word_id in ordered:
                idx = ordered.index(word_geometry.word_id)
                if idx > 0:
                    prev_st = recs.get(ordered[idx - 1])
                    prev_tok = (getattr(prev_st, "text", None) or "").strip()
            gen_st = recs.get(word_geometry.word_id)
            gen_id = int(gen_st.generation) if gen_st is not None else 0

        extra_cands = self._call_base_bounded(word_geometry, strokes)
        cap_only_flag = (
            getattr(self.runtime.config, "tracking_mode", "") == "COLOR_CAP_FINGER"
            and getattr(self.runtime.config, "cap_assist_strategy", "") == "CAP_ONLY"
        )
        fused = self.runtime.hybrid_recognizer.recognize_word(
            word_geometry.word_id,
            gen_id,
            raw_strokes,
            geom_meta=geom_meta,
            prev_token=prev_tok,
            input_mode=mode,
            extra_candidates=extra_cands,
            cap_only=cap_only_flag,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        if fused is None:
            return RecognitionResult(
                status=RecognitionStatus.FAILED,
                provider=self.name,
                latency_ms=latency,
                error_reason="Superseded stale generation",
            )
        with self.runtime.lock:
            self.runtime._last_twin_chips[word_geometry.word_id] = list(fused.get("twin_chips") or [])
        top_k = fused.get("top_k") or []
        cands = tuple((str(c["text"]), float(c["confidence"])) for c in top_k[:5] if str(c.get("text") or "").strip())
        if not cands:
            return RecognitionResult(
                status=RecognitionStatus.FAILED,
                provider=self.name,
                latency_ms=latency,
                error_reason="No recognition candidates produced",
            )
        status = RecognitionStatus.LOW_CONFIDENCE if fused.get("low_confidence_flag") else RecognitionStatus.OK
        prov_lbl = (self.base_provider.name if (self.base_provider is not None and extra_cands) else self.name)
        return RecognitionResult(
            status=status,
            candidates=cands,
            provider=prov_lbl,
            latency_ms=latency,
        )


class WebRuntime:
    def __init__(self, config: Config, clock=highres_monotonic, wall_clock=time.time,
                 detector_factory=MediaPipeDetector, capture_factory=LatestFrameCapture,
                 profile_library=None, camera_enumerator=None,
                 dataset_root=None, dataset_config=None, prewarm_detector: bool = False):
        self.config, self.clock, self.wall_clock = config, clock, wall_clock
        self.detector_factory, self.capture_factory = detector_factory, capture_factory
        self.camera_enumerator = camera_enumerator
        self.prewarm_detector = bool(prewarm_detector)
        if dataset_config is not None:
            self.dataset_config = dataset_config.validate()
        else:
            ds_cfg_file = getattr(config, "dataset_config_file", None)
            self.dataset_config = load_dataset_config(ds_cfg_file)
            if dataset_root is None and getattr(config, "dataset_data_root", None):
                self.dataset_config = replace(self.dataset_config, data_root=config.dataset_data_root).validate()
        resolved_ds_root = dataset_root if dataset_root is not None else self.dataset_config.resolved_data_root()
        self.dataset_storage = DatasetStorage(data_root=resolved_ds_root, config=self.dataset_config)
        self.training_studio = TrainingStudioManager(self.dataset_storage)
        self._personal_predictors: dict[str, PersonalPredictor] = {}
        self.word_predictor = WordPredictor()
        self.sentence_composer = SentenceComposer(self.word_predictor)
        self.hybrid_recognizer = HybridCascadeRecognizer(word_predictor=self.word_predictor)
        self._last_twin_chips: dict[int, list[dict]] = {}
        self.recognition_mode: str = "AUTO"
        self._accepted_suggestion_tokens: list[str] = []
        self._composed_sentence_cache: dict = self.sentence_composer.latest()
        self.last_training_prediction: dict | None = None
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
        self.capture_fps = 0.0
        self.tracking_fps = 0.0
        self.dropped_frames = 0
        self.last_finger_warning: str | None = None
        self._last_infer_done_t: float | None = None
        self._last_raw_consumed_seq: int = 0
        self._browser_detector = None
        self.reason = Reason.NO_HAND
        self.calibrating = False
        self.calibration = CalibrationStateMachine(config, clock=self.clock)
        self.wizard = self.calibration.wizard
        self.tracker_error: dict | None = None
        self.message = "Start your camera, then release and apply the drawing trigger."
        self.error = None
        self._transient_infer_error: bool = False
        self.last_capture_fingerprint: dict | None = None
        self._open_holder = None
        self._open_epoch = -1
        self._camera_start_clock: float | None = None
        self._camera_fallback_tried: bool = False
        self.capture_wake = threading.Event()
        self.inference_wake = threading.Event()
        self.preview_requested = True
        self._queued_release_caps: set[int] = set()
        self.camera_lifecycle = CameraLifecycleManager(
            preferred_backend=str(getattr(config, "camera_backend", "CAP_MSMF") or "CAP_MSMF")
        )
        self._dataset_cache_lock = threading.Lock()
        self._cached_consent_writer: str | None = None
        self._cached_consent_record: Any = None
        self._cached_sessions_writer: str | None = None
        self._cached_sessions: list[dict] = []
        self._cached_target_counts: dict[str, int] = {}
        self._dataset_cache_dirty = True
        self._last_recorder_save_seq = -1
        self.base_config = replace(config)
        self.library = profile_library if profile_library is not None else ProfileLibrary()
        self.profiles = self.library.list_profiles()
        self.profile = None
        self.profile_settings = None
        self.practice = None
        self.collect: DatasetRecorder | None = None
        self.collect_free_session = None
        self._pre_collect_dataset_config: DatasetConfig | None = None
        self.tuning_busy = False
        self.tuning_report = {}
        self.free_session = None
        self.canvases = {}
        self.tip_xy = None
        self.active_capture = None
        self.epoch = 0
        self._infer_gen = 0
        self.trail: list[tuple[float, float]] = []
        self.cap_tracker = CapTracker()
        self.cap_color_target: dict | None = (
            preset_cap_target(config.cap_color_preset)
            if getattr(config, "cap_color_preset", None) in CAP_COLOR_PRESETS
            else None
        )
        self.last_cap_info: dict = {"enabled": bool(getattr(config, "cap_mode", False)), "strategy": normalize_cap_strategy(getattr(config, "cap_assist_strategy", "CAP_HYBRID")), "xy": None, "conf": 0.0, "source": "mediapipe", "roi_box": None}
        self.last_pinch_ratio: float | None = None
        self.last_finger_overlay: dict | None = None
        self._toggle_space_held: bool = False
        self._last_brightness: float | None = None
        self.available_cameras: list[dict] = []
        self.selected_camera: dict | None = None
        self.camera_selector: dict | None = self._initial_selector_from_config(config)
        self.camera_error: dict | None = None

        self.registry = RecognizerRegistry(include_local_fallback=True)
        default_provider, reason = self.registry.get_default()
        provs = self.registry.providers
        self.local_recognizer = provs.get("hybrid_trocr") or provs.get("local_offline")
        if default_provider is not None and self.local_recognizer is not None and default_provider is not self.local_recognizer:
            from core.local_recognizer import AdaptiveWebRecognizer

            self.provider = AdaptiveWebRecognizer(default_provider, self.local_recognizer)
            _, reason = self.provider.available()
        else:
            self.provider = default_provider
        self.provider_unavailable_reason = reason
        if self.provider is not None:
            try:
                self.provider_available_cached = tuple(self.provider.available())
            except Exception:
                self.provider_available_cached = (False, self.provider_unavailable_reason)
        else:
            self.provider_available_cached = (False, self.provider_unavailable_reason)

        self.cascade_adapter = _HybridCascadeAdapter(self, self.provider, timeout_s=2.5)
        self.scheduler = RecognitionScheduler(
            self.cascade_adapter,
            on_result=self._on_recognition_result,
            clock=self.clock,
            job_timeout_s=2.8,
            fallback_provider=self.local_recognizer,
        )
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
        self.camera_lifecycle.update_last_working(
            CachedCameraTarget(
                index=res.index,
                backend=str(getattr(self.config, "camera_backend", "CAP_MSMF") or "CAP_MSMF"),
                device_id=res.device.device_id,
                instance_key=res.device.instance_key,
                name=res.device.name,
                is_virtual=bool(res.device.is_virtual),
                selected_by_user=bool((active_sel or {}).get("selected_by_user")),
            )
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
        lc = self.camera_lifecycle.snapshot()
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
            "lifecycle_state": lc["state"],
            "source_generation": lc["source_generation"],
            "backend": lc["backend"],
            "lifecycle": lc,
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
            "mode": normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND")),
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

    def _invalidate_dataset_cache_locked(self) -> None:
        self._dataset_cache_dirty = True
        self._cached_consent_writer = None
        self._cached_consent_record = None
        self._cached_sessions_writer = None
        self._cached_target_counts = {}

    def _cached_writer_consent_and_sessions_locked(self, wid: str) -> tuple[Any, list[dict]]:
        # Only reload cached consent/sessions from disk when dirty or recorder reports a newly completed save.
        recorder_seq = int(getattr(self.collect, "save_generation", -1)) if self.collect is not None else -1
        if recorder_seq >= 0 and recorder_seq != self._last_recorder_save_seq:
            self._last_recorder_save_seq = recorder_seq
            self._dataset_cache_dirty = True
        if (self._dataset_cache_dirty
                or self._cached_consent_writer != wid
                or self._cached_sessions_writer != wid):
            record = None
            try:
                record = self.dataset_storage.load_consent(wid)
            except Exception:
                record = None
            sessions = self.dataset_storage.list_sessions(writer_id=wid)
            try:
                tcounts = self.dataset_storage.writer_target_counts(wid)
            except Exception:
                tcounts = {}
            self._cached_consent_writer = wid
            self._cached_consent_record = record
            self._cached_sessions_writer = wid
            self._cached_sessions = sessions
            self._cached_target_counts = tcounts
            self._dataset_cache_dirty = False
        return self._cached_consent_record, list(self._cached_sessions)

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
                    "counts_by_target": {},
                    "coverage": build_character_coverage({}),
                    "target_presets": list_target_presets(),
                }
            record, sessions = self._cached_writer_consent_and_sessions_locked(wid)
            active = bool(record is not None and record.is_active())
            counts = dict(self._cached_target_counts)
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
                "counts_by_target": counts,
                "coverage": build_character_coverage(counts),
                "target_presets": list_target_presets(),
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

    @staticmethod
    def _downsample_norm_strokes(raw_strokes: list, max_pts: int = 48) -> list[list[list[float]]]:
        """Normalize stroke polylines into [0.08..0.92]^2 aspect-preserving coordinates (<= max_pts/stroke)."""
        cleaned: list[list[tuple[float, float]]] = []
        for st in raw_strokes or []:
            if isinstance(st, dict):
                raw_pts = st.get("display_points") or st.get("raw_points") or st.get("points") or []
            elif isinstance(st, (str, bytes)):
                continue
            else:
                raw_pts = st or []
            pts: list[tuple[float, float]] = []
            for p in raw_pts:
                if isinstance(p, dict):
                    try:
                        px, py = float(p.get("x")), float(p.get("y"))
                    except (TypeError, ValueError):
                        continue
                elif isinstance(p, (str, bytes)) or not hasattr(p, "__len__") or len(p) < 2:
                    continue
                else:
                    try:
                        px, py = float(p[0]), float(p[1])
                    except (TypeError, ValueError):
                        continue
                if math.isfinite(px) and math.isfinite(py):
                    pts.append((px, py))
            if pts:
                cleaned.append(pts)
        if not cleaned:
            return []
        all_x = [p[0] for st in cleaned for p in st]
        all_y = [p[1] for st in cleaned for p in st]
        lo_x, hi_x = min(all_x), max(all_x)
        lo_y, hi_y = min(all_y), max(all_y)
        span = max(hi_x - lo_x, hi_y - lo_y, 1e-6)
        cx, cy = 0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)
        out: list[list[list[float]]] = []
        for st in cleaned:
            if len(st) > max_pts:
                idxs = np.linspace(0, len(st) - 1, max_pts).round().astype(int)
                st = [st[int(i)] for i in idxs]
            out.append([
                [
                    round(max(0.0, min(1.0, 0.5 + ((px - cx) / span) * 0.80)), 4),
                    round(max(0.0, min(1.0, 0.5 + ((py - cy) / span) * 0.80)), 4),
                ]
                for px, py in st
            ])
        return out

    @staticmethod
    def _effective_sample_label(smp: dict) -> str:
        vt = str(smp.get("verified_text") or "").strip()
        if vt:
            return vt
        revs = smp.get("label_revisions")
        if isinstance(revs, list) and revs:
            for rev in reversed(revs):
                if isinstance(rev, dict):
                    nt = str(rev.get("new_text") or rev.get("target_text") or "").strip()
                    if nt:
                        return nt
        return str(smp.get("target_text") or "").strip()

    def target_history(
        self,
        target: str,
        *,
        include_discarded: bool = False,
        limit: int = 60,
    ) -> dict:
        """On-demand per-letter/symbol previous sample history (never called on /api/state)."""
        tgt = str(target or "")
        lim = max(1, min(200, int(limit or 60)))
        if not tgt:
            return {
                "ok": True,
                "target": tgt,
                "total_count": 0,
                "valid_count": 0,
                "flagged_count": 0,
                "discarded_count": 0,
                "session_count": 0,
                "samples": [],
            }

        with self.lock:
            wid = self._writer_id_locked()
        root = Path(self.dataset_storage.root)
        try:
            sess_rows = self.dataset_storage.list_sessions(writer_id=wid) if wid else self.dataset_storage.list_sessions()
        except Exception:
            sess_rows = []

        matched: list[dict] = []
        valid_count = 0
        flagged_count = 0
        discarded_count = 0
        sessions_with_matches: set[str] = set()
        finger_map = FINGER_LANDMARK_MAP

        for row in sess_rows:
            man_rel = row.get("manifest_relpath")
            man_path = (root / man_rel) if man_rel else None
            if man_path is None or not man_path.is_file():
                continue
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            raw_samples = man.get("samples") if isinstance(man.get("samples"), list) else []
            hits = [
                smp for smp in raw_samples
                if isinstance(smp, dict) and self._effective_sample_label(smp) == tgt
            ]
            if not hits:
                continue

            # Lazily load .npz once per matching session ONLY when manifest lacks stroke arrays.
            npz_arrays: dict | None = None
            npz_rel = row.get("npz_relpath")
            npz_path = (root / npz_rel) if npz_rel else None

            sid = str(row.get("session_id") or "")
            s_created = float(row.get("created_at") or man.get("created_at") or 0.0)
            s_hand = str(man.get("hand") or row.get("hand") or "")
            s_trigger = str(man.get("trigger_type") or row.get("trigger_type") or "")

            for smp in hits:
                discarded = bool(smp.get("discarded", False))
                fps_flag = bool(smp.get("fps_flag", False))
                vis_flag = bool(smp.get("visibility_flag", False))
                flags = []
                if fps_flag:
                    flags.append("LOW_FPS")
                if vis_flag:
                    flags.append("LOW_VIS")
                if discarded:
                    flags.append("DISCARDED")
                status = "DISCARDED" if discarded else ("FLAGGED" if (fps_flag or vis_flag) else "OK")

                if discarded:
                    discarded_count += 1
                    if not include_discarded:
                        continue
                elif flags:
                    flagged_count += 1
                else:
                    valid_count += 1

                sessions_with_matches.add(sid)

                # Extract preview_strokes strictly from stored landmark/stroke vectors.
                raw_st = smp.get("strokes_2d") or smp.get("cleaned_strokes") or smp.get("raw_strokes")
                preview_strokes = self._downsample_norm_strokes(raw_st) if raw_st else []
                if not preview_strokes and npz_path is not None and npz_path.is_file():
                    if npz_arrays is None:
                        try:
                            with np.load(npz_path, allow_pickle=False) as z:
                                npz_arrays = {
                                    "landmarks_raw": z["landmarks_raw"] if "landmarks_raw" in z else None,
                                    "pen_state": z["pen_state"] if "pen_state" in z else None,
                                    "tracking_valid": z["tracking_valid"] if "tracking_valid" in z else None,
                                }
                        except Exception:
                            npz_arrays = {}
                    lm = npz_arrays.get("landmarks_raw")
                    ps_arr = npz_arrays.get("pen_state")
                    tv_arr = npz_arrays.get("tracking_valid")
                    if lm is not None and len(lm) > 0:
                        sf = max(0, int(smp.get("start_frame", 0) or 0))
                        ef = min(len(lm) - 1, int(smp.get("end_frame", len(lm) - 1) or (len(lm) - 1)))
                        if ef >= sf:
                            f_name = str(smp.get("finger") or "index")
                            tip_idx = int(finger_map.get(f_name, 8))
                            seg_strokes: list[list[tuple[float, float]]] = []
                            cur: list[tuple[float, float]] = []
                            for fi in range(sf, ef + 1):
                                valid_f = bool(tv_arr[fi]) if tv_arr is not None and fi < len(tv_arr) else True
                                pen_s = str(ps_arr[fi]) if ps_arr is not None and fi < len(ps_arr) else "INK"
                                pt = lm[fi, tip_idx, :2]
                                if valid_f and np.isfinite(pt).all() and pen_s == "INK":
                                    cur.append((float(pt[0]), float(pt[1])))
                                else:
                                    if cur:
                                        seg_strokes.append(cur)
                                        cur = []
                            if cur:
                                seg_strokes.append(cur)
                            # Fallback to all valid fingertip points if sample has no INK-flagged frames.
                            if not seg_strokes:
                                fallback_pts = [
                                    (float(lm[fi, tip_idx, 0]), float(lm[fi, tip_idx, 1]))
                                    for fi in range(sf, ef + 1)
                                    if (tv_arr is None or fi >= len(tv_arr) or bool(tv_arr[fi]))
                                    and np.isfinite(lm[fi, tip_idx, :2]).all()
                                ]
                                if fallback_pts:
                                    seg_strokes.append(fallback_pts)
                            preview_strokes = self._downsample_norm_strokes(seg_strokes)

                matched.append({
                    "sample_id": str(smp.get("sample_id") or ""),
                    "session_id": sid,
                    "writer_id": str(row.get("writer_id") or ""),
                    "created_at": s_created,
                    "target_text": str(smp.get("target_text") or ""),
                    "effective_label": self._effective_sample_label(smp),
                    "status": status,
                    "flags": flags,
                    "tracking_valid_pct": round(float(smp.get("visible_hand_pct", 0.0) or 0.0), 1),
                    "effective_fps": round(float(smp.get("measured_fps", 0.0) or 0.0), 1),
                    "trigger_type": s_trigger,
                    "tracking_mode": str(smp.get("tracking_mode") or ""),
                    "finger_id": str(smp.get("finger") or "index"),
                    "hand": s_hand,
                    "attempt_index": int(smp.get("attempt_index", 0) or 0),
                    "_sort_end": int(smp.get("end_frame", 0) or 0),
                    "preview_strokes": preview_strokes,
                })

        matched.sort(key=lambda x: (-x["created_at"], x["session_id"], -x["attempt_index"], -x["_sort_end"]))
        for item in matched:
            item.pop("_sort_end", None)
        total_out = len(matched)
        return {
            "ok": True,
            "target": tgt,
            "total_count": total_out,
            "valid_count": valid_count,
            "flagged_count": flagged_count,
            "discarded_count": discarded_count,
            "session_count": len(sessions_with_matches),
            "samples": matched[:lim],
        }

    def dataset_trash_state(self, writer_id: str | None = None) -> dict:
        """On-demand snapshot of trashed sessions/writers and discarded active samples."""
        with self.lock:
            wid = str(writer_id or "").strip() or self._writer_id_locked()
        trashed_items = self.dataset_storage.list_trash(writer_id=wid)
        discarded_samples: list[dict] = []
        root = Path(self.dataset_storage.root)
        try:
            sess_rows = self.dataset_storage.list_sessions(writer_id=wid) if wid else self.dataset_storage.list_sessions()
        except Exception:
            sess_rows = []
        finger_map = FINGER_LANDMARK_MAP

        for row in sess_rows:
            man_rel = row.get("manifest_relpath")
            man_path = (root / man_rel) if man_rel else None
            if man_path is None or not man_path.is_file():
                continue
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            raw_samples = man.get("samples") if isinstance(man.get("samples"), list) else []
            disc_hits = [s for s in raw_samples if isinstance(s, dict) and bool(s.get("discarded", False))]
            if not disc_hits:
                continue
            sid = str(row.get("session_id") or "")
            s_wid = str(row.get("writer_id") or wid or "")
            s_created = float(row.get("created_at") or man.get("created_at") or 0.0)
            npz_rel = row.get("npz_relpath")
            npz_path = (root / npz_rel) if npz_rel else None
            npz_arrays: dict | None = None
            for smp in disc_hits:
                flags = []
                if bool(smp.get("fps_flag", False)):
                    flags.append("LOW_FPS")
                if bool(smp.get("visibility_flag", False)):
                    flags.append("LOW_VIS")
                flags.append("DISCARDED")
                raw_st = smp.get("strokes_2d") or smp.get("cleaned_strokes") or smp.get("raw_strokes")
                preview_strokes = self._downsample_norm_strokes(raw_st) if raw_st else []
                if not preview_strokes and npz_path is not None and npz_path.is_file():
                    if npz_arrays is None:
                        try:
                            with np.load(npz_path, allow_pickle=False) as z:
                                npz_arrays = {
                                    "landmarks_raw": z["landmarks_raw"] if "landmarks_raw" in z else None,
                                    "tracking_valid": z["tracking_valid"] if "tracking_valid" in z else None,
                                }
                        except Exception:
                            npz_arrays = {}
                    lm = npz_arrays.get("landmarks_raw")
                    tv_arr = npz_arrays.get("tracking_valid")
                    if lm is not None and len(lm) > 0:
                        sf = max(0, int(smp.get("start_frame", 0) or 0))
                        ef = min(len(lm) - 1, int(smp.get("end_frame", len(lm) - 1) or (len(lm) - 1)))
                        tip_idx = int(finger_map.get(str(smp.get("finger") or "index"), 8))
                        pts = [
                            (float(lm[fi, tip_idx, 0]), float(lm[fi, tip_idx, 1]))
                            for fi in range(sf, ef + 1)
                            if (tv_arr is None or fi >= len(tv_arr) or bool(tv_arr[fi]))
                            and np.isfinite(lm[fi, tip_idx, :2]).all()
                        ]
                        if pts:
                            preview_strokes = self._downsample_norm_strokes([pts])
                discarded_samples.append({
                    "writer_id": s_wid,
                    "session_id": sid,
                    "sample_id": str(smp.get("sample_id") or ""),
                    "target_text": str(smp.get("target_text") or ""),
                    "effective_label": self._effective_sample_label(smp),
                    "created_at": s_created,
                    "flags": flags,
                    "preview_strokes": preview_strokes,
                })

        discarded_samples.sort(key=lambda x: (-x["created_at"], x["session_id"], x["sample_id"]))
        trashed_sample_total = sum(int(i.get("sample_count") or 0) for i in trashed_items)
        return {
            "ok": True,
            "writer_id": wid,
            "trashed_items": trashed_items,
            "discarded_samples": discarded_samples,
            "trashed_count": len(trashed_items),
            "discarded_count": len(discarded_samples),
            "total_recoverable_samples": len(discarded_samples) + trashed_sample_total,
        }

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

    def training_state(self) -> dict:
        with self.lock:
            wid = self._writer_id_locked()
            counts: dict[str, int] = {}
            if self.collect is not None:
                c_state = self.collect.state()
                counts = dict(c_state.get("cumulative_counts_by_target") or {})
            elif wid is not None:
                self._cached_writer_consent_and_sessions_locked(wid)
                counts = dict(self._cached_target_counts)
            st = self.training_studio.state(wid, counts_by_target=counts)
            st["ok"] = True
            st["counts_by_target"] = counts
            st["last_prediction"] = self.last_training_prediction
            st["last_clean_preview"] = (
                dict(self.collect._last_sample_clean)
                if (self.collect is not None and self.collect._last_sample_clean)
                else None
            )
            return st

    def _personal_predictor_locked(self, writer_id: str) -> PersonalPredictor:
        pred = self._personal_predictors.get(writer_id)
        if pred is None:
            p_path = Path(self.dataset_storage.root) / "models" / writer_id / "personal_predictor.json"
            pred = PersonalPredictor(storage_path=p_path)
            self._personal_predictors[writer_id] = pred
        return pred

    def _collect_strokes_for_prediction_locked(self, payload: dict) -> list:
        raw_strokes = payload.get("raw_strokes")
        if raw_strokes is not None:
            return raw_strokes
        if self.collect is not None:
            slices = self.collect.latest_sample_slices()
            if slices and slices.get("raw_strokes"):
                return slices["raw_strokes"]
        if self.session.canvas.active and len(self.session.canvas.active) >= 2:
            return [list(self.session.canvas.active)]
        if self.session.canvas.strokes:
            return [list(self.session.canvas.strokes[-1].raw_points)]
        return []

    def training_command(self, op: str, payload: dict | None = None) -> dict:
        data = payload or {}
        with self.lock:
            wid = self._writer_id_locked()
            if not wid:
                raise ValueError("INVALID_STATE: Select or create a profile first.")
            if op == "personal_predict":
                strokes = self._collect_strokes_for_prediction_locked(data)
                pred = self._personal_predictor_locked(wid).predict(strokes, top_k=3)
                self.last_training_prediction = pred
                return {"ok": True, "prediction": pred}
            if op == "correct_and_learn":
                label = str(data.get("label") or "").strip()
                if not label:
                    raise ValueError("label is required")
                strokes = self._collect_strokes_for_prediction_locked(data)
                if not strokes:
                    raise ValueError("No stroke available to learn from")
                val_set = data.get("val_set")
                parsed_val = None
                if isinstance(val_set, list):
                    parsed_val = [
                        (str(item["label"]), item["strokes"])
                        for item in val_set
                        if isinstance(item, dict) and item.get("label") and item.get("strokes")
                    ]
                pp = self._personal_predictor_locked(wid)
                res = pp.correct_and_learn(label, strokes, val_set=parsed_val)
                pred = pp.predict(strokes, top_k=3)
                self.last_training_prediction = pred
                return {**res, "prediction": pred}
            if op == "personal_rollback":
                rolled = self._personal_predictor_locked(wid).rollback()
                return {"ok": True, "rolled_back": rolled}
            if op == "train":
                force_p = bool(data.get("force_promote", False))
                if data.get("sync"):
                    res = self.training_studio.train_sync(wid, force_promote=force_p)
                    return {"ok": True, **res, "training": self.training_studio.state(wid)}
                job = self.training_studio.start_training_async(wid, force_promote=force_p)
                return {"ok": True, **job, "training": self.training_studio.state(wid)}
            if op == "rollback":
                ver = data.get("target_version")
                reg = self.training_studio.rollback_model(wid, int(ver) if ver is not None else None)
                return {"ok": True, "registry": reg, "training": self.training_studio.state(wid)}
            if op == "promote":
                ver = int(data["target_version"])
                reg = self.training_studio.promote_model(wid, ver)
                return {"ok": True, "registry": reg, "training": self.training_studio.state(wid)}
            if op == "settings":
                cfg = self.training_studio.update_studio_config(wid, data)
                if self.collect is not None:
                    self.collect.cleaner_config = self.training_studio.cleaner_config(wid)
                return {"ok": True, "studio_config": cfg, "training": self.training_studio.state(wid)}
            if op == "clean_feedback":
                act = str(data.get("action") or data.get("feedback_action") or "").strip().lower()
                cfg = self.training_studio.log_cleaner_feedback(
                    wid,
                    action=act,
                    sample_id=data.get("sample_id"),
                    removed_count=int(data.get("removed_count", 0)),
                )
                return {"ok": True, "studio_config": cfg, "training": self.training_studio.state(wid)}
            if op == "predict":
                restore_raw = bool(data.get("restore_raw", False))
                raw_strokes = data.get("raw_strokes")
                slices = self.collect.latest_sample_slices() if (raw_strokes is None and self.collect is not None) else None
                res = self.training_studio.predict_live(
                    wid,
                    raw_strokes=raw_strokes if raw_strokes is not None else (slices["raw_strokes"] if slices else []),
                    landmarks=slices["landmarks"] if slices else None,
                    tracking_valid=slices["tracking_valid"] if slices else None,
                    pen_state=slices["pen_state"] if slices else None,
                    cap_xy=slices["cap_xy"] if slices else None,
                    finger=str(slices["finger"] if slices else self.config.pen_finger),
                    restore_raw=restore_raw,
                )
                self.last_training_prediction = res.get("prediction")
                return {"ok": True, **res}
            if op == "coach/answer":
                qid = str(data.get("question_id") or "").strip()
                cid = str(data.get("choice_id") or "").strip()
                if not qid or not cid:
                    raise ValueError("question_id and choice_id are required")
                res = self.training_studio.answer_coach(
                    wid,
                    question_id=qid,
                    choice_id=cid,
                    option=data.get("option") or {
                        "action": data.get("action"),
                        "delta": data.get("delta"),
                        "targets": data.get("targets"),
                        "reps": data.get("reps"),
                    },
                )
                if self.collect is not None:
                    self.collect.cleaner_config = self.training_studio.cleaner_config(wid)
                    if res.get("action") == "drill_targets" and res.get("targets"):
                        self.collect.set_custom_targets(
                            [str(t) for t in res["targets"]],
                            reps=int(res["reps"]) if res.get("reps") else 5,
                            stay_on_target=True,
                            replace_queue=True,
                        )
                        self.session.interrupt()
                        self.session.canvas.clear()
                        self.session.resume()
                    elif res.get("action") == "fight_twin_drill" and res.get("targets") and len(res["targets"]) == 2:
                        ta, tb = str(res["targets"][0]), str(res["targets"][1])
                        pairs = max(2, min(8, int(res.get("reps") or 4)))
                        seq = [ta if i % 2 == 0 else tb for i in range(pairs * 2)]
                        self.collect.set_custom_targets(seq, reps=1, stay_on_target=False, replace_queue=True)
                        self.session.interrupt()
                        self.session.canvas.clear()
                        self.session.resume()
                return {**res, "training": self.training_studio.state(wid)}
            raise ValueError(f"UNKNOWN_COMMAND: Unknown training endpoint '{op}'")

    @property
    def gate_info(self) -> dict:
        base_unlocked = {
            "status": "UNLOCKED",
            "board_unlocked": True,
            "can_open_board": True,
            "camera_allowed": True,
            "practice_allowed": True,
            "calibration_required": False,
            "full_cal_locked": False,
            "missing_steps": [],
            "next_action": {"id": "open_board", "label": "Open Whiteboard"},
        }
        if self.profile is None or self.profile_settings is None:
            return {
                **base_unlocked,
                "state": "READY",
                "calibration_level": "DEFAULT",
                "reason": "Using default setup — optional calibration available.",
                "stale": False,
                "assisted": False,
            }
        stored = self.profile_settings
        short_cal = getattr(stored, "short_calibration", None)
        assisted = bool(getattr(stored, "is_assisted", False))
        if not short_cal or not short_cal.get("passed"):
            return {
                **base_unlocked,
                "state": "READY",
                "calibration_level": "NONE",
                "reason": "Using default setup — optional calibration available.",
                "stale": False,
                "assisted": assisted,
            }

        # Check camera/mode fingerprint purely as advisory stale hint (never locks board)
        cur_fp = self.current_fingerprint()
        cal_fp = short_cal.get("fingerprint", {})
        cal_ident = cal_fp.get("instance_key") or cal_fp.get("device_id")
        cur_ident = cur_fp.get("instance_key") or cur_fp.get("device_id")
        if cal_ident and cur_ident:
            fp_mismatch = (str(cal_ident).lower() != str(cur_ident).lower()) or any(
                (normalize_tracking_mode(cal_fp.get(k)) != normalize_tracking_mode(cur_fp.get(k)) if k == "mode" else cal_fp.get(k) != cur_fp.get(k))
                for k in ("width", "height", "mode") if k in cal_fp
            )
        else:
            fp_mismatch = any(
                (normalize_tracking_mode(cal_fp.get(k)) != normalize_tracking_mode(cur_fp.get(k)) if k == "mode" else cal_fp.get(k) != cur_fp.get(k))
                for k in ("camera_id", "device_id", "width", "height", "mode")
                if k in cal_fp and (k != "device_id" or cur_fp.get("device_id"))
            )
        cal_time = short_cal.get("timestamp", 0.0)
        age_days = (self.wall_clock() - cal_time) / 86400.0 if cal_time else 0.0
        max_age = getattr(self.config, "calibration_max_age_days", 30.0)
        stale = bool(fp_mismatch or (age_days > max_age and getattr(self.config, "enforce_calibration_age", True)))

        level = short_cal.get(
            "level",
            "FULL" if short_cal.get("steps_completed") == ["S0", "S1", "S2", "S3", "S4", "S5", "S6"] else "BASIC",
        )
        advisory_steps = ["recalibration_fingerprint_mismatch"] if fp_mismatch else []
        full_cal = getattr(stored, "full_calibration", None)
        if full_cal and full_cal.get("passed") and not assisted and level == "FULL":
            return {
                **base_unlocked,
                "missing_steps": advisory_steps,
                "state": "FULL_CAL_DONE",
                "calibration_level": level,
                "reason": "Optional calibration complete.",
                "stale": stale,
                "assisted": False,
            }
        reason = (
            "Camera or mode changed since optional calibration; board stays unlocked with current setup."
            if stale
            else ("Optional calibration saved (Basic)." if level == "BASIC" else "Profile calibrated and ready.")
        )
        return {
            **base_unlocked,
            "missing_steps": advisory_steps,
            "state": "READY",
            "calibration_level": level,
            "full_calibration_reason": "Optional calibration saved (Basic).",
            "reason": reason,
            "stale": stale,
            "assisted": assisted,
        }

    def _on_recognition_result(self, word_id, state):
        with self.lock:
            self.session.canvas.invalidate()
            raw_sent = self._sentence_text_locked()
            self._composed_sentence_cache = self.sentence_composer.compose_stage1(
                raw_sent,
                input_mode=self.recognition_mode,
            )

    def _clear_live_buffers_locked(self):
        self.frame = self.last_frame = self.tip_xy = None
        with self.raw_lock:
            self.raw_frame = self.raw_timestamp = None
            self.raw_seq += 1
        self.preview_cache = self.preview_width = self.preview_height = self.preview_encode_ms = None
        self.camera_ready = False
        self.trail.clear()
        self.last_finger_overlay = None
        self.last_finger_warning = None
        self.last_pinch_ratio = None
        self._transient_infer_error = False
        self.capture_fps = self.tracking_fps = 0.0
        self._last_infer_done_t = None
        self.last_cap_info = {
            "enabled": bool(getattr(self.config, "cap_mode", False)),
            "strategy": normalize_cap_strategy(getattr(self.config, "cap_assist_strategy", "CAP_HYBRID")),
            "xy": None,
            "conf": 0.0,
            "source": "mediapipe",
            "roi_box": None,
        }
        self.cap_tracker.reset()

    def _monotonic_packet_ts_locked(self, timestamp: float, now: float) -> float:
        """Advance identical-tick capture timestamps minimally so sequential frames never fail <= checks."""
        prev_ts = self.raw_timestamp if self.raw_timestamp is not None else self.last_frame
        if prev_ts is not None and timestamp <= prev_ts:
            if (prev_ts - timestamp) < 0.025 and (now - timestamp) <= 0.050:
                return prev_ts + 1e-4
        return timestamp

    @staticmethod
    def _infer_now(timestamp: float, now: float) -> float:
        """Ensure sub-tick nudged timestamps are never treated as future frames."""
        if now < timestamp and (timestamp - now) <= 0.025:
            return timestamp
        return now

    def _tracking_capability_status_locked(self, cfg: Config | None = None) -> tuple[str, str | None]:
        c = cfg or self.config
        mode = normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND"))
        strategy = normalize_cap_strategy(getattr(c, "cap_assist_strategy", "CAP_HYBRID"))
        cap_on = bool(c.cap_mode or mode == "COLOR_CAP_FINGER")
        if mode == "COLOR_CAP_FINGER" and strategy == "CAP_ONLY" and c.trigger_mode == "pinch":
            return (
                "PINCH_REQUIRES_HAND_SKELETON",
                "Pinch trigger requires a hand skeleton; switch trigger to Hold Space or Toggle Space (or use CAP_HYBRID).",
            )
        if mode == "COLOR_CAP_FINGER" and strategy == "CAP_ONLY":
            if self.cap_color_target is None:
                return (
                    "CAP_UNCALIBRATED",
                    "Color Cap Only mode is ON — switch to Standard Hand or select a cap color.",
                )
            return (
                "CAP_ONLY_ACTIVE",
                "Color Cap Only mode is ON — switch to Standard Hand",
            )
        if cap_on and self.cap_color_target is None:
            return (
                "CAP_UNCALIBRATED",
                "Select a cap color preset or click on the colored cap in preview to calibrate.",
            )
        if cap_on and self.last_cap_info.get("source") == "cap":
            return ("CAP_LOCKED", None)
        if cap_on and strategy == "CAP_HYBRID":
            return ("CAP_FALLBACK", None)
        return ("OK", None)

    @staticmethod
    def _finger_display_label(finger_name: str, cfg: Config) -> str:
        name = str(finger_name or "index").strip().lower()
        idx = cfg.fingers.get(name, cfg.index_tip)
        pretty = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Little"}.get(name, name.title())
        return f"{pretty} ({idx})"

    def _style_from_config_locked(self) -> FingerStyleConfig:
        return FingerStyleConfig(
            overlay_mode=getattr(self.config, "overlay_mode", OverlayMode.FULL_SKELETON.value),
            finger_color=getattr(self.config, "finger_color", "#38bdf8"),
            multi_finger_colors=tuple(getattr(self.config, "multi_finger_colors", ("#f97316", "#38bdf8", "#22c55e", "#a855f7", "#ec4899"))),
            tip_radius=int(getattr(self.config, "tip_radius", 10)),
            bone_thickness=int(getattr(self.config, "bone_thickness", 3)),
            trail_length=int(getattr(self.config, "trail_length", 16)),
            non_active_opacity=float(getattr(self.config, "non_active_opacity", 0.0)),
            cap_mode=bool(getattr(self.config, "cap_mode", False)),
            cap_conf_threshold=float(getattr(self.config, "cap_conf_threshold", 0.55)),
        )

    def _pipeline_snapshot_locked(self) -> dict:
        c = self.config
        dc = self.dataset_config
        t_mode = normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND"))
        cap_strategy = normalize_cap_strategy(getattr(c, "cap_assist_strategy", "CAP_HYBRID"))
        t_status, t_reason = self._tracking_capability_status_locked(c)
        return {
            "hand": c.preferred_handedness or (self.profile_settings.handedness if self.profile_settings else "Right"),
            "mirror_state": bool(c.mirror),
            "pen_finger": c.pen_finger,
            "track_selected_finger": bool(getattr(c, "track_selected_finger", False)),
            "tracking_mode": t_mode,
            "tracking_anchor": normalize_tracking_anchor(getattr(c, "tracking_anchor", "stabilized_tip")),
            "smoothness_preset": normalize_smoothness_preset(getattr(c, "smoothness_preset", "smooth")),
            "deadband_px": float(getattr(c, "deadband_px", 3.0)),
            "min_point_dist_px": float(getattr(c, "min_point_dist_px", 2.5)),
            "browser_gpu_tracking": bool(getattr(c, "browser_gpu_tracking", False)),
            "tracking_status": t_status,
            "tracking_reason": t_reason,
            "finger_warning": self.last_finger_warning,
            "homography_active": getattr(c, "reach_quad", None) is not None,
            "baseline_palm_scale": float(getattr(c, "baseline_palm_scale", 0.0) or 0.0),
            "pinch_requires_hand_skeleton": t_status == "PINCH_REQUIRES_HAND_SKELETON",
            "cap_assist_strategy": cap_strategy,
            "cap_color_preset": getattr(c, "cap_color_preset", None),
            "cap_presets": list_cap_presets(),
            "trigger_mode": c.trigger_mode,
            "dataset_trigger": dc.trigger,
            "pinch_pair": list(getattr(c, "pinch_pair", ("thumb", "index"))),
            "pinch_on": float(c.pinch_on),
            "pinch_off": float(c.pinch_off),
            "reach_box": list(c.reach_box),
            "min_cutoff": float(c.min_cutoff),
            "beta": float(c.beta),
            "d_cutoff": float(c.d_cutoff),
            "overlay_mode": getattr(c, "overlay_mode", "FULL_SKELETON"),
            "finger_color": getattr(c, "finger_color", "#38bdf8"),
            "multi_finger_colors": list(getattr(c, "multi_finger_colors", ())),
            "tip_radius": int(getattr(c, "tip_radius", 10)),
            "bone_thickness": int(getattr(c, "bone_thickness", 3)),
            "trail_length": int(getattr(c, "trail_length", 16)),
            "non_active_opacity": float(getattr(c, "non_active_opacity", 0.0)),
            "cap_mode": bool(getattr(c, "cap_mode", False)),
            "cap_conf_threshold": float(getattr(c, "cap_conf_threshold", 0.55)),
            "idle_timeout_s": float(dc.idle_timeout_s),
            "pre_roll_s": float(dc.pre_roll_s),
            "block_length_s": float(dc.block_length_s),
            "rest_s": float(dc.rest_s),
            "min_fps_gate": float(dc.min_fps_gate),
            "min_visible_hand_pct": float(dc.min_visible_hand_pct),
            "guide_mode": dc.guide_mode,
            "stay_on_target": bool(dc.stay_on_target),
            "variation_nudge": bool(dc.variation_nudge),
        }

    def _ensure_camera_running_locked(self, mode: str = "calibration") -> dict:
        already_live = bool(
            self.enabled
            and self.camera_ready
            and self.active_capture is not None
            and not getattr(self.active_capture, "released", False)
            and not getattr(self.active_capture, "error", None)
        )
        if already_live:
            self._start_mode = mode
            self.calibrating = (mode == "calibration")
            self.error = None
            return {"reused": True, "holder": None, "error": None}
        err, skipped_enum = self._resolve_for_capture_start_locked()
        if err is not None:
            self.camera_lifecycle.mark_error(err)
            return {"reused": False, "holder": None, "error": err}
        if self.active_capture is not None or self._open_holder is not None:
            self._release_capture_locked()
        self.epoch += 1
        self._clear_live_buffers_locked()
        self.enabled = True
        self.space_held = False
        self._toggle_space_held = False
        self.calibrating = (mode == "calibration")
        self.error = None
        self.tracker_error = None
        self._start_mode = mode
        self._camera_start_clock = self.clock()
        self._camera_fallback_tried = False
        self.camera_lifecycle.begin_start(enumeration_skipped=skipped_enum)
        holder = self._kick_capture_locked()
        self.inference_wake.set()
        return {"reused": False, "holder": holder, "error": None}

    def _activate_profile(self, entry):
        folder = self.library.folder(entry["id"])
        stored = ProfileStorage(folder / PROFILE_FILENAME).load()
        trig_val = stored.pen_trigger or stored.trigger_mode
        if trig_val == "HOLD_SPACE":
            trig_val = "space"
        elif trig_val == "TOGGLE_SPACE":
            trig_val = "toggle_space"
        elif trig_val == "PINCH":
            trig_val = "pinch"
        config = replace(
            self.base_config,
            pen_finger=getattr(stored, "preferred_pen_finger", "index"),
            track_selected_finger=bool(getattr(stored, "track_selected_finger", False)),
            trigger_mode=trig_val,
            pinch_pair=tuple(getattr(stored, "pinch_pair", ("thumb", "index"))),
            pinch_on=float(getattr(stored, "pinch_on", self.base_config.pinch_on)),
            pinch_off=float(getattr(stored, "pinch_off", self.base_config.pinch_off)),
            reach_box=stored.reach_box,
            min_cutoff=stored.min_cutoff,
            beta=stored.beta,
            d_cutoff=stored.d_cutoff,
            gain_x=stored.gain_x,
            gain_y=stored.gain_y,
            linked_gain=stored.linked_gain,
            preferred_handedness=(stored.handedness if stored.handedness in ("Left", "Right", "Auto") else stored.hand),
            overlay_mode=getattr(stored, "overlay_mode", self.base_config.overlay_mode),
            finger_color=getattr(stored, "finger_color", self.base_config.finger_color),
            multi_finger_colors=tuple(getattr(stored, "multi_finger_colors", self.base_config.multi_finger_colors)),
            tip_radius=int(getattr(stored, "tip_radius", self.base_config.tip_radius)),
            bone_thickness=int(getattr(stored, "bone_thickness", self.base_config.bone_thickness)),
            trail_length=int(getattr(stored, "trail_length", self.base_config.trail_length)),
            non_active_opacity=float(getattr(stored, "non_active_opacity", self.base_config.non_active_opacity)),
            tracking_mode=normalize_tracking_mode(getattr(stored, "tracking_mode", self.base_config.tracking_mode)),
            tracking_anchor=normalize_tracking_anchor(getattr(stored, "tracking_anchor", self.base_config.tracking_anchor)),
            cap_mode=bool(getattr(stored, "cap_mode", self.base_config.cap_mode)),
            cap_conf_threshold=float(getattr(stored, "cap_conf_threshold", self.base_config.cap_conf_threshold)),
            cap_assist_strategy=normalize_cap_strategy(getattr(stored, "cap_assist_strategy", self.base_config.cap_assist_strategy)),
            cap_color_preset=getattr(stored, "cap_color_preset", self.base_config.cap_color_preset),
            setup_file=str(folder / "my_setup.json"),
            calibration_file=str(folder / "airwrite-config.json"),
            output=str(folder / "exports" / "airwriting.png"),
        ).validate()
        self.cap_color_target = getattr(stored, "cap_color_target", None)
        if self.cap_color_target is None and config.cap_color_preset in CAP_COLOR_PRESETS:
            self.cap_color_target = preset_cap_target(config.cap_color_preset)
        self.cap_tracker.reset()
        ds_trig = (
            TriggerType.PINCH.value
            if trig_val == "pinch"
            else (TriggerType.TOGGLE_SPACE.value if trig_val == "toggle_space" else TriggerType.HOLD_SPACE.value)
        )
        self.dataset_config = replace(
            self.dataset_config,
            trigger=ds_trig,
            pinch_pair=tuple(config.pinch_pair),
            pinch_on=float(config.pinch_on),
            pinch_off=float(config.pinch_off),
            idle_timeout_s=float(getattr(stored, "idle_timeout_s", self.dataset_config.idle_timeout_s)),
            pre_roll_s=float(getattr(stored, "pre_roll_s", self.dataset_config.pre_roll_s)),
            block_length_s=float(getattr(stored, "block_length_s", self.dataset_config.block_length_s)),
            rest_s=float(getattr(stored, "rest_s", self.dataset_config.rest_s)),
            min_fps_gate=float(getattr(stored, "min_fps_gate", self.dataset_config.min_fps_gate)),
            min_visible_hand_pct=float(getattr(stored, "min_visible_hand_pct", self.dataset_config.min_visible_hand_pct)),
            guide_mode=str(getattr(stored, "guide_mode", self.dataset_config.guide_mode)),
            stay_on_target=bool(getattr(stored, "stay_on_target", self.dataset_config.stay_on_target)),
            variation_nudge=bool(getattr(stored, "variation_nudge", self.dataset_config.variation_nudge)),
        ).validate()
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
        store_path = folder / "personal_handwriting.json"
        if self.local_recognizer is not None and hasattr(self.local_recognizer, "set_personal_store_path"):
            self.local_recognizer.set_personal_store_path(store_path)
        if self.provider is not None and self.provider is not self.local_recognizer and hasattr(self.provider, "set_personal_store_path"):
            self.provider.set_personal_store_path(store_path)
        if self.provider is not None:
            try:
                self.provider_available_cached = tuple(self.provider.available())
                self.provider_unavailable_reason = self.provider_available_cached[1]
            except Exception:
                pass
        self.config, self.session, self.tracker = config, new_session, HandTracker(config)
        self.practice, self.profile_settings = practice, stored
        self.tuning_report = {}
        self.profile = dict(entry, folder=str(folder))
        self.profiles = self.library.list_profiles()
        self.epoch += 1
        self._clear_live_buffers_locked()
        self.calibrating = self.space_held = self._toggle_space_held = False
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
        self._invalidate_dataset_cache_locked()
        self.message = f"Active profile: {entry['name']}."

    def _save_settings(self, config, **changes):
        if not self.profile:
            return
        ds = self.dataset_config
        if "palm_scale" not in changes:
            changes["palm_scale"] = float(getattr(config, "baseline_palm_scale", 0.0) or getattr(self.profile_settings, "palm_scale", 0.0) or 0.0)
        settings = replace(
            self.profile_settings,
            name=self.profile["name"],
            hand=config.preferred_handedness or self.profile_settings.hand,
            handedness=config.preferred_handedness or self.profile_settings.handedness,
            reach_box=config.reach_box,
            reach_quad=getattr(config, "reach_quad", None),
            min_cutoff=config.min_cutoff,
            beta=config.beta,
            d_cutoff=config.d_cutoff,
            trigger_mode=config.trigger_mode,
            pen_trigger=config.trigger_mode,
            preferred_pen_finger=config.pen_finger,
            track_selected_finger=bool(getattr(config, "track_selected_finger", False)),
            mirror_state=bool(config.mirror),
            overlay_mode=config.overlay_mode,
            finger_color=config.finger_color,
            multi_finger_colors=tuple(config.multi_finger_colors),
            tip_radius=int(config.tip_radius),
            bone_thickness=int(config.bone_thickness),
            trail_length=int(config.trail_length),
            non_active_opacity=float(config.non_active_opacity),
            tracking_mode=normalize_tracking_mode(config.tracking_mode),
            tracking_anchor=normalize_tracking_anchor(getattr(config, "tracking_anchor", "stabilized_tip")),
            cap_mode=bool(config.cap_mode),
            cap_color_target=self.cap_color_target,
            cap_conf_threshold=float(config.cap_conf_threshold),
            cap_assist_strategy=normalize_cap_strategy(config.cap_assist_strategy),
            cap_color_preset=config.cap_color_preset,
            pinch_pair=tuple(config.pinch_pair),
            pinch_on=float(config.pinch_on),
            pinch_off=float(config.pinch_off),
            idle_timeout_s=float(ds.idle_timeout_s),
            pre_roll_s=float(ds.pre_roll_s),
            block_length_s=float(ds.block_length_s),
            rest_s=float(ds.rest_s),
            min_fps_gate=float(ds.min_fps_gate),
            min_visible_hand_pct=float(ds.min_visible_hand_pct),
            guide_mode=str(ds.guide_mode),
            stay_on_target=bool(ds.stay_on_target),
            variation_nudge=bool(ds.variation_nudge),
            **changes,
        )
        ProfileStorage(Path(self.profile["folder"]) / PROFILE_FILENAME).save(settings)
        self.profile_settings = settings

    def _apply_customization_locked(self, payload: dict) -> dict:
        c = self.config
        cfg_updates: dict = {}
        if "mirror" in payload:
            if not isinstance(payload["mirror"], bool):
                raise ValueError("mirror must be a boolean")
            cfg_updates["mirror"] = payload["mirror"]
        if "beta" in payload:
            cfg_updates["beta"] = float(payload["beta"])
        if "min_cutoff" in payload:
            cfg_updates["min_cutoff"] = float(payload["min_cutoff"])
        if "d_cutoff" in payload:
            cfg_updates["d_cutoff"] = float(payload["d_cutoff"])
        if "pen_finger" in payload:
            cfg_updates["pen_finger"] = str(payload["pen_finger"])
            if "track_selected_finger" not in payload:
                cfg_updates["track_selected_finger"] = True
        if "track_selected_finger" in payload:
            cfg_updates["track_selected_finger"] = bool(payload["track_selected_finger"])
        if "preferred_handedness" in payload or "hand" in payload:
            hval = payload.get("preferred_handedness", payload.get("hand"))
            cfg_updates["preferred_handedness"] = None if hval in (None, "") else str(hval)
        if "trigger_mode" in payload:
            tm = str(payload["trigger_mode"]).strip()
            tm_norm = {"HOLD_SPACE": "space", "TOGGLE_SPACE": "toggle_space", "PINCH": "pinch"}.get(tm.upper(), tm)
            if self.collect is not None and tm_norm != c.trigger_mode:
                raise ValueError("INVALID_STATE: Finish & Exit Collect Data before changing trigger mode.")
            cfg_updates["trigger_mode"] = tm_norm
        if "pinch_pair" in payload:
            pair = payload["pinch_pair"]
            if isinstance(pair, str) and "+" in pair:
                pair = [x.strip() for x in pair.split("+", 1)]
            cfg_updates["pinch_pair"] = tuple(str(x) for x in pair)
        if "pinch_on" in payload:
            cfg_updates["pinch_on"] = float(payload["pinch_on"])
        if "pinch_off" in payload:
            cfg_updates["pinch_off"] = float(payload["pinch_off"])
        if "overlay_mode" in payload:
            cfg_updates["overlay_mode"] = str(payload["overlay_mode"])
        if "finger_color" in payload:
            cfg_updates["finger_color"] = str(payload["finger_color"]).lower()
        if "multi_finger_colors" in payload:
            cfg_updates["multi_finger_colors"] = tuple(str(x).lower() for x in payload["multi_finger_colors"])
        if "tip_radius" in payload:
            cfg_updates["tip_radius"] = int(payload["tip_radius"])
        if "bone_thickness" in payload:
            cfg_updates["bone_thickness"] = int(payload["bone_thickness"])
        if "trail_length" in payload:
            cfg_updates["trail_length"] = int(payload["trail_length"])
        if "non_active_opacity" in payload:
            cfg_updates["non_active_opacity"] = float(payload["non_active_opacity"])
        if "cap_mode" in payload:
            cfg_updates["cap_mode"] = bool(payload["cap_mode"])
        if "cap_conf_threshold" in payload:
            cfg_updates["cap_conf_threshold"] = float(payload["cap_conf_threshold"])
        if "browser_gpu_tracking" in payload:
            cfg_updates["browser_gpu_tracking"] = bool(payload["browser_gpu_tracking"])
        if "smoothness_preset" in payload:
            sp_name = normalize_smoothness_preset(payload["smoothness_preset"])
            cfg_updates["smoothness_preset"] = sp_name
            for k, v in SMOOTHNESS_PRESETS[sp_name].items():
                if k not in payload:
                    cfg_updates[k] = float(v)
        if "tracking_mode" in payload:
            t_mode = normalize_tracking_mode(payload["tracking_mode"])
            cfg_updates["tracking_mode"] = t_mode
            if t_mode == "COLOR_CAP_FINGER" and "cap_mode" not in payload:
                cfg_updates["cap_mode"] = True
            elif t_mode in ("LOCKED_HAND", "ANYONE_HAND") and "cap_mode" not in payload:
                cfg_updates["cap_mode"] = False
        if "cap_assist_strategy" in payload:
            cfg_updates["cap_assist_strategy"] = normalize_cap_strategy(payload["cap_assist_strategy"])
        if "tracking_anchor" in payload:
            cfg_updates["tracking_anchor"] = normalize_tracking_anchor(payload["tracking_anchor"])
        if "cap_color_preset" in payload:
            p_raw = payload["cap_color_preset"]
            if p_raw in (None, "", "custom"):
                cfg_updates["cap_color_preset"] = None
            else:
                p_id = str(p_raw).strip().lower()
                self.cap_color_target = preset_cap_target(p_id)
                cfg_updates["cap_color_preset"] = p_id
                if "cap_mode" not in payload:
                    cfg_updates["cap_mode"] = True

        candidate = replace(c, **cfg_updates).validate()
        # Validate finger hex colors strictly via FingerStyleConfig
        FingerStyleConfig(
            overlay_mode=candidate.overlay_mode,
            finger_color=candidate.finger_color,
            multi_finger_colors=tuple(candidate.multi_finger_colors),
            tip_radius=candidate.tip_radius,
            bone_thickness=candidate.bone_thickness,
            trail_length=candidate.trail_length,
            non_active_opacity=candidate.non_active_opacity,
            cap_mode=candidate.cap_mode,
            cap_conf_threshold=candidate.cap_conf_threshold,
        ).validate()

        ds_updates: dict = {}
        for k in ("idle_timeout_s", "pre_roll_s", "block_length_s", "rest_s", "min_fps_gate", "min_visible_hand_pct"):
            if k in payload:
                ds_updates[k] = float(payload[k])
        if "guide_mode" in payload:
            ds_updates["guide_mode"] = str(payload["guide_mode"])
        if "stay_on_target" in payload:
            ds_updates["stay_on_target"] = bool(payload["stay_on_target"])
        if "variation_nudge" in payload:
            ds_updates["variation_nudge"] = bool(payload["variation_nudge"])
        ds_trig = (
            TriggerType.PINCH.value
            if candidate.trigger_mode == "pinch"
            else (TriggerType.TOGGLE_SPACE.value if candidate.trigger_mode == "toggle_space" else TriggerType.HOLD_SPACE.value)
        )
        ds_updates["trigger"] = ds_trig
        ds_updates["pinch_pair"] = tuple(candidate.pinch_pair)
        ds_updates["pinch_on"] = float(candidate.pinch_on)
        ds_updates["pinch_off"] = float(candidate.pinch_off)
        new_ds_cfg = replace(self.dataset_config, **ds_updates).validate()

        # Terminate active stroke BEFORE changing coordinates/trigger/tracking mode so no bridge line forms
        self.session.interrupt()
        self.space_held = False
        self._toggle_space_held = False
        self.trail.clear()
        self.session.filter.reset()
        self._infer_gen += 1
        if any(k in cfg_updates for k in ("tracking_mode", "tracking_anchor", "preferred_handedness", "cap_mode", "cap_assist_strategy", "cap_color_preset", "pen_finger")):
            self.tracker.reset_lock()
            self.cap_tracker.reset()

        for key in cfg_updates:
            setattr(c, key, getattr(candidate, key))
        self.session.config = c
        self.tracker.config = c
        self.dataset_config = new_ds_cfg
        if self.collect is not None:
            self.collect.set_studio_options(
                stay_on_target=new_ds_cfg.stay_on_target,
                guide_mode=new_ds_cfg.guide_mode,
                variation_nudge=new_ds_cfg.variation_nudge,
                pipeline_snapshot=self._pipeline_snapshot_locked(),
            )
        if self.profile:
            self._save_settings(candidate)
        self.tuning_report = {}
        return self._pipeline_snapshot_locked()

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
                collect_resting = (self.collect is not None and self.collect.state().get("phase") == RecorderPhase.REST.value)
                if collect_resting:
                    self.session.pause()
                else:
                    self.session.resume()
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
                raise ValueError("CAMERA_NOT_LIVE: Start the camera before starting Collect Data.")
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
                recorder.skip_anchor()
                trig = str(recorder.config.trigger).upper()
                trig_mode = "pinch" if trig == "PINCH" else ("toggle_space" if trig == "TOGGLE_SPACE" else "space")
                collect_cfg = replace(self.config, trigger_mode=trig_mode)
                recorder.app_config = collect_cfg
            else:
                proto = str(payload.get("protocol_id", "PILOT")).upper()
                seed = int(payload.get("seed", 0))
                sess_idx = int(payload.get("session_index", len(self.dataset_storage.list_sessions(writer_id=wid))))
                raw_trig = str(payload.get("trigger", self.dataset_config.trigger)).strip().upper()
                trig = {
                    "SPACE": "HOLD_SPACE",
                    "HOLD_SPACE": "HOLD_SPACE",
                    "TOGGLE_SPACE": "TOGGLE_SPACE",
                    "PINCH": "PINCH",
                }.get(raw_trig, raw_trig)
                dist_tag = str(payload.get("distance_tag", "normal"))
                light_tag = str(payload.get("lighting_tag", getattr(self.profile_settings, "lighting_tag", "normal")))
                stay_on = bool(payload.get("stay_on_target", self.dataset_config.stay_on_target))
                guide_mode = str(payload.get("guide_mode", self.dataset_config.guide_mode))
                var_nudge = bool(payload.get("variation_nudge", self.dataset_config.variation_nudge))
                skip_anchor = bool(payload.get("skip_anchor", True))
                raw_reps = payload.get("target_reps")
                tgt_reps = int(raw_reps) if (raw_reps is not None and str(raw_reps).strip() != "") else None
                dcfg = replace(
                    self.dataset_config,
                    trigger=trig,
                    hand=self.profile_settings.handedness,
                    mirror_state=bool(self.config.mirror),
                    guide_mode=guide_mode,
                    stay_on_target=stay_on,
                    variation_nudge=var_nudge,
                ).validate()
                plan = build_session_plan(
                    proto,
                    seed=seed,
                    session_index=sess_idx,
                    config=dcfg,
                    distance_tag=dist_tag,
                    lighting_tag=light_tag,
                )
                trig_mode = "pinch" if trig == "PINCH" else ("toggle_space" if trig == "TOGGLE_SPACE" else "space")
                collect_cfg = replace(self.config, trigger_mode=trig_mode)
                fp = self._capture_fingerprint_locked()
                pipe_snap = dict(self._pipeline_snapshot_locked(), trigger_mode=trig_mode, dataset_trigger=trig)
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
                    skip_anchor=skip_anchor,
                    stay_on_target=stay_on,
                    target_reps=tgt_reps,
                    guide_mode=guide_mode,
                    variation_nudge=var_nudge,
                    pipeline_snapshot=pipe_snap,
                    cleaner_config=self.training_studio.cleaner_config(wid),
                )
                custom_tgts = payload.get("custom_targets")
                custom_tgt = payload.get("custom_target")
                if isinstance(custom_tgts, list) and any(str(x or "").strip() for x in custom_tgts):
                    recorder.set_custom_targets(
                        [str(x) for x in custom_tgts],
                        reps=tgt_reps,
                        stay_on_target=stay_on,
                        guide_mode=guide_mode,
                        replace_queue=True,
                    )
                elif isinstance(custom_tgt, str) and custom_tgt.strip():
                    recorder.set_custom_target(custom_tgt, reps=tgt_reps, stay_on_target=stay_on, guide_mode=guide_mode)
            self.session.interrupt()
            self.space_held = False
            self._toggle_space_held = False
            self.collect_free_session = self.session
            if self._pre_collect_dataset_config is None:
                self._pre_collect_dataset_config = self.dataset_config
            self.session = InkSession(collect_cfg, VectorCanvas(collect_cfg, self.clock, practice=True))
            self.session.resume()
            self.config = collect_cfg
            self.dataset_config = recorder.config
            self.tracker = HandTracker(collect_cfg)
            self.collect = recorder
            self.message = f"Collect Data started ({recorder.plan.protocol_id}, session {recorder.session_id})."
        elif self.collect is None:
            raise ValueError("INVALID_STATE: Start Collect Data before sending collection commands.")
        elif action == "collect_exit":
            self._close_collect_locked()
            self.message = "Collect Data closed. Earlier samples were persisted safely."
        elif action == "collect_skip_anchor":
            self.collect.skip_anchor()
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Anchor skipped. Ready to record."
        elif action == "collect_confirm":
            self.collect.confirm_sample()
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
        elif action == "collect_redo":
            self.collect.redo_sample(sample_id=payload.get("sample_id"))
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Sample reset for redo."
        elif action == "collect_discard":
            self.collect.discard_sample(sample_id=payload.get("sample_id"))
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = "Sample discarded cleanly."
        elif action == "collect_set_target":
            raw_reps = payload.get("target_reps")
            reps = int(raw_reps) if (raw_reps is not None and str(raw_reps).strip() != "") else None
            stay = payload.get("stay_on_target")
            preset_cat = payload.get("preset_id") or payload.get("target_preset")
            custom_tgts = payload.get("custom_targets")
            if preset_cat and not custom_tgts:
                custom_tgts = resolve_target_catalogue(str(preset_cat))
            if isinstance(custom_tgts, list) and any(str(x or "").strip() for x in custom_tgts):
                self.collect.set_custom_targets(
                    [str(x) for x in custom_tgts],
                    reps=reps,
                    stay_on_target=bool(stay) if stay is not None else False,
                    guide_mode=payload.get("guide_mode"),
                    replace_queue=True,
                )
            else:
                self.collect.set_custom_target(
                    str(payload.get("target_text") or ""),
                    reps=reps,
                    stay_on_target=bool(stay) if stay is not None else None,
                    guide_mode=payload.get("guide_mode"),
                )
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            self.message = f"Target switched to {self.collect.current_prompt.target_text!r}."
        elif action == "collect_repeat_target":
            cnt = int(payload.get("count", 1))
            self.collect.repeat_current_target(count=cnt)
            self.message = f"Queued +{cnt} extra repeat(s) of current target."
        elif action == "collect_next_target":
            self.collect.next_target()
            self.space_held = False
            self._toggle_space_held = False
            self.session.interrupt()
            self.session.canvas.clear()
            self.session.resume()
            nxt = self.collect.current_prompt
            self.message = (
                f"Moved to next target: {nxt.target_text!r}."
                if nxt is not None else "Collection targets finished."
            )
        elif action == "collect_studio_options":
            raw_reps = payload.get("target_reps")
            clear_reps = "target_reps" in payload and (raw_reps is None or str(raw_reps).strip() == "")
            reps = int(raw_reps) if (raw_reps is not None and str(raw_reps).strip() != "") else None
            self.collect.set_studio_options(
                stay_on_target=payload.get("stay_on_target"),
                target_reps=reps,
                clear_target_reps=clear_reps,
                guide_mode=payload.get("guide_mode"),
                variation_nudge=payload.get("variation_nudge"),
                pipeline_snapshot=self._pipeline_snapshot_locked(),
            )
            if "guide_mode" in payload or "stay_on_target" in payload or "variation_nudge" in payload:
                self.dataset_config = replace(
                    self.dataset_config,
                    guide_mode=self.collect.guide_mode,
                    stay_on_target=self.collect.stay_on_target,
                    variation_nudge=self.collect.variation_nudge,
                ).validate()
                if self.profile:
                    self._save_settings(self.config)
            self.message = "Studio options updated."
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
        if action != "collect_studio_options":
            self.space_held = False
            self._toggle_space_held = False
        self._invalidate_dataset_cache_locked()

    def _close_collect_locked(self):
        if self.collect is not None:
            try:
                self.collect.close()
            except Exception as exc:
                logger.warning("Failed to flush dataset session on close: %s", exc)
            self.collect = None
            self._invalidate_dataset_cache_locked()
        if self.collect_free_session is not None:
            self.session.pause()
            self.session = self.collect_free_session
            self.collect_free_session = None
            self.config = self.session.config
            self.tracker = HandTracker(self.config)
            if self._pre_collect_dataset_config is not None:
                self.dataset_config = self._pre_collect_dataset_config
                self._pre_collect_dataset_config = None
            if self.enabled:
                collect_resting = (self.collect is not None and self.collect.state().get("phase") == RecorderPhase.REST.value)
                if collect_resting:
                    self.session.pause()
                else:
                    self.session.resume()
            else:
                self.session.pause()

    @staticmethod
    def _finite_xy_pair(point) -> tuple[float, float] | None:
        if point is None or isinstance(point, (str, bytes)):
            return None
        try:
            if len(point) < 2:
                return None
            px, py = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        return (px, py)

    def _safe_map_reach_locked(self, point, *, palm_scale: float | None = None) -> tuple[float, float] | None:
        xy = self._finite_xy_pair(point)
        if xy is None:
            return None
        ps = None
        if palm_scale is not None:
            try:
                cand_ps = float(palm_scale)
                if math.isfinite(cand_ps):
                    ps = cand_ps
            except (TypeError, ValueError):
                ps = None
        try:
            mapped = map_reach(xy, self.config, palm_scale=ps)
        except Exception as exc:
            logger.warning("Reach mapping failed for point=%r: %s", xy, exc)
            return self.session.cursor
        return self._finite_xy_pair(mapped) or self.session.cursor

    def _observe_track(self, track, frame_age_ms=0.0, raw_frame=None, precomputed_cap=None):
        mode = normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND"))
        strategy = normalize_cap_strategy(getattr(self.config, "cap_assist_strategy", "CAP_HYBRID"))
        cap_only = (mode == "COLOR_CAP_FINGER" and strategy == "CAP_ONLY")
        det = None if cap_only else self.tracker.last_detection
        lm = det.landmarks if det is not None else None
        style = self._style_from_config_locked()
        active_finger = self.config.pen_finger
        active_tip_idx = self.config.fingers.get(active_finger, self.config.index_tip)
        lm_ok = bool(
            lm is not None
            and getattr(lm, "ndim", 0) == 2
            and lm.shape[0] > active_tip_idx
            and lm.shape[1] >= 2
            and np.isfinite(lm[active_tip_idx, :2]).all()
        )
        selected_mp_xy = (
            (float(lm[active_tip_idx, 0]), float(lm[active_tip_idx, 1]))
            if (track.valid and lm_ok)
            else self._finite_xy_pair(track.point_xy)
        )
        if precomputed_cap is not None:
            cap_xy = self._finite_xy_pair(precomputed_cap.get("xy"))
            cap_conf = float(precomputed_cap.get("conf", 0.0))
            roi_box = precomputed_cap.get("roi_box")
            tip_src = str(precomputed_cap.get("source", "cap"))
            fused_tip = self._finite_xy_pair(track.point_xy)
        else:
            cap_xy, cap_conf, roi_box = (None, 0.0, None)
            cap_enabled = bool(self.config.cap_mode or mode == "COLOR_CAP_FINGER")
            cap_frame = raw_frame if raw_frame is not None else self.raw_frame
            if (
                cap_enabled
                and self.cap_color_target is not None
                and cap_frame is not None
                and (track.valid or (track.reason != Reason.STALE and strategy == "CAP_HYBRID"))
            ):
                fused_tip, cap_conf, tip_src, roi_box = self.cap_tracker.update_hybrid(
                    cap_frame,
                    selected_mp_xy if track.valid else None,
                    track.palm_scale if track.valid else 0.20,
                    self.cap_color_target,
                    conf_threshold=float(self.config.cap_conf_threshold),
                    timestamp=track.timestamp,
                    max_jump=max(float(self.config.max_jump), 0.35),
                    reference_fps=float(self.config.reference_fps),
                )
                fused_tip = self._finite_xy_pair(fused_tip)
                cap_xy = fused_tip if tip_src == "cap" else None
                if not track.valid and tip_src == "cap" and cap_xy is not None:
                    track = TrackResult(
                        True,
                        Reason.OK,
                        cap_xy,
                        0.20,
                        math.inf,
                        track.timestamp,
                        tracking_mode=mode,
                        tracking_source="CAP_HYBRID",
                        cap_xy=cap_xy,
                        cap_conf=cap_conf,
                    )
            else:
                fused_tip, tip_src = fuse_tip_with_cap(
                    track.point_xy,
                    cap_xy,
                    cap_conf,
                    cap_mode=cap_enabled,
                    conf_threshold=float(self.config.cap_conf_threshold),
                )
        canon_src = canonical_tracking_source(mode, strategy, tip_src, track.valid)
        if getattr(track, "tracking_source", None) != canon_src:
            track = replace(track, tracking_source=canon_src)
        self.tip_xy = fused_tip if track.valid else None
        self.last_finger_warning = getattr(track, "finger_warning", None)
        self.last_pinch_ratio = float(track.pinch_ratio) if (track.valid and math.isfinite(track.pinch_ratio)) else None
        self.last_cap_info = {
            "enabled": bool(self.config.cap_mode or mode == "COLOR_CAP_FINGER"),
            "strategy": strategy,
            "xy": list(cap_xy) if cap_xy is not None else None,
            "conf": round(float(cap_conf), 4),
            "source": tip_src,
            "tracking_source": canon_src,
            "roi_box": roi_box,
        }
        active_anchor = normalize_tracking_anchor(getattr(track, "tracking_anchor", getattr(self.config, "tracking_anchor", "stabilized_tip")))
        use_track_tip = bool(
            tip_src == "cap"
            or cap_only
            or getattr(self.config, "track_selected_finger", False)
            or active_anchor == "whole_hand"
            or getattr(track, "stabilized_carry", False)
        )
        overlay_tip = self._finite_xy_pair(self.tip_xy if use_track_tip else selected_mp_xy)
        if track.valid and overlay_tip is not None and style.trail_length > 0:
            self.trail.append(overlay_tip)
            if len(self.trail) > style.trail_length:
                self.trail = self.trail[-style.trail_length:]
        elif not track.valid:
            self.trail.clear()

        if self.calibrating and self.calibration.state == CalState.PAUSED:
            pen_lbl = "PAUSED"
        elif not track.valid:
            pen_lbl = "TRACKING_LOST"
        else:
            pen_lbl = self.session.pen.state.value
        self.last_finger_overlay = build_finger_overlay(
            lm,
            valid=track.valid,
            pen_state=pen_lbl,
            active_finger=active_finger,
            style=style,
            trail=self.trail,
            tip_xy_override=overlay_tip,
            cap_info=self.last_cap_info,
            tracking_anchor=active_anchor,
            palm_anchor_xy=self._finite_xy_pair(getattr(track, "palm_anchor_xy", None)),
            stabilized_carry=bool(getattr(track, "stabilized_carry", False)),
            handedness=(det.handedness if (det is not None and track.valid) else None),
        )

        eff_space = self._toggle_space_held if self.config.trigger_mode == "toggle_space" else self.space_held
        if cap_only and self.config.trigger_mode == "pinch":
            track = replace(track, pinch_ratio=math.inf)
        event = self.session.update(track, eff_space, point_override=self.tip_xy if (tip_src == "cap" or cap_only) else None)
        if self.free_session is not None and event is not None:
            self.practice.observe(track.timestamp, self.tip_xy,
                                  self.session.cursor if event.append else None,
                                  track.valid, track.reason.value, eff_space, event.append)
        if self.collect is not None:
            prev_idx = self.collect._prompt_index
            prev_saved = len(self.collect._samples)
            active_raw_pt = (
                self._finite_xy_pair(self.tip_xy if (tip_src == "cap" or cap_only) else None)
                or self._finite_xy_pair(track.point_xy)
            )
            raw_2d_pt = (
                self._safe_map_reach_locked(active_raw_pt, palm_scale=track.palm_scale)
                if (track.valid and active_raw_pt is not None)
                else self.session.cursor
            )
            self.collect.observe_frame(
                track,
                det,
                space_held=self.space_held,
                frame_age_ms=frame_age_ms,
                measured_fps=self.fps if self.fps > 0 else None,
                cap_xy=cap_xy,
                cap_conf=cap_conf if cap_xy is not None else None,
                toggle_active_override=(self._toggle_space_held if self.config.trigger_mode == "toggle_space" else None),
                return_state=False,
                raw_2d_xy=raw_2d_pt,
                display_2d_xy=self.session.cursor,
            )
            if self.collect._prompt_index != prev_idx or len(self.collect._samples) != prev_saved:
                self.session.canvas.clear()
                self._dataset_cache_dirty = True
                if len(self.collect._samples) != prev_saved:
                    wid = self._writer_id_locked()
                    slices = self.collect.latest_sample_slices()
                    if wid and slices is not None:
                        try:
                            pred_out = self.training_studio.predict_live(
                                wid,
                                raw_strokes=slices["raw_strokes"],
                                landmarks=slices["landmarks"],
                                tracking_valid=slices["tracking_valid"],
                                pen_state=slices["pen_state"],
                                cap_xy=slices["cap_xy"],
                                finger=str(slices["finger"]),
                            )
                            self.last_training_prediction = pred_out.get("prediction")
                        except Exception as exc:
                            logger.exception("Live training preview prediction failed: %s", exc)

    def _interrupt_practice(self, reason):
        if self.free_session is not None:
            self.practice.interrupt(reason)
        if self.collect is not None and reason in ("camera_stopped", "server_stopped", "browser_disconnected", "camera_error", "tracker_error"):
            try:
                self.collect.flush()
            except Exception as exc:
                logger.warning("Failed to flush dataset recorder on %s: %s", reason, exc)

    def start(self):
        self.camera_lifecycle.ensure_reaper()
        if not self.worker.is_alive():
            self.worker.start()
        if not self.capture_worker.is_alive():
            self.capture_worker.start()
        if not self.preview_worker.is_alive():
            self.preview_worker.start()

    def close(self):
        self.stop_event.set()
        self.preview_event.set()
        self.capture_wake.set()
        self.inference_wake.set()
        if hasattr(self, "scheduler") and self.scheduler is not None:
            self.scheduler.close()
        for t in (self.worker, self.capture_worker, self.preview_worker):
            if t.is_alive():
                t.join(timeout=self.config.capture_join_seconds * 2)
        with self.lock:
            self._release_capture_locked()
            self._interrupt_practice("server_stopped")
            self._close_collect_locked()
            b_det = self._browser_detector
            self._browser_detector = None
        if b_det is not None:
            try:
                b_det.close()
            except Exception:
                pass
        self.camera_lifecycle.close(timeout_s=self.config.capture_join_seconds * 2)

    def _record_transient_infer_error_locked(self, exc: Exception, epoch: int | None = None) -> dict:
        code = classify_tracker_error(exc)
        err = error_payload(code, str(exc))
        self.tracker_error = err
        if (epoch is None or self.epoch == epoch) and self.enabled and (self.error is None or self._transient_infer_error):
            self.error = f"[{err['code']}] {exc}"
            self._transient_infer_error = True
        return err

    def _clear_transient_infer_error_locked(self) -> None:
        self.tracker_error = None
        if self._transient_infer_error:
            self.error = None
            self._transient_infer_error = False

    def process_browser_frame(self, payload: dict) -> dict:
        """Process one in-memory JPEG/PNG data-URL frame pushed from browser getUserMedia fallback."""
        client = payload.get("client")
        if not isinstance(client, str) or not 1 <= len(client) <= 100:
            raise ValueError("INVALID_STATE: A valid client ID is required")
        raw_img = str(payload.get("image_data_url") or payload.get("jpeg_b64") or "").strip()
        if not raw_img:
            raise ValueError("INVALID_STATE: image_data_url is required")
        if "," in raw_img and raw_img.startswith("data:"):
            raw_img = raw_img.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_img, validate=False)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.ndim != 3:
            raise ValueError("INVALID_STATE: Could not decode browser webcam frame")
        if not bool(payload.get("mirrored", False)):
            frame = cv2.flip(frame, 1)

        now = self.clock()
        t_frame = float(payload.get("timestamp_s") or now)
        if t_frame > now or (now - t_frame) > 1.0:
            t_frame = now
        with self.lock:
            self.check_browser()
            if self.owner is not None and self.owner != client:
                raise PermissionError("Another tab controls the camera. Close it before continuing here.")
            self.owner = client
            self.last_contact = now
            self.enabled = True
            self.camera_ready = True
            t_mode = normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND"))
            cap_strat = normalize_cap_strategy(getattr(self.config, "cap_assist_strategy", "CAP_HYBRID"))
            is_cap_only = (t_mode == "COLOR_CAP_FINGER" and cap_strat == "CAP_ONLY" and not self.calibrating)
            cap_target = self.cap_color_target
            cap_conf_thresh = float(self.config.cap_conf_threshold)
            stale_ms_val = float(self.config.stale_ms)
            max_jump_val = float(self.config.max_jump)
            ref_fps_val = float(self.config.reference_fps)
            lock_rel_val = float(self.config.lock_release_ms)
            model_path = self.config.model
            det_obj = self._browser_detector
            prev_frame_ts = self.last_frame
            t_frame = self._monotonic_packet_ts_locked(t_frame, now)
            infer_now = self._infer_now(t_frame, now)

        t0_inf = self.clock()
        cap_track_res = cap_info_res = None
        detections = None
        if is_cap_only:
            cap_track_res, cap_info_res = self.cap_tracker.update_cap_only(
                frame,
                t_frame,
                infer_now,
                cap_target,
                conf_threshold=cap_conf_thresh,
                stale_ms=stale_ms_val,
                max_jump=max(max_jump_val, 0.35),
                reference_fps=ref_fps_val,
                lock_release_ms=lock_rel_val,
            )
        else:
            if det_obj is None:
                if self.detector_factory is MediaPipeDetector and not Path(model_path).is_file():
                    raise FileNotFoundError(f"Model file not found: {model_path}")
                det_obj = self.detector_factory(self.config)
                with self.lock:
                    if self._browser_detector is None:
                        self._browser_detector = det_obj
                    else:
                        det_obj_extra = det_obj
                        det_obj = self._browser_detector
                        try:
                            det_obj_extra.close()
                        except Exception:
                            pass
            detections = det_obj.detect(frame, t_frame)
        t1_inf = self.clock()

        with self.lock:
            now_done = self.clock()
            self.detect_ms = (t1_inf - t0_inf) * 1000.0
            self.wait_ms = (now_done - t1_inf) * 1000.0
            with self.raw_lock:
                self.raw_seq += 1
                self.raw_frame = frame
                self.raw_timestamp = t_frame
            self.frame = frame
            self.last_frame = t_frame
            self.frame_count += 1
            if prev_frame_ts is not None and t_frame > prev_frame_ts:
                self.fps = 1.0 / max(t_frame - prev_frame_ts, 1e-4)
                self.capture_fps = self.fps
            if self._last_infer_done_t is not None and now_done > self._last_infer_done_t:
                inst_tfps = 1.0 / max(now_done - self._last_infer_done_t, 1e-4)
                self.tracking_fps = inst_tfps if self.tracking_fps <= 0 else (0.7 * self.tracking_fps + 0.3 * inst_tfps)
            self._last_infer_done_t = now_done
            self._last_raw_consumed_seq = self.raw_seq
            self.camera_lifecycle.mark_live(backend="BROWSER_WEBCAM")
            done_infer_now = self._infer_now(
                t_frame,
                t0_inf if (detections is not None or cap_track_res is not None) else now_done,
            )
            try:
                if is_cap_only and cap_track_res is not None:
                    track = cap_track_res
                else:
                    track = (
                        self.tracker.invalid(Reason.STALE, t_frame, done_infer_now)
                        if detections is None
                        else self.tracker.update(detections, t_frame, done_infer_now)
                    )
                self.reason = track.reason
                if self.session.pen.state == State.PAUSED and not self.calibrating:
                    self.session.resume()
                self._observe_track(
                    track,
                    frame_age_ms=max(0.0, (now_done - t_frame) * 1000.0),
                    raw_frame=frame,
                    precomputed_cap=cap_info_res if is_cap_only else None,
                )
                self._clear_transient_infer_error_locked()
            except Exception as exc:
                logger.exception("Browser frame tracking error: %s", exc)
                err = self._record_transient_infer_error_locked(exc)
                return {
                    "ok": False,
                    "error": err,
                    "state": self.session.pen.state.value,
                    "reason": self.reason.value,
                }
            return {
                "ok": True,
                "state": self.session.pen.state.value,
                "reason": self.reason.value,
                "tracking_source": getattr(track, "tracking_source", "mediapipe"),
                "finger_warning": self.last_finger_warning,
                "fps": round(self.fps, 1),
                "capture_fps": round(self.capture_fps, 1),
                "tracking_fps": round(self.tracking_fps, 1),
                "frame_age_ms": round(max(0.0, (now_done - t_frame) * 1000.0), 1),
                "dropped_frames": int(self.dropped_frames),
            }

    def _release_capture_locked(self):
        cap = self.active_capture
        if cap is None and self._open_holder is not None:
            cap = self._open_holder.get("capture") or self._open_holder.get("starting_capture")
        self.active_capture = None
        self._open_holder = None
        self.camera_lifecycle.begin_stop()
        if cap is not None:
            self._queued_release_caps.add(id(cap))
            self.camera_lifecycle.enqueue_release(cap, self.config.capture_join_seconds)
        else:
            self.camera_lifecycle.mark_off()
        self.capture_wake.set()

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
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Dataset consent v{rec.consent_version} saved for pseudonymous writer {wid}."
            elif action == "dataset_delete_my_data":
                if bool(payload.get("move_to_trash", False)):
                    wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                    if not wid:
                        raise ValueError("MISSING_FIELD: Select a profile before moving dataset files to Trash.")
                    reason = str(payload.get("reason") or "user_delete").strip()[:200] or "user_delete"
                    result = self.dataset_storage.trash_writer_data(wid, reason=reason, timestamp=self.wall_clock())
                    self._invalidate_dataset_cache_locked()
                    self.error = None
                    self.message = f"Moved {result['sample_count']} sample(s) for writer {wid} to Trash (recoverable)."
                    return result
                if self.profile is None or self.profile_settings is None:
                    raise ValueError("INVALID_STATE: Select a profile before deleting dataset files.")
                if self.enabled or self.calibrating:
                    raise ValueError("INVALID_STATE: Stop the camera before deleting dataset files.")
                wid = self._writer_id_locked()
                result = self.dataset_storage.delete_writer(wid)
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Deleted {result['files_removed']} dataset file(s) for writer {wid}."
            elif action == "dataset_trash_writer":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                if not wid:
                    raise ValueError("MISSING_FIELD: Select a profile before moving dataset files to Trash.")
                reason = str(payload.get("reason") or "user_delete").strip()[:200] or "user_delete"
                result = self.dataset_storage.trash_writer_data(wid, reason=reason, timestamp=self.wall_clock())
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Moved {result['sample_count']} sample(s) for writer {wid} to Trash (recoverable)."
                return result
            elif action == "dataset_trash_session":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                sid = str(payload.get("session_id") or "").strip()
                if not wid or not sid:
                    raise ValueError("MISSING_FIELD: writer_id and session_id are required to delete a session.")
                reason = str(payload.get("reason") or "user_delete").strip()[:200] or "user_delete"
                result = self.dataset_storage.trash_session(wid, sid, reason=reason, timestamp=self.wall_clock())
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Moved session {sid} to Trash (recoverable)."
                return result
            elif action == "dataset_samples_restore":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                if not wid:
                    raise ValueError("MISSING_FIELD: writer_id or active profile is required to restore samples.")
                raw_samples = payload.get("samples")
                target_lbl = str(payload.get("target") or "").strip() if payload.get("target") is not None else None
                restore_all = bool(payload.get("restore_all", False))
                if isinstance(raw_samples, list) and raw_samples:
                    res = self.dataset_storage.restore_discarded_samples(
                        wid,
                        samples=raw_samples,
                        timestamp=self.wall_clock(),
                    )
                elif target_lbl:
                    res = self.dataset_storage.restore_discarded_samples(
                        wid,
                        target=target_lbl,
                        timestamp=self.wall_clock(),
                    )
                elif restore_all:
                    res = self.dataset_storage.restore_discarded_samples(
                        wid,
                        timestamp=self.wall_clock(),
                    )
                else:
                    raise ValueError("MISSING_FIELD: Provide samples, target, or restore_all=true.")
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Restored {res['restored_count']} discarded sample(s)."
                return res
            elif action == "dataset_restore_trash":
                tid = str(payload.get("trash_id") or "").strip()
                restore_all = bool(payload.get("restore_all", False))
                if restore_all:
                    wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or None)
                    items = self.dataset_storage.list_trash(writer_id=wid)
                    restored_sessions: list[str] = []
                    restored_samples = 0
                    restored_count = 0
                    errs: list[dict[str, str]] = []
                    for item in items:
                        try:
                            r = self.dataset_storage.restore_trash(item["trash_id"])
                            restored_count += 1
                            restored_sessions.extend(r.get("restored_sessions") or [])
                            restored_samples += int(r.get("restored_samples") or 0)
                        except Exception as exc:
                            errs.append({"trash_id": item["trash_id"], "error": str(exc)})
                    self._invalidate_dataset_cache_locked()
                    self.error = None
                    self.message = f"Restored {restored_count} trash item(s) ({restored_samples} sample(s))."
                    return {
                        "ok": True,
                        "restored_count": restored_count,
                        "restored_sessions": restored_sessions,
                        "restored_samples": restored_samples,
                        "errors": errs,
                    }
                if not tid:
                    raise ValueError("MISSING_FIELD: trash_id or restore_all=true is required.")
                res = self.dataset_storage.restore_trash(tid)
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Restored {res['restored_samples']} sample(s) from Trash."
                return res
            elif action == "dataset_purge_trash":
                tid = str(payload.get("trash_id") or "").strip() or None
                empty_all = bool(payload.get("empty_all", False))
                if tid is None and not empty_all:
                    raise ValueError("MISSING_FIELD: trash_id or empty_all=true is required.")
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or None)
                res = self.dataset_storage.purge_trash(trash_id=tid, writer_id=None if tid else wid)
                self.error = None
                self.message = f"Permanently removed {res['purged_count']} item(s) from Trash."
                return res
            elif action == "dataset_sample_revise":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                sid = str(payload.get("session_id") or "").strip()
                smp_id = str(payload.get("sample_id") or "").strip()
                raw_rev = str(payload.get("revision_action") or "").strip().upper()
                status_hint = str(payload.get("status") or "").strip().lower()
                corrected_text = (
                    payload.get("corrected_text")
                    if payload.get("corrected_text") is not None
                    else payload.get("target_text")
                )
                if raw_rev:
                    rev_action = {"RESTORE": "CORRECT", "REVISE": "WRONG_TEXT"}.get(raw_rev, raw_rev)
                elif status_hint in ("discarded", "discard"):
                    rev_action = "DISCARD"
                elif status_hint in ("ok", "correct", "restored", "restore"):
                    rev_action = "CORRECT"
                elif payload.get("discarded") is True:
                    rev_action = "DISCARD"
                elif payload.get("discarded") is False or payload.get("restore") is True or payload.get("correct") is True:
                    rev_action = "CORRECT"
                elif corrected_text is not None and str(corrected_text).strip():
                    rev_action = "WRONG_TEXT"
                else:
                    rev_action = ""
                if not wid or not sid or not smp_id or not rev_action:
                    raise ValueError(
                        "MISSING_FIELD: writer_id, session_id, sample_id, and revision_action are required"
                    )
                updated = self.dataset_storage.revise_sample_label(
                    wid,
                    sid,
                    smp_id,
                    action=rev_action,
                    corrected_text=corrected_text,
                    letter_boundaries=payload.get("letter_boundaries"),
                    note=str(payload.get("note") or ""),
                    timestamp=self.wall_clock(),
                )
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Updated sample {updated.sample_id} ({rev_action.upper()})."
                return {
                    "ok": True,
                    "sample_id": updated.sample_id,
                    "session_id": sid,
                    "writer_id": wid,
                    "revision_action": rev_action,
                    "discarded": bool(updated.discarded),
                    "confirmed": bool(updated.confirmed),
                }
            elif action == "dataset_samples_bulk_discard":
                default_wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                items = payload.get("samples")
                if not isinstance(items, list) or not items:
                    raise ValueError("MISSING_FIELD: samples list is required for bulk discard")
                reason = str(payload.get("reason") or "user_discard").strip()[:200] or "user_discard"
                discarded_count = 0
                errs: list[dict[str, str]] = []
                for entry in items:
                    if not isinstance(entry, dict):
                        errs.append({"sample_id": "", "error": "Invalid sample entry"})
                        continue
                    e_wid = str(entry.get("writer_id") or default_wid).strip()
                    e_sid = str(entry.get("session_id") or "").strip()
                    e_smp = str(entry.get("sample_id") or "").strip()
                    if not e_wid or not e_sid or not e_smp:
                        errs.append({"sample_id": e_smp, "error": "Missing writer_id, session_id, or sample_id"})
                        continue
                    try:
                        self.dataset_storage.revise_sample_label(
                            e_wid,
                            e_sid,
                            e_smp,
                            action="DISCARD",
                            note=reason,
                            timestamp=self.wall_clock(),
                        )
                        discarded_count += 1
                    except Exception as exc:
                        errs.append({"sample_id": e_smp, "session_id": e_sid, "error": str(exc)})
                self._invalidate_dataset_cache_locked()
                self.error = None
                self.message = f"Discarded {discarded_count} sample(s)."
                return {"ok": True, "discarded_count": discarded_count, "errors": errs}
            elif action == "training_train_targeted":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                if not wid:
                    raise ValueError("MISSING_FIELD: Select or create a profile before training.")
                raw_targets = payload.get("targets")
                targets = [str(t).strip() for t in raw_targets if str(t).strip()] if isinstance(raw_targets, list) else []
                focus_t = str(payload.get("focus_target") or "").strip() or None
                subset_only = payload.get("subset_only")
                if subset_only is not None:
                    subset_only = bool(subset_only)
                include_flagged = bool(payload.get("include_flagged", False))
                allow_single = bool(payload.get("allow_single_session", True))
                force_p = bool(payload.get("force_promote", False))
                return self.training_studio.start_targeted_training_async(
                    wid,
                    targets=targets or None,
                    focus_target=focus_t,
                    subset_only=subset_only,
                    include_flagged=include_flagged,
                    allow_single_session=allow_single,
                    force_promote=force_p,
                )
            elif action == "training_rollback":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                if not wid:
                    raise ValueError("MISSING_FIELD: Select or create a profile before rolling back.")
                ver = payload.get("target_version")
                reg = self.training_studio.rollback_model(wid, int(ver) if ver is not None else None)
                return {"ok": True, "registry": reg, "training": self.training_studio.targeted_status(wid)}
            elif action == "swap_twin_chip":
                wid_raw = payload.get("word_id")
                chosen = str(payload.get("text") or payload.get("chosen_label") or "").strip()
                wrong_lbl = str(payload.get("wrong_label") or "").strip() or None
                if wid_raw is None or not chosen:
                    raise ValueError("MISSING_FIELD: word_id and text are required for swap_twin_chip.")
                word_id = int(wid_raw)
                old_rec = session.canvas.recognition_states.get(word_id)
                if wrong_lbl is None and old_rec is not None:
                    wrong_lbl = (getattr(old_rec, "text", None) or "").strip() or None
                session.canvas.edit_word_text(word_id, chosen)
                word_marks = [m for m in session.canvas.strokes if m.word_id == word_id]
                strokes_raw = [list(m.raw_points) for m in word_marks if m.raw_points]
                cap_only_flag = (
                    getattr(self.config, "tracking_mode", "") == "COLOR_CAP_FINGER"
                    and getattr(self.config, "cap_assist_strategy", "") == "CAP_ONLY"
                )
                learn_out = (
                    self.hybrid_recognizer.apply_swap_correction(
                        chosen,
                        strokes_raw,
                        wrong_label=wrong_lbl,
                        cap_only=cap_only_flag,
                    )
                    if strokes_raw
                    else {"ok": True, "skipped": "no_strokes"}
                )
                self._last_twin_chips.pop(word_id, None)
                self.sentence_composer.invalidate_polish()
                raw_sent = self._sentence_text_locked()
                self._composed_sentence_cache = self.sentence_composer.compose_stage1(raw_sent, input_mode=self.recognition_mode)
                self.error = None
                self.message = f"Swapped word to '{chosen}' (reversible via Undo)."
                return {"ok": True, "word_id": word_id, "text": chosen, "sentence": dict(self._composed_sentence_cache), "learn": learn_out}
            elif action == "fight_twin_start":
                raw_pair = payload.get("pair")
                if isinstance(raw_pair, list) and len(raw_pair) >= 2:
                    ta, tb = str(raw_pair[0]).strip(), str(raw_pair[1]).strip()
                else:
                    ta = str(payload.get("target_a") or "").strip()
                    tb = str(payload.get("target_b") or "").strip()
                if not ta or not tb or ta == tb:
                    raise ValueError("MISSING_FIELD: Two distinct characters (pair=[a,b]) are required for Fight-Twin.")
                pairs = max(2, min(8, int(payload.get("pairs") or 4)))
                seq = [ta if i % 2 == 0 else tb for i in range(pairs * 2)]
                started_live = False
                if self.collect is not None:
                    self.collect.set_custom_targets(seq, reps=1, stay_on_target=False, replace_queue=True)
                    started_live = True
                self.error = None
                self.message = f"Fight-Twin drill ready: {' → '.join(seq[:6])}{'…' if len(seq) > 6 else ''}"
                return {"ok": True, "pair": [ta, tb], "pairs": pairs, "sequence": seq, "started_live": started_live}
            elif action == "fight_twin_train":
                wid = str(payload.get("writer_id") or "").strip() or (self._writer_id_locked() or "")
                if not wid:
                    raise ValueError("MISSING_FIELD: Select or create a profile before Fight-Twin training.")
                raw_pair = payload.get("pair")
                if isinstance(raw_pair, list) and len(raw_pair) >= 2:
                    ta, tb = str(raw_pair[0]).strip(), str(raw_pair[1]).strip()
                else:
                    ta = str(payload.get("target_a") or "").strip()
                    tb = str(payload.get("target_b") or "").strip()
                if not ta or not tb or ta == tb:
                    raise ValueError("MISSING_FIELD: Two distinct characters (pair=[a,b]) are required for Fight-Twin training.")
                inc_flagged = bool(payload.get("include_flagged", False))
                allow_single = bool(payload.get("allow_single_session", True))
                return self.training_studio.start_fight_twin_training_async(
                    wid,
                    ta,
                    tb,
                    exclude_flagged=not inc_flagged,
                    allow_single_session=allow_single,
                )
            elif isinstance(action, str) and action.startswith("practice_"):
                self._practice_command(action, payload.get("target_id"))
            elif isinstance(action, str) and action.startswith("collect_"):
                self._collect_command(action, payload)
            elif (self.free_session is not None or self.collect is not None) and action in ("settings", "calibrate", "clear", "undo", "redo", "save"):
                raise ValueError("Finish practice or Collect Data before editing the free-writing canvas or settings.")
            elif action == 'set_recognition_mode':
                self.recognition_mode = normalize_input_mode(payload.get('mode'))
                self.message = f"Recognition mode: {self.recognition_mode}"
                return {"ok": True, "recognition_mode": self.recognition_mode}
            elif action == 'confirm_word':
                if self.free_session is not None:
                    raise ValueError('Exit practice before confirming word text.')
                wid = int(payload['word_id'])
                confirmed = str(payload.get('text', '')).strip()
                raw_guess = str(payload.get('raw_guess', '')).strip()
                session.canvas.edit_word_text(wid, confirmed)
                word_marks = [m for m in session.canvas.strokes if m.word_id == wid]
                strokes_raw = [list(m.raw_points) for m in word_marks]
                prev_tok = ""
                pp_tok = ""
                geoms = session.canvas.word_geometries
                ordered_wids = sorted(geoms.keys(), key=lambda w: geoms[w].bbox[0]) if geoms else []
                if wid in ordered_wids:
                    idx = ordered_wids.index(wid)
                    if idx >= 1:
                        rs = session.canvas.recognition_states.get(ordered_wids[idx - 1])
                        prev_tok = (getattr(rs, "text", None) or "").strip()
                    if idx >= 2:
                        rs2 = session.canvas.recognition_states.get(ordered_wids[idx - 2])
                        pp_tok = (getattr(rs2, "text", None) or "").strip()
                self.word_predictor.confirm_and_learn(
                    strokes_raw,
                    strokes_raw,
                    raw_guess,
                    confirmed,
                    prev_token=prev_tok,
                    prev_prev_token=pp_tok,
                    run_async=True,
                )
                self.sentence_composer.invalidate_polish()
                raw_sent = self._sentence_text_locked()
                self._composed_sentence_cache = self.sentence_composer.compose_stage1(raw_sent, input_mode=self.recognition_mode)
                self.message = f"Confirmed '{confirmed}' and scheduled learning."
                return {"ok": True, "sentence": self._composed_sentence_cache}
            elif action == 'accept_word_suggestion':
                word = str(payload.get('text') or payload.get('word') or '').strip()
                if not word:
                    raise ValueError('Suggestion word is required.')
                # Text-only append (never synthesizes fake ink strokes on canvas).
                self._accepted_suggestion_tokens.append(word)
                self.sentence_composer.invalidate_polish()
                raw_sent = self._sentence_text_locked()
                self._composed_sentence_cache = self.sentence_composer.compose_stage1(raw_sent, input_mode=self.recognition_mode)
                self.message = f"Appended '{word}' to sentence."
                return {"ok": True, "tokens": list(self._accepted_suggestion_tokens), "sentence": self._composed_sentence_cache}
            elif action == 'undo_word_suggestion':
                popped = self._accepted_suggestion_tokens.pop() if self._accepted_suggestion_tokens else None
                self.sentence_composer.invalidate_polish()
                raw_sent = self._sentence_text_locked()
                self._composed_sentence_cache = self.sentence_composer.compose_stage1(raw_sent, input_mode=self.recognition_mode)
                return {"ok": True, "undone": popped, "tokens": list(self._accepted_suggestion_tokens), "sentence": self._composed_sentence_cache}
            elif action == 'polish_sentence':
                raw_sent = str(payload.get('text') or self._sentence_text_locked()).strip()
                def _on_polished(res):
                    with self.lock:
                        self._composed_sentence_cache = {k: v for k, v in res.items() if k != "cancelled"}
                gen = self.sentence_composer.schedule_polish(raw_sent, input_mode=self.recognition_mode, on_done=_on_polished)
                return {"ok": True, "scheduled": True, "generation": gen}
            elif action == 'replace_canvas_clean_script':
                if self.free_session is not None:
                    raise ValueError('Exit practice before applying clean script.')
                canvas = session.canvas
                if canvas.word_buffer.state.value == 'OPEN' or canvas.active:
                    canvas.end()
                    canvas.complete_word()
                chosen_text = str(payload.get('text') or '').strip()
                if not chosen_text:
                    chosen_text = str(
                        self._composed_sentence_cache.get('professional')
                        or self._composed_sentence_cache.get('clean_grammar')
                        or self._composed_sentence_cache.get('raw')
                        or self._sentence_text_locked()
                    ).strip()
                # Non-destructive switch to FONT view; map words onto recognition_states via edit_word_text
                # so Undo restores exact prior states and raw_points remain completely untouched.
                words = [w for w in chosen_text.split() if w]
                ordered_wids = sorted(canvas.word_geometries.keys(), key=lambda w: canvas.word_geometries[w].bbox[0]) if canvas.word_geometries else []
                if ordered_wids and words:
                    if len(words) == len(ordered_wids):
                        for wid, w_txt in zip(ordered_wids, words):
                            canvas.edit_word_text(wid, w_txt)
                    elif len(ordered_wids) == 1:
                        canvas.edit_word_text(ordered_wids[0], chosen_text)
                    else:
                        for i, wid in enumerate(ordered_wids):
                            w_txt = words[i] if i < len(words) else ""
                            if w_txt:
                                canvas.edit_word_text(wid, w_txt)
                self._previous_view_mode_before_clean = canvas.view_mode.value if hasattr(canvas.view_mode, 'value') else str(canvas.view_mode)
                canvas.set_view_mode('FONT')
                canvas.invalidate()
                self.message = f"Clean script ready: {chosen_text}"
                return {"ok": True, "view_mode": "FONT", "text": chosen_text, "reversible": True}
            elif action == 'view_mode':
                if self.free_session is not None:
                    raise ValueError('Exit practice before changing view mode.')
                session.canvas.set_view_mode(payload.get('mode'))
            elif action == 'edit_word_text':
                if self.free_session is not None:
                    raise ValueError('Exit practice before editing word text.')
                wid = int(payload['word_id'])
                confirmed = str(payload.get('text', '')).strip()
                session.canvas.edit_word_text(wid, confirmed)
                learn_prov = self.local_recognizer if hasattr(self.local_recognizer, 'confirm_and_learn') else self.provider
                if confirmed and learn_prov is not None and hasattr(learn_prov, 'confirm_and_learn'):
                    word_marks = [m for m in session.canvas.strokes if m.word_id == wid]
                    geom = session.canvas.word_geometries.get(wid)
                    if word_marks:
                        learn_prov.confirm_and_learn(confirmed, geom, word_marks)
                    self.message = f"Confirmed '{confirmed}' and learned handwriting pattern."
            elif action == 'insert_suggested_word':
                if self.free_session is not None:
                    raise ValueError('Exit practice before inserting a suggested word.')
                suggested = str(payload.get('text', '')).strip()
                if not suggested:
                    raise ValueError('Suggested word text is required.')
                wid = session.canvas.append_suggested_word(suggested)
                if wid is not None:
                    learn_prov = self.local_recognizer if hasattr(self.local_recognizer, 'store') else self.provider
                    store = getattr(learn_prov, 'store', None)
                    if store is not None:
                        store.word_freq[suggested] = int(store.word_freq.get(suggested, 0)) + 1
                        store.save()
                    self.message = f"Inserted '{suggested}' onto the sentence line."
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
                self.camera_lifecycle.update_last_working(
                    CachedCameraTarget(
                        index=dev.index,
                        backend=str(getattr(self.config, "camera_backend", "CAP_MSMF") or "CAP_MSMF"),
                        device_id=dev.device_id,
                        instance_key=dev.instance_key,
                        name=dev.name,
                        is_virtual=bool(dev.is_virtual),
                        selected_by_user=True,
                    )
                )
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
                err, skipped_enum = self._resolve_for_capture_start_locked()
                if err is not None:
                    self._interrupt_practice("camera_error")
                    self.enabled = self.camera_ready = self.space_held = False
                    session.pause()
                    self.camera_lifecycle.mark_error(err)
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    raise ValueError(f"{err['code']}: {err.get('detail') or err['hint']}")
                if self.active_capture is not None or self._open_holder is not None:
                    self._release_capture_locked()
                self.epoch += 1
                self._clear_live_buffers_locked()
                self.enabled, self.error, self.tracker_error = True, None, None
                self.space_held = False
                self._toggle_space_held = False
                self.calibrating = False
                self._start_mode = "start"
                self._camera_start_clock = self.clock()
                self._camera_fallback_tried = False
                self.camera_lifecycle.begin_start(enumeration_skipped=skipped_enum)
                collect_resting = (self.collect is not None and self.collect.state().get("phase") == RecorderPhase.REST.value)
                practice_paused = (self.free_session is not None and not (self.practice and self.practice.recording))
                if not collect_resting and not practice_paused:
                    session.resume()
                self.message = "Starting camera. Release the trigger before writing."
                self._kick_capture_locked()
                self.inference_wake.set()
            elif action == "camera_start":
                err, skipped_enum = self._resolve_for_capture_start_locked()
                if err is not None:
                    self._interrupt_practice("camera_error")
                    self.enabled = self.camera_ready = self.space_held = False
                    session.pause()
                    self.camera_lifecycle.mark_error(err)
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    raise ValueError(f"{err['code']}: {err.get('detail') or err['hint']}")
                if self.active_capture is not None or self._open_holder is not None:
                    self._release_capture_locked()
                self.epoch += 1
                self._clear_live_buffers_locked()
                self.enabled, self.error, self.tracker_error = True, None, None
                self.space_held = False
                self._toggle_space_held = False
                self.calibrating = False
                self._start_mode = "camera_start"
                self._camera_start_clock = self.clock()
                self._camera_fallback_tried = False
                self.camera_lifecycle.begin_start(enumeration_skipped=skipped_enum)
                session.pause()
                self.message = "Starting camera..."
                self._kick_capture_locked()
                self.inference_wake.set()
            elif action in ("stop", "camera_stop"):
                self._interrupt_practice("camera_stopped")
                self.epoch += 1
                self.enabled, self.camera_ready, self.space_held = False, False, False
                self._toggle_space_held = False
                self._camera_start_clock = None
                self._camera_fallback_tried = False
                self.fps = 0.0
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
                if c.trigger_mode == "toggle_space":
                    prev_eff = self._toggle_space_held
                    if payload["held"]:
                        self._toggle_space_held = not self._toggle_space_held
                        self.space_held = self._toggle_space_held
                    eff_space = self._toggle_space_held
                else:
                    prev_eff = self.space_held
                    self.space_held = payload["held"]
                    eff_space = self.space_held
                if not eff_space:
                    if session.pen.state == State.WRITING:
                        session.apply(session.pen.update(True, False))
                        self._interrupt_practice("pen_up")
                    elif session.pen.state != State.PAUSED:
                        session.pen.previous_trigger = False
                        session.pen.require_fresh_trigger = False
                elif not prev_eff and c.trigger_mode in ("space", "toggle_space") and session.pen.state == State.HOVER:
                    # An explicit unheld->held space press is a fresh trigger even if resume
                    # happened without an intervening frame while space_held was False.
                    session.pen.previous_trigger = False
                    session.pen.require_fresh_trigger = False
            elif action == "pause":
                if self.calibrating:
                    if self.calibration.state in (CalState.RUNNING, CalState.STARTING_CAMERA, CalState.WAITING_FIRST_FRAME):
                        self.calibration.pause()
                        self.wizard = self.calibration.wizard
                    self.space_held = False
                    self._toggle_space_held = False
                    session.pause()
                    self.message = "Calibration paused. Camera preview stays live — click Resume Calibration."
                else:
                    self._interrupt_practice("paused")
                    self.space_held = False
                    self._toggle_space_held = False
                    session.pause()
                    self.message = "Paused. Resume, release the trigger, then apply it again."
            elif action == "resume":
                if self.calibrating and self.calibration.state == CalState.PAUSED:
                    cam = self._ensure_camera_running_locked(mode="calibration")
                    if cam["error"] is not None:
                        err = cam["error"]
                        self.calibration.fail(err["code"], err.get("detail"))
                        self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                        session.pause()
                        self.error = f"[{err['code']}] {err['hint']}"
                        self.message = self.error
                        raise ValueError(f"{err['code']}: {err.get('detail') or err['hint']}")
                    if cam["reused"]:
                        self.calibration.resume()
                        self.wizard = self.calibration.wizard
                        self.message = self.wizard.message
                    else:
                        self.calibration.begin_camera_reconnect()
                        self.wizard = self.calibration.wizard
                        self.message = "Reconnecting camera to resume calibration..."
                else:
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
                    self._infer_gen += 1
                    self.last_frame = None
                    now_r = self.clock()
                    with self.raw_lock:
                        if self.raw_timestamp is not None and (now_r - self.raw_timestamp) * 1000 > self.config.stale_ms:
                            self.raw_frame = self.raw_timestamp = None
                    self.capture_wake.set()
                    self.inference_wake.set()
            elif action in ("settings", "studio_settings"):
                snap = self._apply_customization_locked(payload)
                if self.calibrating:
                    self.calibration.config = c
                t_status, t_reason = self._tracking_capability_status_locked()
                if t_reason:
                    self.message = t_reason
                else:
                    self.message = "Settings updated. Release the trigger before writing."
                return {"ok": True, "status": t_status, "reason": t_reason, "studio": snap}
            elif action in ("cap_pick_color", "cap_calibrate"):
                preset_id = payload.get("preset_id")
                has_click = ("norm_x" in payload and "norm_y" in payload and payload["norm_x"] is not None and payload["norm_y"] is not None)
                cust_updates: dict = {}
                if preset_id:
                    pid = str(preset_id).strip().lower()
                    pick = preset_cap_target(pid)
                    self.cap_color_target = pick
                    cust_updates["cap_color_preset"] = pid
                    self.message = f"Cap preset selected ({pick['label']} {pick['hex_preview']})."
                elif has_click:
                    frame = self.raw_frame
                    if frame is None:
                        raise ValueError("CAP_PICK_FAILED: Start the camera to click-calibrate a cap color.")
                    nx = float(payload["norm_x"])
                    ny = float(payload["norm_y"])
                    pick = calibrate_cap_color_patch(frame, (nx, ny), patch_half=7)
                    if pick.get("status") != "ok":
                        raise ValueError(f"CAP_PICK_FAILED: {pick.get('reason', 'Unable to calibrate cap color.')}")
                    self.cap_color_target = pick
                    cust_updates["cap_color_preset"] = None
                    self.message = f"Cap color calibrated from preview ({pick['hex_preview']})."
                else:
                    det = self.tracker.last_detection
                    frame = self.raw_frame
                    if det is None or frame is None:
                        raise ValueError("CAP_PICK_FAILED: Live camera frame and visible hand are required to pick cap color.")
                    tip_idx = c.fingers.get(c.pen_finger, c.index_tip)
                    tip_xy = (float(det.landmarks[tip_idx, 0]), float(det.landmarks[tip_idx, 1]))
                    palm = float(np.linalg.norm(det.landmarks[c.middle_mcp, :2] - det.landmarks[c.wrist, :2]))
                    pick = calibrate_cap_color_patch(frame, tip_xy, palm_scale=palm)
                    if pick.get("status") != "ok":
                        raise ValueError(f"CAP_PICK_FAILED: {pick.get('reason', 'Unable to calibrate cap color.')}")
                    self.cap_color_target = pick
                    cust_updates["cap_color_preset"] = None
                    self.message = f"Cap color calibrated ({pick['hex_preview']})."
                enable_cap = bool(payload.get("enable", True))
                cust_updates["cap_mode"] = enable_cap
                if "tracking_mode" in payload:
                    cust_updates["tracking_mode"] = payload["tracking_mode"]
                elif enable_cap:
                    cust_updates["tracking_mode"] = "COLOR_CAP_FINGER"
                if "cap_assist_strategy" in payload:
                    cust_updates["cap_assist_strategy"] = payload["cap_assist_strategy"]
                snap = self._apply_customization_locked(cust_updates)
                t_status, t_reason = self._tracking_capability_status_locked()
                if t_reason:
                    self.message = t_reason
                return {
                    "ok": True,
                    "status": t_status,
                    "reason": t_reason,
                    "preview_hex": pick.get("hex_preview"),
                    "profile": pick,
                    "cap_color_target": self.cap_color_target,
                    "studio": snap,
                }
            elif action == "detect_pointing_finger":
                res = infer_pointing_finger(self.tracker.last_detection)
                if res.get("status") != "ok" or not res.get("finger"):
                    raise ValueError(f"FINGER_DETECT_FAILED: {res.get('reason', 'Extend one fingertip clearly in view.')}")
                self._apply_customization_locked({"pen_finger": res["finger"], "track_selected_finger": True})
                self.message = f"Detected pointing finger: {res['finger']}."
            elif action in ("apply_calibration", "save_calibration"):
                return self._apply_calibration_locked()
            elif action == "reset_calibration_defaults":
                defaults = Config()
                self.config = replace(
                    self.config,
                    reach_box=defaults.reach_box,
                    reach_quad=None,
                    min_cutoff=defaults.min_cutoff,
                    beta=defaults.beta,
                    d_cutoff=defaults.d_cutoff,
                    baseline_palm_scale=0.0,
                )
                self.session.config = self.config
                self.session.canvas.config = self.config
                self.session.filter.config = self.config
                self.session.filter.reset()
                if self.profile_settings is not None:
                    self.profile_settings = replace(
                        self.profile_settings,
                        reach_box=defaults.reach_box,
                        reach_quad=None,
                        min_cutoff=defaults.min_cutoff,
                        beta=defaults.beta,
                        d_cutoff=defaults.d_cutoff,
                        palm_scale=0.0,
                        short_calibration=None,
                        full_calibration=None,
                        updated_at=self.wall_clock(),
                    )
                    if self.profile and self.profile.get("folder"):
                        try:
                            storage = ProfileStorage(Path(self.profile["folder"]) / PROFILE_FILENAME)
                            storage.save(self.profile_settings)
                        except OSError:
                            pass
                self.message = "Calibration reset to safe defaults. Collected dataset samples were kept."
                return {"ok": True, "board_unlocked": True, "calibration_data": self.calibration_data()}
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
                self._toggle_space_held = False
                self.epoch += 1
                self._release_capture_locked()
                err = self.calibration.error or error_payload(expired)
                self.error = f"[{err['code']}] {err['hint']}"
                self.message = self.error
            return expired
        return None

    def calibration_state(self) -> dict:
        with self.lock:
            expired = self._tick_calibration_watchdogs_locked()
            snap = self.calibration.snapshot(
                self.gate_info,
                tip_xy=self.tip_xy,
                tracker_error=self.tracker_error,
                finger_overlay=self.last_finger_overlay,
            )
        if expired is not None:
            self.camera_lifecycle.wait_pending_releases(timeout_s=min(0.25, self.config.capture_join_seconds))
        return snap

    def calibration_data(self) -> dict:
        """Fast, non-blocking read-only summary of profile, calibration, and cached dataset stats."""
        with self.lock:
            c = self.config
            ps = self.profile_settings
            prof = self.profile
            wid = self._writer_id_locked()
            record, sessions = (
                self._cached_writer_consent_and_sessions_locked(wid)
                if wid is not None
                else (None, [])
            )
            total_samples = sum(int(s.get("num_samples", 0)) for s in sessions)
            flagged_samples = sum(int(s.get("flagged_samples", s.get("num_flagged", 0)) or 0) for s in sessions)
            valid_samples = max(0, total_samples - flagged_samples)

            short_cal = getattr(ps, "short_calibration", None) if ps is not None else None
            full_cal = getattr(ps, "full_calibration", None) if ps is not None else None
            has_saved_cal = bool(short_cal or full_cal)
            ns = getattr(ps, "noise_summary", None) if ps is not None else None
            rms_jitter = None
            if isinstance(short_cal, dict) and short_cal.get("rms_jitter") is not None:
                rms_jitter = float(short_cal["rms_jitter"])
            elif ns is not None and getattr(ns, "stationary_rms_px", 0.0):
                rms_jitter = float(ns.stationary_rms_px)
            last_saved_at = None
            if isinstance(full_cal, dict) and full_cal.get("saved_at"):
                last_saved_at = full_cal.get("saved_at")
            elif isinstance(short_cal, dict) and short_cal.get("saved_at"):
                last_saved_at = short_cal.get("saved_at")
            elif ps is not None and getattr(ps, "updated_at", 0.0):
                last_saved_at = float(ps.updated_at)

            prof_folder = Path(prof["folder"]) if (prof and prof.get("folder")) else None
            prof_file_path = str(prof_folder / PROFILE_FILENAME) if prof_folder else None
            finger_name = str(getattr(c, "pen_finger", "index"))
            finger_idx = c.fingers.get(finger_name, c.index_tip)
            cam_fp = getattr(ps, "camera_fingerprint", None) if ps is not None else None
            if not isinstance(cam_fp, dict):
                cam_fp = {"camera_id": c.camera, "width": c.camera_width, "height": c.camera_height, "fps": c.reference_fps}

            profile_info = {
                "id": prof.get("id") if prof else None,
                "name": prof.get("name") if prof else "Guest",
                "hand_preference": str(c.preferred_handedness or getattr(ps, "handedness", "Right") or "Right"),
                "selected_fingertip": f"{finger_name.title()} ({finger_idx})",
                "mirror_state": bool(c.mirror),
                "file_path": prof_file_path,
            }
            cal_info = {
                "status": "SAVED" if has_saved_cal else "DEFAULT",
                "reach_box": [round(float(x), 4) for x in c.reach_box],
                "rms_jitter": round(rms_jitter, 4) if rms_jitter is not None else None,
                "min_cutoff": round(float(c.min_cutoff), 4),
                "beta": round(float(c.beta), 4),
                "d_cutoff": round(float(c.d_cutoff), 4),
                "palm_scale": round(float(getattr(c, "baseline_palm_scale", 0.0) or getattr(ps, "palm_scale", 0.0) or 0.0), 4),
                "camera_fingerprint": cam_fp,
                "using_defaults": not has_saved_cal,
                "last_saved_at": last_saved_at,
            }
            dataset_summary = {
                "writer_id": wid,
                "consent_accepted": bool(record is not None and record.is_active()),
                "session_count": len(sessions),
                "total_samples": total_samples,
                "valid_samples": valid_samples,
                "flagged_samples": flagged_samples,
                "data_root": str(self.dataset_storage.root),
            }
            raw_json = {
                "profile": profile_info,
                "calibration": cal_info,
                "dataset_summary": dataset_summary,
                "smoothness_preset": getattr(c, "smoothness_preset", "smooth"),
                "tracking_mode": normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND")),
                "tracking_anchor": normalize_tracking_anchor(getattr(c, "tracking_anchor", "stabilized_tip")),
                "board_unlocked": True,
                "calibration_required": False,
            }
            return {
                "ok": True,
                "profile": profile_info,
                "calibration": cal_info,
                "dataset_summary": dataset_summary,
                "raw_profile_json": raw_json,
            }

    def database_overview(self) -> dict:
        """On-demand read-only database overview (never called from /api/state)."""
        cal_data = self.calibration_data()
        root = Path(self.dataset_storage.root)
        prof = cal_data["profile"]
        cal = cal_data["calibration"]
        wid_active = cal_data["dataset_summary"]["writer_id"]

        # Pre-seed canonical coverage buckets so UI tiles always render cleanly even when empty.
        lower_chars = {chr(c): 0 for c in range(ord("a"), ord("z") + 1)}
        upper_chars = {chr(c): 0 for c in range(ord("A"), ord("Z") + 1)}
        digit_chars = {chr(c): 0 for c in range(ord("0"), ord("9") + 1)}
        symbol_list = [".", ",", "!", "?", "-", "'", ":", ";", "(", ")", "/", "+", "=", "@"]
        symbol_chars = {s: 0 for s in symbol_list}
        other_targets: dict[str, int] = {}

        try:
            sess_rows = self.dataset_storage.list_sessions(writer_id=wid_active) if wid_active else self.dataset_storage.list_sessions()
        except Exception:
            sess_rows = []

        disk_bytes = 0
        if root.is_dir():
            for fp in root.rglob("*"):
                if fp.is_file():
                    try:
                        disk_bytes += int(fp.stat().st_size)
                    except OSError:
                        pass

        sessions_out: list[dict] = []
        total_samples = 0
        valid_samples = 0
        flagged_samples = 0
        discarded_samples = 0

        for row in sess_rows:
            man_rel = row.get("manifest_relpath")
            man_path = (root / man_rel) if man_rel else None
            man_data: dict = {}
            if man_path is not None and man_path.is_file():
                try:
                    man_data = json.loads(man_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    man_data = {}
            raw_samples = man_data.get("samples") if isinstance(man_data.get("samples"), list) else []
            s_out: list[dict] = []
            s_valid = 0
            s_flagged = 0
            for smp in raw_samples:
                if not isinstance(smp, dict):
                    continue
                target = str(smp.get("target_text") or smp.get("label") or "").strip()
                discarded = bool(smp.get("discarded", False))
                fps_flag = bool(smp.get("fps_flag", False))
                vis_flag = bool(smp.get("visibility_flag", False))
                flags = []
                if fps_flag:
                    flags.append("LOW_FPS")
                if vis_flag:
                    flags.append("LOW_VIS")
                if discarded:
                    flags.append("DISCARDED")
                status = "DISCARDED" if discarded else ("FLAGGED" if (fps_flag or vis_flag) else "VALID")

                total_samples += 1
                if discarded:
                    discarded_samples += 1
                elif flags:
                    flagged_samples += 1
                    s_flagged += 1
                else:
                    valid_samples += 1
                    s_valid += 1

                if not discarded and target:
                    if len(target) == 1 and target in lower_chars:
                        lower_chars[target] += 1
                    elif len(target) == 1 and target in upper_chars:
                        upper_chars[target] += 1
                    elif len(target) == 1 and target in digit_chars:
                        digit_chars[target] += 1
                    elif len(target) == 1 and target in symbol_chars:
                        symbol_chars[target] += 1
                    else:
                        other_targets[target] = other_targets.get(target, 0) + 1

                s_out.append({
                    "sample_id": str(smp.get("sample_id") or ""),
                    "target_text": target,
                    "label_type": str(smp.get("prompt_type") or smp.get("label_type") or ("char" if len(target) == 1 else "word")),
                    "status": status,
                    "flags": flags,
                    "tracking_valid_pct": round(float(smp.get("visible_hand_pct", 0.0) or 0.0), 1),
                    "effective_fps": round(float(smp.get("measured_fps", 0.0) or 0.0), 1),
                })

            sessions_out.append({
                "session_id": str(row.get("session_id") or ""),
                "writer_id": str(row.get("writer_id") or ""),
                "protocol_id": str(row.get("protocol_id") or ""),
                "created_at": float(row.get("created_at") or 0.0),
                "sample_count": len(s_out),
                "valid_count": s_valid,
                "flagged_count": s_flagged,
                "trigger_type": str(row.get("trigger_type") or ""),
                "samples": s_out,
            })

        sessions_out.sort(key=lambda x: -x["created_at"])
        unique_targets = (
            sum(1 for v in lower_chars.values() if v > 0)
            + sum(1 for v in upper_chars.values() if v > 0)
            + sum(1 for v in digit_chars.values() if v > 0)
            + sum(1 for v in symbol_chars.values() if v > 0)
            + len(other_targets)
        )
        return {
            "ok": True,
            "data_root": str(root),
            "active_profile": {
                "id": prof["id"],
                "name": prof["name"],
                "hand_preference": prof["hand_preference"],
                "selected_fingertip": prof["selected_fingertip"],
                "reach_box": cal["reach_box"],
                "rms_jitter": cal["rms_jitter"],
                "min_cutoff": cal["min_cutoff"],
                "beta": cal["beta"],
                "using_defaults": cal["using_defaults"],
            },
            "consent_accepted": bool(cal_data["dataset_summary"]["consent_accepted"]),
            "summary": {
                "session_count": len(sessions_out),
                "total_samples": total_samples,
                "valid_samples": valid_samples,
                "flagged_samples": flagged_samples,
                "discarded_samples": discarded_samples,
                "disk_bytes": disk_bytes,
                "unique_targets": unique_targets,
            },
            "coverage": {
                "lowercase_az": lower_chars,
                "uppercase_az": upper_chars,
                "digits_09": digit_chars,
                "symbols": symbol_chars,
                "other": other_targets,
            },
            "sessions": sessions_out,
        }

    def _resolve_for_capture_start_locked(self) -> tuple[dict | None, bool]:
        if (self.camera_lifecycle.has_cached_target()
                or (self.selected_camera is not None and not self.selected_camera.get("missing"))):
            return None, True
        if not self._can_enumerate_cameras():
            return None, False
        res = self._refresh_and_resolve_camera_locked(force=True)
        if res is not None and (res.error_code or res.index is None):
            return (self.camera_error or error_payload("CAMERA_NOT_FOUND", res.error_detail)), False
        return None, False

    def _kick_capture_locked(self, backend_override: str | None = None):
        if self.capture_worker.is_alive():
            self._open_epoch = self.epoch
            self._open_holder = self._open_capture_nonblocking(self.config.camera, self.epoch, backend_override=backend_override)
            self.capture_wake.set()
            return self._open_holder
        return None

    def _fail_capture_locked(self, err: dict, detail: str | None = None) -> None:
        """Stop capture cleanly and surface an explicit error payload to UI and lifecycle."""
        self._release_capture_locked()
        self._interrupt_practice("camera_error")
        self.enabled = self.camera_ready = self.space_held = False
        self._toggle_space_held = False
        self._camera_start_clock = None
        self.session.pause()
        self.error = f"[{err['code']}] {err['hint']}"
        self.message = self.error
        self.camera_lifecycle.mark_error(err)
        if self.calibrating:
            self.calibration.fail(err["code"], detail or err.get("detail"))
            self.calibrating = False

    def _try_dshow_fallback_locked(self, reason: str):
        """Attempt one automatic fallback from CAP_MSMF to CAP_DSHOW under runtime lock."""
        if (self.capture_factory is not LatestFrameCapture
                or sys.platform != "win32"
                or self._camera_fallback_tried):
            return None
        self._camera_fallback_tried = True
        logger.warning("Falling back from CAP_MSMF to CAP_DSHOW (%s)", reason)
        self._release_capture_locked()
        self.epoch += 1
        self.error = None
        self._camera_start_clock = self.clock()
        self.message = "Retrying camera with DirectShow (CAP_DSHOW)..."
        self.camera_lifecycle.begin_start(enumeration_skipped=True)
        return self._kick_capture_locked(backend_override="CAP_DSHOW")

    def _apply_calibration_locked(self) -> dict:
        fp = self.current_fingerprint()
        short_cal = self.calibration.build_short_calibration_record(fp, self.wall_clock())
        params = short_cal["applied_parameters"]
        raw_quad = params.get("reach_quad")
        reach_quad_tup = tuple((float(p[0]), float(p[1])) for p in raw_quad) if raw_quad is not None else None
        base_palm = float(params.get("baseline_palm_scale", short_cal.get("palm_scale", 0.0)) or 0.0)
        candidate = replace(
            self.config,
            reach_box=tuple(params["reach_box"]),
            reach_quad=reach_quad_tup,
            baseline_palm_scale=base_palm,
            min_cutoff=float(params["min_cutoff"]),
            beta=float(params["beta"]),
            d_cutoff=float(params["d_cutoff"]),
        ).validate()
        updated_fp = dict(fp, selected_by_user=bool((self.selected_camera or {}).get("selected_by_user")))
        saved_to_profile = False
        if self.profile and self.profile_settings is not None:
            self._save_settings(
                candidate,
                short_calibration=short_cal,
                camera_fingerprint=updated_fp,
                palm_scale=base_palm,
            )
            saved_to_profile = True
        self.config.reach_box = candidate.reach_box
        self.config.reach_quad = candidate.reach_quad
        self.config.baseline_palm_scale = candidate.baseline_palm_scale
        self.config.min_cutoff = candidate.min_cutoff
        self.config.beta = candidate.beta
        self.config.d_cutoff = candidate.d_cutoff
        self.session.config.reach_box = candidate.reach_box
        self.session.config.reach_quad = candidate.reach_quad
        self.session.config.baseline_palm_scale = candidate.baseline_palm_scale
        self.session.config.min_cutoff = candidate.min_cutoff
        self.session.config.beta = candidate.beta
        self.session.config.d_cutoff = candidate.d_cutoff
        self.calibration.config = candidate
        self.tuning_report = {}
        self.session.filter.reset()
        self.calibrating = False
        self.calibration.mark_applied(short_cal)
        self.last_capture_fingerprint = updated_fp
        self.error = None
        self.message = (
            "Optional calibration applied and saved to profile."
            if saved_to_profile
            else "Optional calibration applied for this session (create a profile anytime to save)."
        )
        if self.enabled:
            self.session.resume()
        return {
            "ok": True,
            "saved_to_profile": saved_to_profile,
            "gate": self.gate_info,
            "calibration": self.calibration.snapshot(
                self.gate_info,
                tip_xy=self.tip_xy,
                tracker_error=self.tracker_error,
                finger_overlay=self.last_finger_overlay,
            ),
            "profile": self.profile,
        }

    def calibration_command(self, payload: dict) -> dict:
        action = payload.get("action")
        client = payload.get("client")
        holder_to_wait = None
        wait_releases = False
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
            if action == "pause":
                res = self.calibration.pause()
                self.calibrating = True
                self.space_held = False
                self._toggle_space_held = False
                self.session.pause()
                self.wizard = self.calibration.wizard
                self.message = self.wizard.message
                return {**res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy, tracker_error=self.tracker_error, finger_overlay=self.last_finger_overlay)}
            if action == "resume" or (action == "begin" and self.calibration.state == CalState.PAUSED):
                cam = self._ensure_camera_running_locked(mode="calibration")
                if cam["error"] is not None:
                    err = cam["error"]
                    self.calibration.fail(err["code"], err.get("detail"))
                    self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                    self.session.pause()
                    self.error = f"[{err['code']}] {err['hint']}"
                    self.message = self.error
                    result = {"ok": True, "state": CalState.FAILED.value}
                elif cam["reused"]:
                    res = self.calibration.resume()
                    self.calibrating = True
                    self.session.pause()
                    self.wizard = self.calibration.wizard
                    self.message = self.wizard.message
                    return {**res, "reused_camera": True, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy, tracker_error=self.tracker_error, finger_overlay=self.last_finger_overlay)}
                else:
                    res = self.calibration.begin_camera_reconnect()
                    self.session.pause()
                    self.wizard = self.calibration.wizard
                    self.message = "Reconnecting camera to resume calibration..."
                    holder_to_wait = cam["holder"]
                    result = {**res, "reconnected_camera": True}
            elif action == "begin":
                res = self.calibration.begin()
                if not res.get("idempotent"):
                    cam = self._ensure_camera_running_locked(mode="calibration")
                    if cam["error"] is not None:
                        err = cam["error"]
                        self.calibration.fail(err["code"], err.get("detail"))
                        self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                        self.session.pause()
                        self.error = f"[{err['code']}] {err['hint']}"
                        self.message = self.error
                        res = {"ok": True, "idempotent": False, "state": CalState.FAILED.value}
                    elif cam["reused"]:
                        self.calibration.on_first_frame(brightness=self._last_brightness)
                        self.session.pause()
                        self.wizard = self.calibration.wizard
                        self.message = self.wizard.message
                        res = {"ok": True, "idempotent": False, "state": self.calibration.state.value, "reused_camera": True}
                    else:
                        self.session.pause()
                        self.wizard = self.calibration.wizard
                        self.message = "Starting camera for calibration..."
                        holder_to_wait = cam["holder"]
                result = {**res}
            elif action == "cancel":
                res = self.calibration.cancel()
                self.epoch += 1
                self.enabled = False
                self.calibrating = False
                self.space_held = False
                self._toggle_space_held = False
                self._release_capture_locked()
                self._clear_live_buffers_locked()
                self.owner = None
                self.session.pause()
                self.error = None
                self.message = "Calibration cancelled."
                wait_releases = True
                result = {**res}
            elif action == "retry":
                res = self.calibration.retry()
                already_live = bool(
                    self.enabled
                    and self.camera_ready
                    and self.active_capture is not None
                    and not getattr(self.active_capture, "released", False)
                    and not getattr(self.active_capture, "error", None)
                )
                if already_live:
                    self.calibrating = True
                    self._start_mode = "calibration"
                    self.calibration.on_first_frame(brightness=self._last_brightness)
                    self.session.pause()
                    self.wizard = self.calibration.wizard
                    self.message = self.wizard.message
                    result = {**res, "reused_camera": True}
                else:
                    self._release_capture_locked()
                    self._clear_live_buffers_locked()
                    cam = self._ensure_camera_running_locked(mode="calibration")
                    if cam["error"] is not None:
                        err = cam["error"]
                        self.calibration.fail(err["code"], err.get("detail"))
                        self.enabled = self.camera_ready = self.calibrating = self.space_held = False
                        self.session.pause()
                        self.error = f"[{err['code']}] {err['hint']}"
                        self.message = self.error
                        res = {"ok": True, "state": CalState.FAILED.value}
                    else:
                        self.session.pause()
                        self.wizard = self.calibration.wizard
                        self.message = "Retrying camera for calibration..."
                        holder_to_wait = cam["holder"]
                    result = {**res}
            elif action == "next":
                res = self.calibration.next()
                return {"ok": True, "result": res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy, tracker_error=self.tracker_error, finger_overlay=self.last_finger_overlay)}
            elif action == "back":
                res = self.calibration.back()
                return {**res, "calibration": self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy, tracker_error=self.tracker_error, finger_overlay=self.last_finger_overlay)}
            elif action in ("apply", "apply_calibration", "save_calibration"):
                return self._apply_calibration_locked()
            else:
                raise ValueError(f"UNKNOWN_COMMAND: Unknown calibration action '{action}'")
        if holder_to_wait is not None:
            holder_to_wait["done"].wait(timeout=0.02)
            self.capture_wake.set()
        if wait_releases:
            self.camera_lifecycle.wait_pending_releases(timeout_s=min(0.25, self.config.capture_join_seconds))
        with self.lock:
            result["calibration"] = self.calibration.snapshot(self.gate_info, tip_xy=self.tip_xy, tracker_error=self.tracker_error, finger_overlay=self.last_finger_overlay)
            return result

    def _encode_raw_preview(self, frame, config, epoch, seq, allow_fallback=False):
        t0 = self.clock()
        h, w = frame.shape[:2]
        max_w = min(int(getattr(config, "preview_max_width", 320)), int(getattr(config, "preview_width", 320)))
        w2 = min(w, max_w)
        h2 = max(1, round(h * w2 / w))
        image = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA) if (w2 != w or h2 != h) else frame
        quality = int(getattr(config, "preview_jpeg_quality", 60))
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
                    if self.raw_seq == 0 or self.raw_seq == self.preview_revision or self.clock() - self.preview_time < (1.0 / max(1.0, float(getattr(self.config, "preview_max_hz", 15.0)))):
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
        last_encode_t = float("-inf")
        while not self.stop_event.is_set():
            self.preview_event.wait(timeout=0.05)
            self.preview_event.clear()
            if self.stop_event.is_set():
                break
            with self.lock:
                enabled = self.enabled
                epoch = self.epoch
                c = self.config
                want_preview = self.preview_requested
                has_cache = self.preview_cache is not None and self.preview_epoch == epoch
                with self.raw_lock:
                    seq = self.raw_seq
                    raw = self.raw_frame
            if not enabled or raw is None or (not want_preview and has_cache):
                continue
            min_interval = 1.0 / max(1.0, float(getattr(c, "preview_max_hz", 15.0)))
            now = self.clock()
            if seq == last_seq and epoch == last_epoch:
                continue
            if has_cache and (now - last_encode_t) < min_interval:
                continue
            with self.preview_lock:
                self._encode_raw_preview(raw, c, epoch, seq)
                last_seq = seq
                last_epoch = epoch
                last_encode_t = now

    def _sentence_text_locked(self) -> str:
        canvas = self.session.canvas
        geoms = canvas.word_geometries
        recs = canvas.recognition_states
        toks: list[str] = []
        if geoms:
            for wid in sorted(geoms.keys(), key=lambda w: geoms[w].bbox[0]):
                rs = recs.get(wid)
                txt = (getattr(rs, "text", None) or "").strip() if rs is not None else ""
                if txt:
                    toks.append(txt)
        toks.extend(self._accepted_suggestion_tokens)
        return " ".join(toks)

    def _c5_snapshot_locked(self) -> dict:
        raw_sent = self._sentence_text_locked()
        tokens = [t for t in raw_sent.split() if t]
        sugs = self.word_predictor.predict_next_words(tokens, limit=3)
        if raw_sent != self._composed_sentence_cache.get("raw", ""):
            self._composed_sentence_cache = self.sentence_composer.compose_stage1(raw_sent, input_mode=self.recognition_mode)
        return {
            "recognition_mode": self.recognition_mode,
            "backend_status": self.hybrid_recognizer.backend_status(),
            "next_words": sugs,
            "accepted_tokens": list(self._accepted_suggestion_tokens),
            "can_undo_suggestion": bool(self._accepted_suggestion_tokens),
            "twin_chips": {str(k): list(v) for k, v in self._last_twin_chips.items() if v},
            "sentence": dict(self._composed_sentence_cache),
        }

    def snapshot(self, known=None, since_seq=None):
        with self.lock:
            self._tick_calibration_watchdogs_locked()
            c = self.config
            canvas = self.session.canvas
            if not self.space_held:
                canvas.tick()
            elif canvas.scheduler is not None:
                canvas.scheduler.tick()
            vectors = canvas.payload(known, since_seq=since_seq)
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
            cal_state = self.calibration.snapshot(
                gate,
                tip_xy=self.tip_xy,
                tracker_error=self.tracker_error,
                finger_overlay=self.last_finger_overlay,
            )
            t_status, t_reason = self._tracking_capability_status_locked(c)
            from core.local_recognizer import suggest_next_words

            last_word_txt = None
            rec_map = self.session.canvas.recognition_states
            if rec_map:
                for wid_k in sorted(rec_map.keys(), reverse=True):
                    txt_cand = getattr(rec_map[wid_k], "text", None)
                    if txt_cand and str(txt_cand).strip():
                        last_word_txt = str(txt_cand).strip()
                        break
            hw_store = getattr(self.local_recognizer, "store", None) if self.local_recognizer is not None else getattr(self.provider, "store", None)
            next_suggestions = suggest_next_words(last_word_txt, hw_store, limit=3)
            t_mode_now = normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND"))
            cap_strat_now = normalize_cap_strategy(getattr(c, "cap_assist_strategy", "CAP_HYBRID"))
            active_f_name = c.pen_finger if getattr(c, "track_selected_finger", False) else "index"
            detected_f_label = self._finger_display_label(active_f_name, c)
            hand_det = bool(
                self.enabled
                and self.camera_ready
                and (self.tracker.last_detection is not None or self.reason == Reason.OK)
            )
            finger_det = bool(
                self.enabled
                and self.camera_ready
                and self.reason == Reason.OK
                and (self.tip_xy is not None or bool((self.last_finger_overlay or {}).get("valid")))
            )
            if t_status == "PINCH_REQUIRES_HAND_SKELETON":
                plain_reason = "PINCH_REQUIRES_HAND_SKELETON"
            elif t_mode_now == "COLOR_CAP_FINGER" and cap_strat_now == "CAP_ONLY":
                plain_reason = "CAP_ONLY_ACTIVE"
            elif not self.enabled:
                plain_reason = "CAMERA_OFF"
            else:
                plain_reason = self.reason.value
            cursor_pt = canvas.pad([self.session.cursor])[0] if self.session.cursor is not None else None
            cursor_payload = (
                {"valid": True, "x": round(float(cursor_pt[0]), 2), "y": round(float(cursor_pt[1]), 2)}
                if cursor_pt is not None
                else {"valid": False, "x": None, "y": None}
            )
            fo_payload = self.last_finger_overlay
            if self.enabled and fo_payload is None:
                fo_payload = build_finger_overlay(
                    None,
                    valid=False,
                    pen_state="TRACKING_LOST",
                    active_finger=active_f_name,
                    style=self._style_from_config_locked(),
                    tracking_anchor=normalize_tracking_anchor(getattr(c, "tracking_anchor", "stabilized_tip")),
                    handedness=None,
                )
            if not self.enabled:
                health_status = "Off"
            elif not self.camera_ready:
                health_status = "Starting"
            elif not finger_det and self.reason in (Reason.NO_HAND, Reason.STALE, Reason.HIJACK_OVERLAP):
                health_status = "Hand Lost"
            elif self.fps > 0 and self.fps < float(self.dataset_config.min_fps_gate):
                health_status = "Low FPS"
            else:
                health_status = "Ready"
            return dict(state=self.session.pen.state.value, reason=self.reason.value,
                        health_status=health_status,
                        browser_gpu_tracking=bool(getattr(c, "browser_gpu_tracking", False)),
                        gate=gate,
                        board_unlocked=True,
                        can_open_board=True,
                        camera_allowed=True,
                        practice_allowed=True,
                        calibration_required=False,
                        profiles=self.profiles, profile=self.profile,
                        practice=practice_state,
                        tuning=dict(busy=self.tuning_busy, message=self.tuning_report.get("message", ""),
                                    can_apply=bool(self.tuning_report.get("recommended")),
                                    can_restore=bool(self.profile_settings and self.profile_settings.previous_settings)),
                        practice_count=self.practice.saved_count if self.practice else 0,
                        enabled=self.enabled, camera_ready=self.camera_ready, error=self.error,
                        tracker_error=self.tracker_error,
                        message=self.message, frame_count=self.frame_count, fps=round(self.fps, 1), capture_fps=round(self.capture_fps, 1), tracking_fps=round(self.tracking_fps, 1), dropped_frames=int(self.dropped_frames), inference_ms=round(self.detect_ms,1), lock_wait_ms=round(self.wait_ms,1),
                        latency_ms=frame_age_ms if frame_age_ms is not None else (round((self.clock() - self.last_frame) * 1000) if self.last_frame is not None else None),
                        finger_warning=self.last_finger_warning,
                        homography_active=getattr(c, "reach_quad", None) is not None,
                        trigger=c.trigger_mode, finger=c.pen_finger, mirror=c.mirror, beta=c.beta,
                        width=c.canvas_width, height=c.canvas_height, strokes=len(self.session.canvas.strokes),
                        can_undo=bool(self.session.canvas.strokes or self.session.canvas.active),
                        can_redo=bool(self.session.canvas.redo_strokes), calibrating=self.calibrating,
                        owner=self.owner, preview=preview_meta,
                        calibration=cal_state,
                        camera=self._camera_status_locked(),
                        cameras=list(self.available_cameras),
                        hand_detected=hand_det,
                        finger_detected=finger_det,
                        detected_finger_label=detected_f_label,
                        finger_overlay=fo_payload,
                        pinch_ratio=round(self.last_pinch_ratio, 4) if self.last_pinch_ratio is not None else None,
                        cap_color_target=self.cap_color_target,
                        tracking_mode=t_mode_now,
                        tracking_status=t_status,
                        tracking_reason=plain_reason,
                        tracking_hint=t_reason,
                        studio=self._pipeline_snapshot_locked(),
                        dataset=self.dataset_consent_state(),
                        collect=self.collect.state() if self.collect is not None else None,
                        collect_sessions=(
                            self._cached_writer_consent_and_sessions_locked(self._writer_id_locked())[1]
                            if self.profile is not None and self._writer_id_locked() else []
                        ),
                        training_summary={
                            "last_prediction": self.last_training_prediction,
                            "unlocked": True,
                        },
                        cursor=cursor_payload,
                        ink_color='#%02x%02x%02x' % tuple(reversed(c.ink_bgr)), **vectors,
                        recognizer=dict(
                            name=self.provider.name if self.provider else "none",
                            available=self.provider_available_cached[0],
                            reason=self.provider_available_cached[1],
                        ),
                        next_word_suggestions=next_suggestions,
                        c5_cascade=self._c5_snapshot_locked(),
                        calibration_step=cal_state.get("step"),
                        poll_ms=c.browser_poll_ms, heartbeat_ms=c.browser_heartbeat_ms)

    def png(self):
        with self.lock:
            return encoded_image(self.session.canvas.render())

    def _open_capture_nonblocking(self, camera: int, epoch: int, backend_override: str | None = None):
        done_ev = threading.Event()
        holder = {"capture": None, "starting_capture": None, "error": None, "backend": None, "done": done_ev}
        gen = self.camera_lifecycle.source_generation
        prev_done = self.camera_lifecycle.claim_opener_slot(done_ev)
        def _opener():
            try:
                if prev_done is not None and prev_done is not done_ev:
                    prev_done.wait(timeout=self.config.capture_join_seconds)
                # Ensure any prior capture hardware release has finished before opening the same device,
                # completely off the HTTP thread so rapid ON -> OFF -> ON cannot collide or stall HTTP.
                self.camera_lifecycle.wait_pending_releases(timeout_s=self.config.capture_join_seconds)
                with self.lock:
                    if self.stop_event.is_set() or not self.enabled or self.epoch != epoch:
                        return
                    lc_snap = self.camera_lifecycle.snapshot()
                    lw_backend = (lc_snap.get("last_working") or {}).get("backend")
                    backend_pref = str(
                        backend_override
                        or lw_backend
                        or getattr(self.config, "camera_backend", "CAP_MSMF")
                        or "CAP_MSMF"
                    )
                    holder["backend"] = backend_pref
                    cam_w = int(getattr(self.config, "camera_width", 640))
                    cam_h = int(getattr(self.config, "camera_height", 480))
                    fps_pref = float(getattr(self.config, "reference_fps", 30.0))
                if self.capture_factory is LatestFrameCapture:
                    cap_obj = LatestFrameCapture(
                        camera,
                        fps=fps_pref,
                        backend=backend_pref,
                        frame_event=self.capture_wake,
                        width=cam_w,
                        height=cam_h,
                    )
                else:
                    cap_obj = self.capture_factory(camera)
                with self.lock:
                    if self.stop_event.is_set() or not self.enabled or self.epoch != epoch:
                        self.camera_lifecycle.enqueue_release(cap_obj, self.config.capture_join_seconds)
                        return
                    holder["starting_capture"] = cap_obj
                cap_obj.start()
                with self.lock:
                    holder["starting_capture"] = None
                    if self.stop_event.is_set() or not self.enabled or self.epoch != epoch:
                        cap_id = id(cap_obj)
                        if cap_id not in self._queued_release_caps:
                            self._queued_release_caps.add(cap_id)
                            self.camera_lifecycle.enqueue_release(cap_obj, self.config.capture_join_seconds)
                        return
                    holder["capture"] = cap_obj
                    self.active_capture = cap_obj
                    # Hardware capture initialization (especially rapid stop->start or MSMF open)
                    # can exceed browser_timeout_ms; refresh contact so _run_capture does not
                    # immediately disconnect a freshly opened camera before its first frame.
                    if self.owner is not None:
                        self.last_contact = self.clock()
            except Exception as exc:
                logger.exception("Camera opener failed for camera %s (epoch=%s, gen=%s)", camera, epoch, gen)
                holder["error"] = exc
                code = classify_camera_error(exc, getattr(exc, "code", None))
                err = error_payload(code, str(exc))
                self.camera_lifecycle.mark_error(err, generation=gen)
                with self.lock:
                    if self.enabled and self.epoch == epoch:
                        self.error = f"[{err['code']}] {err['hint']}"
                        self.message = self.error
            finally:
                self.camera_lifecycle.clear_opener_slot(done_ev)
                done_ev.set()
                self.capture_wake.set()
        threading.Thread(target=_opener, daemon=True, name="airwrite-camera-opener").start()
        return holder

    def _run_capture(self):
        capture = None
        open_holder = None
        last_epoch = -1
        last_frame_clock = self.clock()
        seen_first_frame = False
        cap_opened_at: float | None = None
        try:
            while not self.stop_event.is_set():
                self.capture_wake.wait(timeout=self.config.ui_poll_ms / 1000)
                self.capture_wake.clear()
                if self.stop_event.is_set():
                    break
                with self.lock:
                    self._tick_calibration_watchdogs_locked()
                    open_done = (self._open_holder is None or self._open_holder["done"].is_set())
                    startup_elapsed = (
                        (self.clock() - self._camera_start_clock)
                        if (self.enabled and not self.camera_ready and self._camera_start_clock is not None)
                        else 0.0
                    )
                    startup_grace = max(
                        float(self.config.camera_open_timeout_s) + float(self.config.first_frame_timeout_s),
                        float(self.config.browser_timeout_ms) / 1000.0,
                    )
                    # Never let the short 750ms browser heartbeat timeout abort an active hardware camera
                    # open before camera_open_timeout_s + first_frame_timeout_s elapse.
                    if open_done and (self.camera_ready or not self.enabled or startup_elapsed > startup_grace):
                        self.check_browser()
                    enabled = self.enabled
                    epoch = self.epoch
                    pre_holder = self._open_holder if self._open_epoch == epoch else None
                if not enabled or epoch != last_epoch:
                    if capture is not None:
                        cap_to_release = capture
                        capture = None
                        cap_id = id(cap_to_release)
                        with self.lock:
                            already_queued = cap_id in self._queued_release_caps
                            self._queued_release_caps.discard(cap_id)
                        if not already_queued:
                            self.camera_lifecycle.enqueue_release(cap_to_release, self.config.capture_join_seconds)
                    open_holder = None
                    seen_first_frame = False
                    cap_opened_at = None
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
                        fb_holder = None
                        with self.lock:
                            if self.enabled and self.epoch == epoch:
                                if open_holder.get("backend") == "CAP_MSMF":
                                    fb_holder = self._try_dshow_fallback_locked(f"opener {code}")
                                if fb_holder is None:
                                    err = error_payload(code, str(exc))
                                    self._fail_capture_locked(err, str(exc))
                        capture = None
                        cap_opened_at = None
                        seen_first_frame = False
                        open_holder = fb_holder
                        continue
                    capture = open_holder["capture"]
                    if capture is None:
                        continue
                    cap_opened_at = None
                    with self.lock:
                        self.tracker = HandTracker(self.config)
                        self.last_frame = None
                        if self.owner is not None:
                            self.last_contact = self.clock()
                err_msg = getattr(capture, "error", None)
                if err_msg:
                    code = classify_camera_error(err_msg, getattr(capture, "error_code", None))
                    logger.warning("Capture reported error on camera %s: %s (%s)", self.config.camera, err_msg, code)
                    fb_holder = None
                    with self.lock:
                        if self.enabled and self.epoch == epoch:
                            actual_be = getattr(capture, "actual_backend", None)
                            if not seen_first_frame and actual_be == "CAP_MSMF":
                                fb_holder = self._try_dshow_fallback_locked(f"capture {code}")
                            if fb_holder is None:
                                err = error_payload(code, str(err_msg))
                                self._fail_capture_locked(err, str(err_msg))
                    capture = None
                    cap_opened_at = None
                    seen_first_frame = False
                    open_holder = fb_holder
                    continue
                if not getattr(capture, "opened", True):
                    now_wait = self.clock()
                    fb_holder = None
                    timed_out = False
                    with self.lock:
                        if (not self.calibrating
                                and self.enabled
                                and self.epoch == epoch
                                and not seen_first_frame
                                and self._camera_start_clock is not None
                                and (now_wait - self._camera_start_clock) > self.config.camera_open_timeout_s):
                            timed_out = True
                            cur_be = getattr(capture, "actual_backend", None) or (open_holder or {}).get("backend")
                            if cur_be == "CAP_MSMF":
                                fb_holder = self._try_dshow_fallback_locked("camera_open_timeout")
                            if fb_holder is None:
                                logger.error("Camera %s open timed out after %.1fs", self.config.camera, now_wait - self._camera_start_clock)
                                self._fail_capture_locked(error_payload("CAMERA_OPEN_TIMEOUT"), "Camera open timeout")
                    if fb_holder is not None or timed_out:
                        capture = None
                        cap_opened_at = None
                        seen_first_frame = False
                        open_holder = fb_holder
                    continue
                now_open = self.clock()
                if cap_opened_at is None:
                    cap_opened_at = now_open
                    with self.lock:
                        if self.owner is not None:
                            self.last_contact = now_open
                with self.lock:
                    if self.enabled and self.epoch == epoch:
                        if self.calibrating:
                            self.calibration.on_camera_opened()
                        self.last_capture_fingerprint = self._capture_fingerprint_locked(capture)
                packet = capture.take()
                if packet is None:
                    now_idle = self.clock()
                    if not seen_first_frame and cap_opened_at is not None:
                        fb_holder = None
                        no_frames_failed = False
                        with self.lock:
                            if self.enabled and self.epoch == epoch:
                                actual_be = getattr(capture, "actual_backend", None)
                                fb_thresh = min(2.5, 0.5 * float(self.config.first_frame_timeout_s))
                                if actual_be == "CAP_MSMF" and (now_idle - cap_opened_at) >= fb_thresh:
                                    fb_holder = self._try_dshow_fallback_locked("no frames on CAP_MSMF")
                                if fb_holder is None and not self.calibrating and (now_idle - cap_opened_at) > float(self.config.first_frame_timeout_s):
                                    no_frames_failed = True
                                    logger.error("Camera %s delivered no initial frames within %.1fs", self.config.camera, now_idle - cap_opened_at)
                                    self._fail_capture_locked(error_payload("CAMERA_NO_FRAMES"), "No initial camera frame arrived")
                        if fb_holder is not None or no_frames_failed:
                            capture = None
                            cap_opened_at = None
                            seen_first_frame = False
                            open_holder = fb_holder
                    continue
                timestamp, frame = packet
                calibrating_now = self.calibrating
                if frame is not None and (not seen_first_frame or calibrating_now or (self.frame_count % 8) == 0):
                    try:
                        # Subsampled luminance avoids scanning 921 KB every frame.
                        brightness = float(np.mean(frame[::16, ::16, ::3]))
                    except Exception:
                        brightness = None
                else:
                    brightness = self._last_brightness
                now = self.clock()
                want_preview_wake = True
                with self.lock:
                    if not self.enabled or self.epoch != epoch:
                        continue
                    if not seen_first_frame and self.owner is not None:
                        self.last_contact = now
                    timestamp = self._monotonic_packet_ts_locked(timestamp, now)
                    with self.raw_lock:
                        if self.raw_frame is not None and self.raw_seq > self._last_raw_consumed_seq:
                            self.dropped_frames += 1
                        self.raw_seq += 1
                        self.raw_frame = frame
                        self.raw_timestamp = timestamp
                    self.frame = frame
                    self.last_frame = timestamp
                    self.camera_ready = True
                    self.frame_count += 1
                    self.last_capture_fingerprint = self._capture_fingerprint_locked(capture, frame)
                    if seen_first_frame:
                        dt_fps = max(now - last_frame_clock, 1.0 / 120.0)
                        inst_fps = 1.0 / dt_fps
                        self.fps = inst_fps if self.fps <= 0 else (0.7 * self.fps + 0.3 * inst_fps)
                        self.capture_fps = self.fps
                    seen_first_frame = True
                    last_frame_clock = now
                    self._last_brightness = brightness
                    want_preview_wake = bool(self.preview_requested or self.preview_cache is None)
                    actual_backend = getattr(capture, "actual_backend", getattr(self.config, "camera_backend", None))
                    self.camera_lifecycle.mark_live(backend=actual_backend)
                    if self.calibrating:
                        self.calibration.on_first_frame(brightness=brightness)
                        self.message = self.calibration.wizard.message
                    elif self.message in ("Starting camera...", "Starting camera for calibration."):
                        self.message = "Camera ready. Preview is active."
                self.inference_wake.set()
                if want_preview_wake:
                    self.preview_event.set()
        finally:
            if capture is not None:
                self.camera_lifecycle.close_capture_handle(capture, self.config.capture_join_seconds)

    def _run(self):
        detector = None
        last_seq = 0
        last_active_epoch = -1
        try:
            if (self.prewarm_detector
                    and self.detector_factory is MediaPipeDetector
                    and Path(self.config.model).is_file()):
                try:
                    detector = self.detector_factory(self.config)
                    self.camera_lifecycle.record_detector_ready(reused=False)
                except Exception:
                    detector = None
            while not self.stop_event.is_set():
                self.inference_wake.wait(timeout=self.config.ui_poll_ms / 1000)
                self.inference_wake.clear()
                if self.stop_event.is_set():
                    break
                with self.lock:
                    enabled = self.enabled
                    epoch = self.epoch
                    infer_gen = self._infer_gen
                    calibrating = self.calibrating
                    start_mode = getattr(self, "_start_mode", "start")
                    model_path = self.config.model
                    t_mode = normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND"))
                    cap_strategy = normalize_cap_strategy(getattr(self.config, "cap_assist_strategy", "CAP_HYBRID"))
                    is_cap_only = (t_mode == "COLOR_CAP_FINGER" and cap_strategy == "CAP_ONLY" and not calibrating)
                    cap_target_snap = self.cap_color_target
                    cap_conf_thresh = float(self.config.cap_conf_threshold)
                    stale_ms_val = float(self.config.stale_ms)
                    max_jump_val = float(self.config.max_jump)
                    ref_fps_val = float(self.config.reference_fps)
                    lock_rel_val = float(self.config.lock_release_ms)
                if not enabled:
                    continue
                if detector is None and not is_cap_only:
                    try:
                        if self.detector_factory is MediaPipeDetector and not Path(model_path).is_file():
                            raise FileNotFoundError(f"Model file not found: {model_path}")
                        detector = self.detector_factory(self.config)
                        self.camera_lifecycle.record_detector_ready(reused=False)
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
                            elif start_mode in ("start", "camera_start") and self.enabled and self.epoch == epoch:
                                self._interrupt_practice("tracker_error")
                                self.enabled = self.camera_ready = self.space_held = False
                                self._toggle_space_held = False
                                self.epoch += 1
                                self._release_capture_locked()
                                self.session.pause()
                                self.error = f"[{err['code']}] {exc}"
                                self.message = f"Camera unavailable: {exc}"
                        continue
                try:
                    if last_active_epoch != epoch:
                        if last_active_epoch != -1:
                            self.camera_lifecycle.record_detector_ready(reused=True)
                        elif is_cap_only:
                            self.camera_lifecycle.record_detector_ready(reused=False)
                        if hasattr(detector, "reset_gate"):
                            try:
                                detector.reset_gate()
                            except Exception as exc:
                                logger.warning("Detector reset_gate failed (epoch=%s): %s", epoch, exc)
                        last_active_epoch = epoch
                    with self.raw_lock:
                        seq = self.raw_seq
                        frame = self.raw_frame
                        timestamp = self.raw_timestamp
                        if seq != last_seq and frame is not None and timestamp is not None:
                            self._last_raw_consumed_seq = seq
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
                    inference_start = self.clock()
                    stale = (inference_start - timestamp) * 1000 > stale_ms_val
                    cap_track_res = None
                    cap_info_res = None
                    detections = None
                    if is_cap_only:
                        now_cap = self._infer_now(timestamp, inference_start)
                        if stale:
                            cap_track_res, cap_info_res = self.cap_tracker._invalid(
                                Reason.STALE, timestamp, now_cap, lock_rel_val, source="none"
                            )
                        else:
                            cap_track_res, cap_info_res = self.cap_tracker.update_cap_only(
                                frame,
                                timestamp,
                                now_cap,
                                cap_target_snap,
                                conf_threshold=cap_conf_thresh,
                                stale_ms=stale_ms_val,
                                max_jump=max(max_jump_val, 0.35),
                                reference_fps=ref_fps_val,
                                lock_release_ms=lock_rel_val,
                            )
                    else:
                        try:
                            detections = None if stale else detector.detect(frame, timestamp)
                        except Exception as exc:
                            logger.exception("Detector detect() raised (epoch=%s): %s", epoch, exc)
                            with self.lock:
                                self._record_transient_infer_error_locked(exc, epoch=epoch)
                            continue
                    inference_done = self.clock()
                    brightness = self._last_brightness
                    with self.lock:
                        if not self.enabled or self.epoch != epoch or self._infer_gen != infer_gen:
                            continue
                        now = self.clock()
                        # Anchor valid-detection age at inference start so slow CPU inference does not turn
                        # a fresh capture packet + valid hand detection into Reason.STALE.
                        infer_now = self._infer_now(
                            timestamp,
                            inference_start if (detections is not None or cap_track_res is not None) else now,
                        )
                        if stale:
                            self.dropped_frames += 1
                        if self._last_infer_done_t is not None and now > self._last_infer_done_t:
                            inst_tfps = 1.0 / max(now - self._last_infer_done_t, 1e-4)
                            self.tracking_fps = inst_tfps if self.tracking_fps <= 0 else (0.7 * self.tracking_fps + 0.3 * inst_tfps)
                        self._last_infer_done_t = now
                        self.detect_ms = (inference_done - inference_start) * 1000
                        self.wait_ms = (now - inference_done) * 1000
                        if is_cap_only:
                            if cap_track_res is not None:
                                track = cap_track_res
                            else:
                                track, cap_info_res = self.cap_tracker._invalid(
                                    Reason.STALE, timestamp, infer_now, lock_rel_val, source="none"
                                )
                        else:
                            track = (self.tracker.invalid(Reason.STALE, timestamp, infer_now) if detections is None
                                     else self.tracker.update(detections, timestamp, infer_now))
                        self.reason = track.reason
                        if self.calibrating:
                            self.calibration.on_track(track, brightness=brightness)
                            if self.calibration.state in (CalState.RUNNING, CalState.PAUSED, CalState.COMPLETE):
                                self.message = self.calibration.wizard.message
                        self._observe_track(
                            track,
                            frame_age_ms=max(0.0, (now - timestamp) * 1000.0),
                            raw_frame=frame,
                            precomputed_cap=cap_info_res if is_cap_only else None,
                        )
                        self._clear_transient_infer_error_locked()
                except Exception as exc:
                    logger.exception("Unhandled error in airwrite-inference loop (epoch=%s): %s", epoch, exc)
                    with self.lock:
                        self._record_transient_infer_error_locked(exc, epoch=epoch)
                    time.sleep(min(0.05, max(0.005, float(self.config.ui_poll_ms) / 1000.0)))
                    continue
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
        "/api/dataset/target_history",
        "/api/dataset/letter_status",
        "/api/dataset/trash",
        "/api/database/overview",
        "/api/fonts",
        "/favicon.ico",
        "/typography.js",
        "/airwrite/typography.js",
        "/wizard.js",
        "/airwrite/wizard.js",
        "/wizard.css",
        "/airwrite/wizard.css",
        "/studio_theme.css",
        "/airwrite/studio_theme.css",
        "/studio_ui.js",
        "/airwrite/studio_ui.js",
        "/collect_studio_ui.js",
        "/airwrite/collect_studio_ui.js",
        "/training_studio_ui.js",
        "/airwrite/training_studio_ui.js",
        "/api/training/state",
        "/api/training/targeted_status",
    },
    "B": {
        "/api/preview.jpg",
        "/api/calibration/state",
        "/api/calibration/data",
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
        "dataset_samples_bulk_discard", "training_train_targeted", "training_rollback",
        "dataset_samples_restore", "dataset_trash_session", "dataset_trash_writer",
        "dataset_restore_trash", "dataset_purge_trash",
        "swap_twin_chip", "fight_twin_start", "fight_twin_train",
        "profile_create", "profile_list", "profile_select",
        "profile_rename", "profile_delete", "profile_export", "profile_import",
        "profile_rollback", "profile_delete_samples"
    },
    "B": {
        "camera_start", "camera_stop", "stop", "pause",
        "apply_calibration", "save_calibration", "reset_calibration_defaults",
        "studio_settings", "cap_pick_color", "cap_calibrate", "detect_pointing_finger"
    },
    "C": {
        "space", "clear", "undo", "redo", "save",
        "edit_word_text", "insert_suggested_word", "confirm_word", "set_recognition_mode",
        "accept_word_suggestion", "undo_word_suggestion", "polish_sentence", "replace_canvas_clean_script",
        "align_toggle", "line_mode", "align_now",
        "commit_word", "word_complete", "view_mode", "typography_settings",
        "practice_start", "practice_save", "practice_retry", "practice_next",
        "practice_target", "practice_exit", "profile_fit", "profile_apply", "profile_restore",
        "collect_start", "collect_resume", "collect_skip_anchor", "collect_confirm", "collect_redo",
        "collect_discard", "collect_rest", "collect_rest_done", "collect_exit",
        "collect_set_target", "collect_repeat_target", "collect_next_target", "collect_studio_options",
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
                preview_vis = params.get('preview_visible', [None])[0]
                since_seq_raw = params.get('since_seq', [None])[0]
                since_seq = None
                if since_seq_raw is not None:
                    try:
                        since_seq = int(since_seq_raw)
                    except (TypeError, ValueError):
                        since_seq = None
                with runtime.lock:
                    if client and (runtime.owner == client or runtime.owner is None):
                        runtime.last_contact = runtime.clock()
                    if preview_vis is not None:
                        runtime.preview_requested = preview_vis not in ("0", "false", "no")
                return self.reply(200, runtime.snapshot(known, since_seq=since_seq))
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
            if route == "/api/database/overview":
                return self.reply(200, runtime.database_overview())
            if route == "/api/dataset/target_history":
                params = parse_qs(urlsplit(self.path).query)
                tgt = params.get("target", [""])[0]
                inc_disc = params.get("include_discarded", ["0"])[0].lower() in ("1", "true", "yes")
                try:
                    lim = int(params.get("limit", ["60"])[0])
                except (TypeError, ValueError):
                    lim = 60
                return self.reply(200, runtime.target_history(tgt, include_discarded=inc_disc, limit=lim))
            if route == "/api/dataset/letter_status":
                params = parse_qs(urlsplit(self.path).query)
                wid = params.get("writer_id", [""])[0].strip() or None
                if not wid:
                    with runtime.lock:
                        wid = runtime._writer_id_locked()
                try:
                    goal = max(1, min(100, int(params.get("target_goal", ["10"])[0])))
                except (TypeError, ValueError):
                    goal = 10
                return self.reply(
                    200,
                    compute_letter_training_status(
                        runtime.dataset_storage,
                        wid,
                        target_goal=goal,
                    ),
                )
            if route == "/api/dataset/trash":
                params = parse_qs(urlsplit(self.path).query)
                wid = params.get("writer_id", [""])[0].strip() or None
                return self.reply(200, runtime.dataset_trash_state(writer_id=wid))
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
            if route in ("/studio_ui.js", "/airwrite/studio_ui.js"):
                js_file = Path(__file__).resolve().parent / "studio_ui.js"
                return self.reply(200, js_file.read_bytes(), "application/javascript")
            if route in ("/collect_studio_ui.js", "/airwrite/collect_studio_ui.js"):
                js_file = Path(__file__).resolve().parent / "collect_studio_ui.js"
                return self.reply(200, js_file.read_bytes(), "application/javascript")
            if route in ("/training_studio_ui.js", "/airwrite/training_studio_ui.js"):
                js_file = Path(__file__).resolve().parent / "training_studio_ui.js"
                return self.reply(200, js_file.read_bytes(), "application/javascript")
            if route == "/api/training/state":
                return self.reply(200, runtime.training_state())
            if route == "/api/training/targeted_status":
                params = parse_qs(urlsplit(self.path).query)
                wid = params.get("writer_id", [""])[0].strip() or None
                if not wid:
                    with runtime.lock:
                        wid = runtime._writer_id_locked()
                return self.reply(200, runtime.training_studio.targeted_status(wid))
            if route in ("/wizard.css", "/airwrite/wizard.css"):
                css_file = Path(__file__).resolve().parent / "wizard.css"
                return self.reply(200, css_file.read_bytes(), "text/css")
            if route in ("/studio_theme.css", "/airwrite/studio_theme.css"):
                css_file = Path(__file__).resolve().parent / "studio_theme.css"
                return self.reply(200, css_file.read_bytes(), "text/css; charset=utf-8")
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
            if route == "/api/calibration/data":
                return self.reply(200, runtime.calibration_data())
                
            # Group C: Board / Ink / Writing (Unlocked by default)
            if route in ("/api/ink.png", "/api/diagram", "/api/recognize"):
                gate = runtime.gate_info
                if route == "/api/ink.png":
                    return self.reply(200, runtime.png(), "image/png")
                return self.reply(200, {"ok": True, "state": gate["state"], "board_unlocked": True})
                    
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
            
            # Group B POST route (Optional Calibration)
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

            # Group C POST routes (Unlocked by default)
            if route.startswith("/api/training/"):
                op = route.split("/api/training/", 1)[1]
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= length <= 65536:
                        raise ValueError("INVALID_STATE: Invalid request size")
                    payload = json.loads(self.rfile.read(length)) if length > 0 else {}
                    if not isinstance(payload, dict):
                        raise ValueError("INVALID_STATE: A JSON object is required")
                    return self.reply(200, runtime.training_command(op, payload))
                except KeyError as exc:
                    return self.reply(404, {"ok": False, "error": str(exc)})
                except (ValueError, TypeError, json.JSONDecodeError, OSError) as exc:
                    code, detail = extract_error_code(exc, default_code="INVALID_STATE")
                    err = error_payload(code, detail)
                    return self.reply(400, {"ok": False, **err, "error": detail or err["hint"]})

            if route == "/api/process_frame":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1500000:
                        raise ValueError("INVALID_STATE: Invalid frame payload size")
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise ValueError("INVALID_STATE: A JSON object is required")
                    return self.reply(200, runtime.process_browser_frame(payload))
                except PermissionError as exc:
                    return self.reply(409, {"ok": False, "error": str(exc)})
                except (ValueError, TypeError, KeyError, FileNotFoundError, json.JSONDecodeError, OSError) as exc:
                    code, detail = extract_error_code(exc, default_code="INVALID_STATE")
                    err = error_payload(code, detail)
                    return self.reply(400, {"ok": False, **err, "error": detail or err["hint"]})

            if route in ("/api/diagram", "/api/recognize"):
                gate = runtime.gate_info
                return self.reply(200, {"ok": True, "state": gate["state"], "board_unlocked": True})

            if route != "/api/command":
                self.drain_body()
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

                if action == "start":
                    runtime.command(payload)
                    return self.reply(200, {"ok": True})

                cmd_result = None
                if action in COMMAND_GROUPS["A"] or action in COMMAND_GROUPS["B"] or action in COMMAND_GROUPS["C"]:
                    cmd_result = runtime.command(payload)
                else:
                    logger.warning("Unknown command action=%r", action)
                    err = error_payload("UNKNOWN_COMMAND", f"Unknown command '{action}'")
                    with runtime.lock:
                        runtime.error = f"[{err['code']}] {err['hint']}"
                    return self.reply(400, {"ok": False, **err, "error": f"Unknown command: {action}"})
                    
                self.reply(200, cmd_result if isinstance(cmd_result, dict) else {"ok": True})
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
    runtime = WebRuntime(runtime_cfg, camera_enumerator=enumerate_cameras, prewarm_detector=True)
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
    print(f"Airwrite ready at {url} -- camera starts from the page. Ctrl+C stops the server.", flush=True)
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
