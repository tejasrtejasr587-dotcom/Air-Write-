"""Latest-frame capture, timestamp gate and camera-independent hand locking."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
import time
import sys
from dataclasses import replace
import numpy as np
from .config import Config, normalize_tracking_mode
from .pen_controller import PinchTrigger


class Reason(str, Enum):
    OK = "OK"
    NO_HAND = "NO_HAND"
    STALE = "STALE"
    HIJACK_OVERLAP = "HIJACK_OVERLAP"
    JUMP = "JUMP"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    ANATOMY = "ANATOMY"
    TIP_JUMP = "TIP_JUMP"


@dataclass(frozen=True)
class TrackResult:
    valid: bool
    reason: Reason
    point_xy: tuple[float, float] | None
    palm_scale: float
    pinch_ratio: float
    timestamp: float
    tracking_mode: str = "LOCKED_HAND"
    tracking_source: str = "mediapipe"
    cap_xy: tuple[float, float] | None = None
    cap_conf: float = 0.0
    cap_bbox: tuple[float, float, float, float] | None = None
    hard_break: bool = False
    finger_warning: str | None = None
    reacquired: bool = False


def check_index_middle_disambiguation(landmarks: np.ndarray, pen_finger: str) -> str | None:
    """Check 2D image-plane extension of index (8/6) vs middle (12/10) without unreliable Z."""
    if landmarks is None or landmarks.ndim != 2 or landmarks.shape[0] < 13 or landmarks.shape[1] < 2:
        return None
    xy = np.asarray(landmarks[:, :2], dtype=np.float64)
    if not np.isfinite(xy[:13]).all():
        return None
    wrist = xy[0]
    d_idx_tip = float(np.linalg.norm(xy[8] - wrist))
    d_idx_pip = float(np.linalg.norm(xy[6] - wrist))
    d_mid_tip = float(np.linalg.norm(xy[12] - wrist))
    d_mid_pip = float(np.linalg.norm(xy[10] - wrist))
    idx_extended = d_idx_tip > d_idx_pip * 1.05
    mid_extended = d_mid_tip > d_mid_pip * 1.05
    if pen_finger == "index" and (d_idx_tip <= d_idx_pip * 1.02) and mid_extended:
        return "IndexCurledMiddleExtended"
    if pen_finger == "middle" and (d_mid_tip <= d_mid_pip * 1.02) and idx_extended:
        return "MiddleCurledIndexExtended"
    return None


@dataclass
class Detection:
    landmarks: np.ndarray
    confidence: float
    handedness: str
    world_landmarks: np.ndarray | None = None

    @property
    def bbox(self):
        xy = self.landmarks[:, :2]
        return (*xy.min(axis=0), *xy.max(axis=0))


def bbox_iou(a, b) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return float(intersection / union) if union > 0 else 0.0


class TimestampGate:
    """Drop out-of-order capture samples; round unique samples up to unique ms."""
    def __init__(self):
        self.last_capture = -math.inf
        self.last_ms = -1

    def reset_capture(self) -> None:
        """Reset capture timestamp baseline on camera restart while keeping ms strictly monotonic."""
        self.last_capture = -math.inf

    def accept(self, timestamp: float) -> int | None:
        if not math.isfinite(timestamp) or timestamp <= self.last_capture:
            return None
        self.last_capture = timestamp
        self.last_ms = max(self.last_ms + 1, int(timestamp * 1000))
        return self.last_ms


class HandTracker:
    def __init__(self, config: Config):
        self.config = config
        self.centroid = None
        self.invalid_since = None
        self.last_timestamp = None
        self.tip_offset = None
        self.tip_timestamp = None
        self.tip_index = None
        self.last_detection = None
        self._reacquire_hint = None  # (centroid, scale, lost_ts, handedness)

    def reset_lock(self) -> None:
        """Clear current hand/tip lock cleanly (used on mode/hand changes)."""
        self.centroid = None
        self.invalid_since = None
        self.tip_offset = self.tip_timestamp = self.tip_index = None
        self.last_detection = None
        self._reacquire_hint = None

    def set_tracking_mode(self, mode: str) -> str:
        norm = normalize_tracking_mode(mode)
        if normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND")) != norm:
            self.reset_lock()
        self.config.tracking_mode = norm
        return norm

    def invalid(
        self,
        reason: Reason,
        timestamp: float,
        now: float,
        *,
        hard_break: bool = False,
        finger_warning: str | None = None,
    ) -> TrackResult:
        prev_c = self.centroid
        prev_det = self.last_detection
        self.last_detection = None
        if self.invalid_since is None:
            self.invalid_since = now
        if reason in (Reason.NO_HAND, Reason.STALE, Reason.HIJACK_OVERLAP) or (now - self.invalid_since) * 1000 >= self.config.lock_release_ms:
            if prev_c is not None and prev_det is not None:
                c = self.config
                prev_scale = float(np.linalg.norm(prev_det.landmarks[c.middle_mcp, :2] - prev_det.landmarks[c.wrist, :2]))
                self._reacquire_hint = (prev_c.copy(), prev_scale, float(now), str(prev_det.handedness or ""))
            self.centroid = None
            self.tip_offset = self.tip_timestamp = self.tip_index = None
        mode = normalize_tracking_mode(getattr(self.config, "tracking_mode", "LOCKED_HAND"))
        return TrackResult(
            False,
            reason,
            None,
            0.0,
            math.inf,
            timestamp,
            tracking_mode=mode,
            hard_break=hard_break,
            finger_warning=finger_warning,
        )

    def update(self, detections: list[Detection], timestamp: float, now: float) -> TrackResult:
        c = self.config
        mode = normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND"))
        previous = self.last_timestamp
        if not math.isfinite(timestamp) or not math.isfinite(now):
            # Do not poison the last good timestamp with NaN/inf input.
            return TrackResult(False, Reason.STALE, None, 0.0, math.inf, timestamp, tracking_mode=mode)
        if previous is not None and timestamp <= previous:
            return self.invalid(Reason.STALE, timestamp, now)
        self.last_timestamp = timestamp
        if now < timestamp or (now - timestamp) * 1000 > c.stale_ms:
            return self.invalid(Reason.STALE, timestamp, now)
        if previous is not None and (timestamp - previous) * 1000 > c.stale_ms:
            # Even a fresh new frame cannot bridge a processing/capture outage.
            return self.invalid(Reason.STALE, timestamp, now)
        # If no callbacks occurred during a long invalid period, expire before selection.
        if self.invalid_since is not None and (now - self.invalid_since) * 1000 >= c.lock_release_ms:
            self.centroid = None
            self.tip_offset = self.tip_timestamp = self.tip_index = None
        if not detections:
            return self.invalid(Reason.NO_HAND, timestamp, now)
        usable = [d for d in detections if d.landmarks.ndim == 2 and
                  d.landmarks.shape[0] == c.landmark_count and d.landmarks.shape[1] >= 2 and
                  np.isfinite(d.landmarks).all()]
        if not usable:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)

        def center(d):
            return (d.landmarks[c.wrist, :2] + d.landmarks[c.middle_mcp, :2]) / 2

        reacquired = False
        if self.centroid is None:
            confident = [d for d in usable if math.isfinite(d.confidence) and d.confidence >= c.confidence]
            if not confident:
                return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)
            pref = None if c.preferred_handedness in (None, "Auto") else c.preferred_handedness
            if mode == "ANYONE_HAND":
                pool = [d for d in confident if pref is not None and d.handedness == pref] or confident
                hand = max(
                    pool,
                    key=lambda d: (
                        float(d.confidence),
                        float(np.linalg.norm(d.landmarks[c.middle_mcp, :2] - d.landmarks[c.wrist, :2])),
                    ),
                )
            else:
                # Controlled 3.0s auto-reacquisition for LOCKED_HAND when an unambiguous
                # hand returns near the previous palm region & scale without overlap.
                hint = self._reacquire_hint
                reacq_win = float(getattr(c, "auto_reacquire_seconds", 3.0) or 0.0)
                reacq_rad = float(getattr(c, "auto_reacquire_radius", 0.25) or 0.25)
                matched = None
                if hint is not None and reacq_win > 0.0 and (now - hint[2]) <= reacq_win and len(confident) == 1:
                    cand = confident[0]
                    c_xy = center(cand)
                    c_scale = float(np.linalg.norm(cand.landmarks[c.middle_mcp, :2] - cand.landmarks[c.wrist, :2]))
                    if (
                        float(np.linalg.norm(c_xy - hint[0])) <= reacq_rad
                        and hint[1] > 1e-6
                        and 0.6 <= (c_scale / hint[1]) <= 1.65
                    ):
                        matched = cand
                        reacquired = True
                        self._reacquire_hint = None
                hand = matched if matched is not None else next((d for d in confident if d.handedness == pref), confident[0])
        else:
            hand = min(usable, key=lambda d: np.linalg.norm(center(d) - self.centroid))
            # Use inter-frame dt, not time since last successful lock: invalid samples
            # must not accumulate a growing identity-switch allowance.
            dt = (timestamp - previous) if previous is not None else 1 / c.reference_fps
            if np.linalg.norm(center(hand) - self.centroid) > c.max_jump * dt * c.reference_fps:
                if mode == "ANYONE_HAND":
                    # Emit one hard-break JUMP frame to terminate any active stroke cleanly (anti-bridge),
                    # then release lock so the next hand acquires immediately without a 500ms stall.
                    res = self.invalid(Reason.JUMP, timestamp, now, hard_break=True)
                    self.reset_lock()
                    return res
                return self.invalid(Reason.JUMP, timestamp, now)
        if not math.isfinite(hand.confidence) or hand.confidence < c.confidence:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)
        if self.centroid is None:
            self.centroid = center(hand).copy()
        if any(d is not hand and bbox_iou(hand.bbox, d.bbox) > c.hijack_iou for d in usable):
            return self.invalid(Reason.HIJACK_OVERLAP, timestamp, now)
        lm = hand.landmarks[:, :2]
        scale = float(np.linalg.norm(lm[c.middle_mcp] - lm[c.wrist]))
        if scale <= np.finfo(float).eps:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)
        selected = c.fingers[c.pen_finger]
        tip = lm[selected]
        if np.any(tip < 0) or np.any(tip > 1):
            return self.invalid(Reason.NO_HAND, timestamp, now)
        f_warn = check_index_middle_disambiguation(hand.landmarks, c.pen_finger)
        if selected == c.index_tip:
            if hand.landmarks.shape[1] >= 3 and not np.allclose(hand.landmarks[:, 2], 0):
                if np.linalg.norm(hand.landmarks[selected, :3] - hand.landmarks[c.wrist, :3]) <= np.linalg.norm(hand.landmarks[c.index_pip, :3] - hand.landmarks[c.wrist, :3]):
                    return self.invalid(Reason.ANATOMY, timestamp, now, finger_warning=f_warn)
            else:
                if np.linalg.norm(tip - lm[c.wrist]) <= np.linalg.norm(lm[c.index_pip] - lm[c.wrist]):
                    tip_dir = tip - lm[c.index_pip]
                    palm_dir = lm[c.middle_mcp] - lm[c.wrist]
                    if np.dot(tip_dir, palm_dir) <= 0:
                        return self.invalid(Reason.ANATOMY, timestamp, now, finger_warning=f_warn)
        # Anatomical comparison only: translation is removed to distinguish finger
        # teleportation from whole-hand motion. The OUTPUT remains absolute image XY.
        offset = (tip - center(hand)) / scale
        if self.tip_offset is not None and self.tip_index == selected:
            dt = timestamp - previous if previous is not None else 1 / c.reference_fps
            allowed = c.max_tip_jump_palm * max(1.0, dt * c.reference_fps)
            if np.linalg.norm(offset - self.tip_offset) > allowed:
                return self.invalid(Reason.TIP_JUMP, timestamp, now)
        pair_a, pair_b = getattr(c, "pinch_pair", ("thumb", "index"))
        idx_a = c.fingers.get(pair_a, c.thumb_tip)
        idx_b = c.fingers.get(pair_b, c.index_tip)
        ratio = float(np.linalg.norm(lm[idx_a] - lm[idx_b]) / scale)
        # Keep default landmark-8 behavior unless track_selected_finger is explicitly opted in.
        point = tip if getattr(c, "track_selected_finger", False) else lm[c.index_tip]
        if np.any(point < 0) or np.any(point > 1):
            return self.invalid(Reason.NO_HAND, timestamp, now)
        self.centroid = center(hand).copy()
        self.tip_offset, self.tip_timestamp, self.tip_index = offset.copy(), timestamp, selected
        self.invalid_since = None
        self.last_detection = hand
        self._reacquire_hint = (self.centroid.copy(), scale, float(now), str(hand.handedness or ""))
        return TrackResult(
            True,
            Reason.OK,
            tuple(map(float, point)),
            scale,
            ratio,
            timestamp,
            tracking_mode=mode,
            tracking_source="mediapipe",
            finger_warning=f_warn,
            reacquired=reacquired,
        )


class LatestFrameCapture:
    """The worker owns VideoCapture; the one-slot mailbox drops older frames."""
    def __init__(self, camera: int, clock=time.monotonic, capture_factory=None, fps=30.0,
                 backend: str | None = None, frame_event: threading.Event | None = None,
                 width: int = 640, height: int = 480):
        self.preferred_backend = backend
        self.actual_backend = backend or ("CAP_DSHOW" if sys.platform == "win32" else "CAP_ANY")
        if capture_factory is None:
            import cv2
            def capture_factory(index):
                if sys.platform == "win32" and self.preferred_backend:
                    from core.camera_lifecycle import preferred_windows_backends
                    candidates = preferred_windows_backends(self.preferred_backend)
                elif sys.platform == "win32":
                    candidates = [("CAP_DSHOW", cv2.CAP_DSHOW)]
                else:
                    candidates = [("CAP_ANY", cv2.CAP_ANY)]

                last_cap = None
                for b_name, b_flag in candidates:
                    cap = cv2.VideoCapture(index, b_flag)
                    last_cap = cap
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    cap.set(cv2.CAP_PROP_FPS, fps)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    self.actual_backend = b_name
                    if not hasattr(cap, "isOpened") or cap.isOpened() or b_name == candidates[-1][0]:
                        return cap
                    try:
                        cap.release()
                    except Exception:
                        pass
                return last_cap
        self.camera, self.clock, self.factory = camera, clock, capture_factory
        self.frame_event = frame_event
        self.actual_width = width
        self.actual_height = height
        self.actual_fps = fps
        self.opened = False
        self.released = False
        self.error_code = None
        self._cap = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.latest = None
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="airwrite-capture")

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        cap = None
        try:
            cap = self.factory(self.camera)
            self._cap = cap
            if not cap.isOpened():
                self.error_code = getattr(cap, "error_code", None)
                raise RuntimeError(f"Cannot open camera {self.camera}")
            self.opened = True
            try:
                import cv2
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                f = cap.get(cv2.CAP_PROP_FPS)
                if w and w > 0: self.actual_width = int(w)
                if h and h > 0: self.actual_height = int(h)
                if f and f > 0: self.actual_fps = float(f)
            except Exception:
                pass
            import cv2
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if ok:
                    if frame is not None and len(frame.shape) >= 2:
                        self.actual_height, self.actual_width = int(frame.shape[0]), int(frame.shape[1])
                    # Single mirroring boundary: inference, preview, calibration
                    # and ink all consume this SAME bathroom-mirror coordinate space.
                    frame = cv2.flip(frame, 1)
                captured = self.clock()
                if not ok:
                    self.error_code = "CAMERA_NO_FRAMES"
                    raise RuntimeError("Camera stopped delivering frames")
                with self.lock:
                    self.latest = (captured, frame)
                if self.frame_event is not None:
                    self.frame_event.set()
        except Exception as exc:
            if not self.error_code:
                self.error_code = getattr(exc, "code", None)
            self.error = str(exc)
            if self.frame_event is not None:
                self.frame_event.set()
        finally:
            if cap is not None:
                try:
                    cap.release()
                finally:
                    self.released = True

    def take(self):
        with self.lock:
            frame, self.latest = self.latest, None
            return frame

    def release(self):
        if self._cap is not None and not self.released:
            try:
                self._cap.release()
            except Exception:
                pass
            finally:
                self.released = True

    def close(self, timeout: float):
        self.stop_event.set()
        self.thread.join(timeout=timeout)
        if self.thread.is_alive() and self._cap is not None and not self.released:
            # Avoid unsafe cross-thread release on native C++ VideoCapture, but release pure-Python fakes.
            if not type(self._cap).__module__.startswith("cv2"):
                self.release()


class MediaPipeDetector:
    """Tasks VIDEO adapter. Import lazily so tests/help never require a model."""
    def __init__(self, config: Config):
        import mediapipe as mp
        self.mp = mp
        self.gate = TimestampGate()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=config.model),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_detection_confidence,
            min_hand_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr, timestamp: float) -> list[Detection] | None:
        import cv2
        ms = self.gate.accept(timestamp)
        if ms is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        detections = []
        world_lists = getattr(result, "hand_world_landmarks", None) or []
        for idx, (landmarks, categories) in enumerate(zip(result.hand_landmarks, result.handedness)):
            category = max(categories, key=lambda item: item.score) if categories else None
            # Tasks exposes handedness scores, NOT per-hand presence/tracking scores.
            # The latter are gated internally by the configured Tasks thresholds.
            w_arr = None
            if idx < len(world_lists) and world_lists[idx]:
                w_arr = np.array([(p.x, p.y, p.z) for p in world_lists[idx]], dtype=np.float32)
            detections.append(Detection(np.array([(p.x, p.y, p.z) for p in landmarks]),
                                        category.score if category else 0.0,
                                        physical_handedness(category.category_name) if category else "",
                                        world_landmarks=w_arr))
        return detections

    def reset_gate(self) -> None:
        self.gate.reset_capture()

    def close(self):
        self.landmarker.close()


def physical_handedness(label: str) -> str:
    """Invert the model label once for the mirrored capture convention."""
    return {"Left": "Right", "Right": "Left"}.get(label, label)


class TrackingWorker:
    """Bare tracking path: no ActionBus, safety gate, gesture networks or Qt.

    A latest-result mailbox bounds latency. The invalid epoch survives replacement
    of an invalid result by a valid result before the UI can consume it.
    """
    def __init__(self, config: Config):
        self.config = replace(config)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.latest = None
        self.invalid_epoch = 0
        self.pinch_latch = PinchTrigger(self.config)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="airwrite-tracking")

    def configure(self, config):
        with self.lock:
            self.config = replace(config)

    def publish(self, track, frame, fps):
        with self.lock:
            if not track.valid:
                self.invalid_epoch += 1
            elif self.config.trigger_mode == "pinch":
                was_active = self.pinch_latch.active
                self.pinch_latch.config = self.config
                if was_active and not self.pinch_latch.update(track.pinch_ratio):
                    # Preserve release even if this result is overwritten before
                    # the GUI polls. Conservative recovery requires another OFF/ON.
                    self.invalid_epoch += 1
                elif not was_active:
                    self.pinch_latch.update(track.pinch_ratio)
            self.latest = (track, frame, fps, self.invalid_epoch)

    def take(self):
        with self.lock:
            result, self.latest = self.latest, None
            return result

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=self.config.capture_join_seconds)

    def _run(self):
        capture = detector = None
        try:
            detector = MediaPipeDetector(self.config)
            cam_index = self.config.camera
            if self.config.auto_select_camera or self.config.camera_device_id or self.config.camera_name:
                from core.camera_devices import enumerate_cameras, resolve_camera
                devices = enumerate_cameras()
                sel = None
                if self.config.camera_device_id or self.config.camera_name:
                    sel = {
                        "device_id": self.config.camera_device_id,
                        "name": self.config.camera_name,
                        "index": self.config.camera,
                    }
                res = resolve_camera(
                    devices,
                    selector=sel,
                    preferred_index=self.config.camera,
                    explicit_index=self.config.camera_explicit,
                )
                if res.error_code or res.index is None:
                    raise RuntimeError(f"{res.error_code or 'CAMERA_NOT_FOUND'}: {res.error_detail or 'Camera not found'}")
                cam_index = res.index
            frame_wake = threading.Event()
            capture = LatestFrameCapture(
                cam_index,
                fps=self.config.reference_fps,
                backend=getattr(self.config, "camera_backend", "CAP_MSMF"),
                frame_event=frame_wake,
                width=int(getattr(self.config, "camera_width", 640)),
                height=int(getattr(self.config, "camera_height", 480)),
            ).start()
            tracker = HandTracker(self.config)
            last = time.monotonic()
            while not self.stop_event.is_set():
                frame_wake.wait(timeout=0.05)
                frame_wake.clear()
                if self.stop_event.is_set():
                    break
                if capture.error:
                    raise RuntimeError(capture.error)
                packet = capture.take()
                if packet is None:
                    continue  # UI has an independent 150 ms watchdog.
                timestamp, frame = packet
                with self.lock:
                    tracker.config = replace(self.config)
                now = time.monotonic()
                if (now - timestamp) * 1000 > tracker.config.stale_ms:
                    result = tracker.invalid(Reason.STALE, timestamp, now)
                else:
                    detections = detector.detect(frame, timestamp)
                    now = time.monotonic()
                    result = (tracker.invalid(Reason.STALE, timestamp, now) if detections is None
                              else tracker.update(detections, timestamp, now))
                self.publish(result, frame, 1 / max(now - last, 1e-9))
                last = now
        except Exception as exc:
            self.error = str(exc)
            self.publish(TrackResult(False, Reason.NO_HAND, None, 0, math.inf, time.monotonic()), None, 0)
        finally:
            if capture is not None:
                capture.close(self.config.capture_join_seconds)
            if detector is not None:
                detector.close()
