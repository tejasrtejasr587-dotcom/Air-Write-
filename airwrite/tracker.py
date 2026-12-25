"""Latest-frame capture, timestamp gate and camera-independent hand locking."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
import threading
import time
import sys
from dataclasses import replace
import numpy as np
from .config import Config, normalize_tracking_anchor, normalize_tracking_mode
from .pen_controller import PinchTrigger

logger = logging.getLogger("airwrite.tracker")
_HIGHRES_ANCHOR = time.monotonic() - time.perf_counter()


def highres_monotonic() -> float:
    """Sub-microsecond monotonic clock aligned to ``time.monotonic()`` epoch."""
    return _HIGHRES_ANCHOR + time.perf_counter()


_FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "little": (17, 18, 19, 20),
}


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
    tracking_anchor: str = "stabilized_tip"
    palm_anchor_xy: tuple[float, float] | None = None
    stabilized_carry: bool = False


def compute_palm_frame(landmarks: np.ndarray, config: Config) -> tuple[np.ndarray, float, bool]:
    """Return (5-point rigid palm anchor XY, raw palm scale, has_rigid_knuckles)."""
    xy = np.asarray(landmarks[:, :2], dtype=np.float64)
    p0 = xy[config.wrist]
    p9 = xy[config.middle_mcp]
    raw_scale = float(np.linalg.norm(p9 - p0))
    mcp_ok = (
        raw_scale > np.finfo(float).eps
        and not np.allclose(xy[5], 0.0)
        and not np.allclose(xy[13], 0.0)
        and not np.allclose(xy[17], 0.0)
        and float(np.linalg.norm(xy[5] - xy[17])) > 0.05 * raw_scale
    )
    if mcp_ok:
        indices = [i for i in getattr(config, "palm_anchor_indices", (0, 5, 9, 13, 17)) if 0 <= i < xy.shape[0]]
        anchor = np.mean(xy[indices], axis=0) if indices else (p0 + p9) / 2.0
        return anchor.astype(np.float64), raw_scale, True
    return ((p0 + p9) / 2.0).astype(np.float64), raw_scale, False


def _is_tip_anatomically_dislocated(lm_xy: np.ndarray, finger: str, scale: float) -> bool:
    """True only when fingertip detaches impossibly far from its MCP/PIP/DIP chain."""
    mcp, pip, dip, tip = _FINGER_CHAINS.get(finger, (5, 6, 7, 8))
    if scale <= np.finfo(float).eps:
        return True
    if float(np.linalg.norm(lm_xy[tip] - lm_xy[pip])) / scale > 2.6:
        return True
    if float(np.linalg.norm(lm_xy[tip] - lm_xy[mcp])) / scale > 3.5:
        return True
    if not np.allclose(lm_xy[dip], 0.0) and float(np.linalg.norm(lm_xy[dip] - lm_xy[pip])) <= 2.0 * scale:
        if float(np.linalg.norm(lm_xy[tip] - lm_xy[dip])) / scale > 1.8:
            return True
    return False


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
        self._tip_rel = None
        self._carry_frames = 0
        self._smoothed_palm_scale = None
        self.last_detection = None
        self._reacquire_hint = None  # (centroid, scale, lost_ts, handedness)

    def _clear_active_lock(self) -> None:
        self.centroid = None
        self.tip_offset = self.tip_timestamp = self.tip_index = None
        self._tip_rel = None
        self._carry_frames = 0
        self._smoothed_palm_scale = None
        self.last_detection = None

    def reset_lock(self) -> None:
        """Clear current hand/tip lock cleanly (used on mode/hand changes)."""
        self.invalid_since = None
        self._clear_active_lock()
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
            self._tip_rel = None
            self._carry_frames = 0
            self._smoothed_palm_scale = None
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

    @staticmethod
    def _is_index_curled(hand: Detection, config: Config, tip: np.ndarray, lm: np.ndarray) -> bool:
        palm_dir = lm[config.middle_mcp] - lm[config.wrist]
        palm_len = float(np.linalg.norm(palm_dir))
        if palm_len <= np.finfo(float).eps:
            return False
        # Active thumb-index pinch (within pinch hysteresis) flexes index toward thumb; never treat as curl.
        if config.trigger_mode == "pinch" and "index" in getattr(config, "pinch_pair", ("thumb", "index")):
            thumb_tip = lm[config.thumb_tip]
            pinch_tol = float(getattr(config, "pinch_off", 0.38)) * 1.05
            if float(np.linalg.norm(tip - thumb_tip)) <= pinch_tol * palm_len:
                return False
        # When 3D depth shows the fingertip pointing forward toward the camera, ignore 2D foreshortening.
        if hand.landmarks.shape[1] >= 3 and not np.allclose(hand.landmarks[:, 2], 0):
            z_tip = float(hand.landmarks[config.index_tip, 2])
            z_pip = float(hand.landmarks[config.index_pip, 2])
            if (z_tip - z_pip) < -0.015 * palm_len:
                return False
        if np.linalg.norm(tip - lm[config.wrist]) <= np.linalg.norm(lm[config.index_pip] - lm[config.wrist]):
            tip_dir = tip - lm[config.index_pip]
            return float(np.dot(tip_dir, palm_dir)) <= 0.0
        return False

    def _pinch_ratio(self, config: Config, lm: np.ndarray, scale: float, *, selected_idx: int | None = None, tip_override: np.ndarray | None = None) -> float:
        pair_a, pair_b = getattr(config, "pinch_pair", ("thumb", "index"))
        idx_a = config.fingers.get(pair_a, config.thumb_tip)
        idx_b = config.fingers.get(pair_b, config.index_tip)
        pt_a = tip_override if (tip_override is not None and idx_a == selected_idx) else lm[idx_a]
        pt_b = tip_override if (tip_override is not None and idx_b == selected_idx) else lm[idx_b]
        return float(np.linalg.norm(pt_a - pt_b) / scale)

    def _record_palm_state(self, palm_anchor: np.ndarray, scale: float, now: float, hand: Detection) -> None:
        self.centroid = palm_anchor.copy()
        self._smoothed_palm_scale = scale
        self.invalid_since = None
        self.last_detection = hand
        self._reacquire_hint = (self.centroid.copy(), scale, float(now), str(hand.handedness or ""))

    def update(self, detections: list[Detection], timestamp: float, now: float) -> TrackResult:
        c = self.config
        mode = normalize_tracking_mode(getattr(c, "tracking_mode", "LOCKED_HAND"))
        anchor_mode = normalize_tracking_anchor(getattr(c, "tracking_anchor", "stabilized_tip"))
        previous = self.last_timestamp
        if not math.isfinite(timestamp) or not math.isfinite(now):
            # Do not poison the last good timestamp with NaN/inf input.
            return TrackResult(False, Reason.STALE, None, 0.0, math.inf, timestamp, tracking_mode=mode, tracking_anchor=anchor_mode)
        if previous is not None and timestamp <= previous:
            return self.invalid(Reason.STALE, timestamp, now)
        self.last_timestamp = timestamp
        if now < timestamp or (now - timestamp) * 1000 > c.stale_ms:
            return self.invalid(Reason.STALE, timestamp, now)
        if previous is not None and (timestamp - previous) * 1000 > c.stale_ms:
            # Even a fresh new frame cannot bridge a processing/capture outage.
            return self.invalid(Reason.STALE, timestamp, now)
        # If no callbacks occurred during a long invalid period, expire before selection (preserving reacquire hint).
        if self.invalid_since is not None and (now - self.invalid_since) * 1000 >= c.lock_release_ms:
            self._clear_active_lock()
        if not detections:
            return self.invalid(Reason.NO_HAND, timestamp, now)
        usable = [d for d in detections if d.landmarks.ndim == 2 and
                  d.landmarks.shape[0] == c.landmark_count and d.landmarks.shape[1] >= 2 and
                  np.isfinite(d.landmarks).all()]
        if not usable:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)

        def center(d):
            return compute_palm_frame(d.landmarks, c)[0]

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
                    c_xy, c_scale, _ = compute_palm_frame(cand.landmarks, c)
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
            if np.linalg.norm(center(hand) - self.centroid) > c.max_jump * max(1.0, dt * c.reference_fps):
                if mode == "ANYONE_HAND":
                    # Emit one hard-break JUMP frame to terminate any active stroke cleanly (anti-bridge),
                    # then release lock so the next hand acquires immediately without a 500ms stall.
                    res = self.invalid(Reason.JUMP, timestamp, now, hard_break=True)
                    self.reset_lock()
                    return res
                return self.invalid(Reason.JUMP, timestamp, now)
        if not math.isfinite(hand.confidence) or hand.confidence < c.confidence:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)
        palm_anchor, raw_scale, has_rigid_palm = compute_palm_frame(hand.landmarks, c)
        if self.centroid is None:
            self.centroid = palm_anchor.copy()
        if any(d is not hand and bbox_iou(hand.bbox, d.bbox) > c.hijack_iou for d in usable):
            return self.invalid(Reason.HIJACK_OVERLAP, timestamp, now)
        lm = hand.landmarks[:, :2].astype(np.float64)
        if raw_scale <= np.finfo(float).eps:
            return self.invalid(Reason.LOW_CONFIDENCE, timestamp, now)
        alpha_s = float(getattr(c, "palm_scale_alpha", 0.25))
        scale = raw_scale if self._smoothed_palm_scale is None else ((1.0 - alpha_s) * self._smoothed_palm_scale + alpha_s * raw_scale)

        active_finger = c.pen_finger if getattr(c, "track_selected_finger", False) else "index"
        mcp_idx = _FINGER_CHAINS.get(active_finger, (5, 6, 7, 8))[0]

        if anchor_mode == "whole_hand":
            w_palm = float(getattr(c, "whole_hand_palm_weight", 0.35))
            point = (1.0 - w_palm) * lm[mcp_idx] + w_palm * palm_anchor
            if np.any(point < 0) or np.any(point > 1):
                return self.invalid(Reason.NO_HAND, timestamp, now)
            ratio = self._pinch_ratio(c, lm, scale)
            self._carry_frames = 0
            self._record_palm_state(palm_anchor, scale, now, hand)
            return TrackResult(
                True,
                Reason.OK,
                tuple(map(float, point)),
                scale,
                ratio,
                timestamp,
                tracking_mode=mode,
                tracking_source="mediapipe",
                finger_warning=None,
                reacquired=reacquired,
                tracking_anchor="whole_hand",
                palm_anchor_xy=tuple(map(float, palm_anchor)),
            )

        selected = c.fingers[c.pen_finger]
        tip = lm[selected]
        output_tip = tip if getattr(c, "track_selected_finger", False) else lm[c.index_tip]
        f_warn = check_index_middle_disambiguation(hand.landmarks, active_finger if getattr(c, "track_selected_finger", False) else c.pen_finger)
        tip_oob = bool(np.any(tip < -0.08) or np.any(tip > 1.08) or np.any(output_tip < -0.08) or np.any(output_tip > 1.08))
        if not tip_oob:
            tip = np.clip(tip, 0.0, 1.0)
            output_tip = np.clip(output_tip, 0.0, 1.0)
        tip_curled = (selected == c.index_tip) and (not tip_oob) and self._is_index_curled(hand, c, tip, lm)
        chain_bad = has_rigid_palm and (not tip_oob) and _is_tip_anatomically_dislocated(lm, active_finger, scale)

        # Compare fingertip displacement relative to rigid 5-point palm anchor.
        offset = (tip - palm_anchor) / scale
        vel_jump = False
        if self.tip_offset is not None and self.tip_index == selected:
            dt = timestamp - previous if previous is not None else 1 / c.reference_fps
            allowed = c.max_tip_jump_palm * max(1.0, dt * c.reference_fps)
            vel_jump = float(np.linalg.norm(offset - self.tip_offset)) > allowed

        if tip_oob or tip_curled or chain_bad or vel_jump:
            fail_reason = Reason.NO_HAND if tip_oob else (Reason.ANATOMY if (tip_curled or chain_bad) else Reason.TIP_JUMP)
            carry_limit = int(getattr(c, "whole_hand_carry_frames", 2))
            if has_rigid_palm and self._tip_rel is not None and self.tip_index == selected and self._carry_frames < carry_limit:
                carried = palm_anchor + self._tip_rel
                if not (np.any(carried < 0) or np.any(carried > 1)):
                    self._carry_frames += 1
                    ratio = self._pinch_ratio(c, lm, scale, selected_idx=selected, tip_override=carried)
                    self._record_palm_state(palm_anchor, scale, now, hand)
                    return TrackResult(
                        True,
                        Reason.OK,
                        tuple(map(float, carried)),
                        scale,
                        ratio,
                        timestamp,
                        tracking_mode=mode,
                        tracking_source="mediapipe",
                        finger_warning=f_warn,
                        reacquired=reacquired,
                        tracking_anchor="stabilized_tip",
                        palm_anchor_xy=tuple(map(float, palm_anchor)),
                        stabilized_carry=True,
                    )
            exceeded = self._carry_frames > 0
            self._carry_frames = 0
            return self.invalid(fail_reason, timestamp, now, hard_break=exceeded, finger_warning=f_warn)

        ratio = self._pinch_ratio(c, lm, scale)
        self._carry_frames = 0
        self.tip_offset = offset.copy()
        self._tip_rel = (output_tip - palm_anchor).copy()
        self.tip_timestamp = timestamp
        self.tip_index = selected
        self._record_palm_state(palm_anchor, scale, now, hand)
        return TrackResult(
            True,
            Reason.OK,
            tuple(map(float, output_tip)),
            scale,
            ratio,
            timestamp,
            tracking_mode=mode,
            tracking_source="mediapipe",
            finger_warning=f_warn,
            reacquired=reacquired,
            tracking_anchor="stabilized_tip",
            palm_anchor_xy=tuple(map(float, palm_anchor)),
        )


class LatestFrameCapture:
    """The worker owns VideoCapture; the one-slot mailbox drops older frames."""
    def __init__(self, camera: int, clock=highres_monotonic, capture_factory=None, fps=30.0,
                 backend: str | None = None, frame_event: threading.Event | None = None,
                 width: int = 640, height: int = 480):
        self.preferred_backend = backend
        self.actual_backend = backend or ("CAP_DSHOW" if sys.platform == "win32" else "CAP_ANY")
        self._custom_factory = capture_factory is not None
        self._tried_backends: set[str] = set()
        self._target_fps = fps
        self._target_width = width
        self._target_height = height
        if capture_factory is None:
            import cv2
            def _apply_prop(cap_obj, prop_id, target_val, tol=1.0):
                if target_val is None:
                    return
                if hasattr(cap_obj, "get"):
                    try:
                        cur = float(cap_obj.get(prop_id))
                        if cur > 0 and abs(cur - float(target_val)) <= tol:
                            return
                    except Exception:
                        pass
                try:
                    cap_obj.set(prop_id, target_val)
                except Exception:
                    pass

            def capture_factory(index, backend_override=None):
                req_backend = backend_override if backend_override is not None else self.preferred_backend
                if sys.platform == "win32" and req_backend:
                    from core.camera_lifecycle import preferred_windows_backends
                    candidates = preferred_windows_backends(req_backend)
                elif sys.platform == "win32":
                    candidates = [("CAP_DSHOW", cv2.CAP_DSHOW)]
                else:
                    candidates = [("CAP_ANY", cv2.CAP_ANY)]

                filtered = [(bn, bf) for bn, bf in candidates if bn not in self._tried_backends]
                if not filtered:
                    filtered = candidates

                last_cap = None
                for b_name, b_flag in filtered:
                    cap = cv2.VideoCapture(index, b_flag)
                    last_cap = cap
                    self.actual_backend = b_name
                    is_open = (not hasattr(cap, "isOpened")) or cap.isOpened()
                    if not is_open:
                        logger.warning("Camera %s failed to open on backend %s", index, b_name)
                        self._tried_backends.add(b_name)
                        if b_name != filtered[-1][0]:
                            try:
                                cap.release()
                            except Exception:
                                pass
                            continue
                        return cap
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    _apply_prop(cap, cv2.CAP_PROP_FPS, fps, tol=2.0)
                    _apply_prop(cap, cv2.CAP_PROP_FRAME_WIDTH, width, tol=1.0)
                    _apply_prop(cap, cv2.CAP_PROP_FRAME_HEIGHT, height, tol=1.0)
                    return cap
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

    def _next_fallback_backend(self) -> str | None:
        if self._custom_factory or sys.platform != "win32":
            return None
        from core.camera_lifecycle import preferred_windows_backends
        for b_name, _ in preferred_windows_backends(self.preferred_backend):
            if b_name not in self._tried_backends and b_name != self.actual_backend:
                return b_name
        return None

    def _run(self):
        cap = None
        try:
            import cv2
            pending_first = None
            while not self.stop_event.is_set():
                cap = self.factory(self.camera)
                self._cap = cap
                if not cap.isOpened():
                    self._tried_backends.add(self.actual_backend)
                    fb = self._next_fallback_backend()
                    if fb is not None:
                        logger.warning("Retrying camera %s with fallback backend %s", self.camera, fb)
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                        self._cap = None
                        self.preferred_backend = fb
                        continue
                    self.error_code = getattr(cap, "error_code", None) or "CAMERA_NOT_FOUND"
                    raise RuntimeError(f"Cannot open camera {self.camera}")
                if self._custom_factory:
                    break
                # Verify an initial frame before locking backend; MSMF may open without frames.
                first_ok, first_frame = False, None
                for _ in range(2):
                    if self.stop_event.is_set():
                        break
                    first_ok, first_frame = cap.read()
                    if first_ok and first_frame is not None:
                        break
                if first_ok and first_frame is not None:
                    pending_first = (self.clock(), first_frame)
                    break
                if self.stop_event.is_set():
                    return
                self._tried_backends.add(self.actual_backend)
                fb = self._next_fallback_backend()
                if fb is not None and not self.stop_event.is_set():
                    logger.warning(
                        "Camera %s opened on %s but delivered no initial frame; falling back to %s",
                        self.camera,
                        self.actual_backend,
                        fb,
                    )
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    self._cap = None
                    self.preferred_backend = fb
                    continue
                self.error_code = "CAMERA_NO_FRAMES"
                raise RuntimeError(f"Camera {self.camera} stopped delivering frames")

            if cap is None or self.stop_event.is_set():
                return
            try:
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                f = cap.get(cv2.CAP_PROP_FPS)
                if w and w > 0: self.actual_width = int(w)
                if h and h > 0: self.actual_height = int(h)
                if f and f > 0: self.actual_fps = float(f)
            except Exception:
                pass
            if pending_first is not None:
                captured0, raw0 = pending_first
                if len(raw0.shape) >= 2:
                    self.actual_height, self.actual_width = int(raw0.shape[0]), int(raw0.shape[1])
                flipped0 = cv2.flip(raw0, 1)
                with self.lock:
                    self.latest = (captured0, flipped0)
            self.opened = True
            if pending_first is not None and self.frame_event is not None:
                self.frame_event.set()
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
            logger.exception("Capture worker failed for camera %s (%s)", self.camera, self.actual_backend)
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
    """Tasks VIDEO adapter with reusable RGB/downscale buffers & auto fast tier."""
    def __init__(self, config: Config, *, num_hands_override: int | None = None):
        import mediapipe as mp
        self.mp = mp
        self.gate = TimestampGate()
        self._inf_w = int(getattr(config, "inference_width", 320))
        self._inf_h = int(getattr(config, "inference_height", 240))
        self._fast_w = int(getattr(config, "inference_fast_width", 256))
        self._fast_h = int(getattr(config, "inference_fast_height", 192))
        self._fast_thresh_ms = float(getattr(config, "inference_fast_threshold_ms", 25.0))
        self._ema_detect_ms: float | None = None
        self._use_fast_tier = False
        self._small_bgr_buf: np.ndarray | None = None
        self._rgb_buf: np.ndarray | None = None
        n_hands = int(num_hands_override) if num_hands_override is not None else int(config.num_hands)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=config.model),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max(1, min(2, n_hands)),
            min_hand_detection_confidence=config.min_detection_confidence,
            min_hand_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _prepare_rgb(self, bgr: np.ndarray) -> np.ndarray:
        import cv2
        h, w = bgr.shape[:2]
        tw = self._fast_w if self._use_fast_tier else self._inf_w
        th = self._fast_h if self._use_fast_tier else self._inf_h
        if tw > 0 and th > 0 and (w > tw or h > th):
            if self._small_bgr_buf is None or self._small_bgr_buf.shape[:2] != (th, tw):
                self._small_bgr_buf = np.empty((th, tw, 3), dtype=np.uint8)
            cv2.resize(bgr, (tw, th), dst=self._small_bgr_buf, interpolation=cv2.INTER_AREA)
            src = self._small_bgr_buf
        else:
            src = bgr
        sh, sw = src.shape[:2]
        if self._rgb_buf is None or self._rgb_buf.shape != (sh, sw, 3):
            self._rgb_buf = np.empty((sh, sw, 3), dtype=np.uint8)
        cv2.cvtColor(src, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
        return self._rgb_buf

    def detect(self, bgr, timestamp: float) -> list[Detection] | None:
        ms = self.gate.accept(timestamp)
        if ms is None:
            return None
        t0 = time.perf_counter()
        rgb = self._prepare_rgb(bgr)
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._ema_detect_ms = dt_ms if self._ema_detect_ms is None else (0.8 * self._ema_detect_ms + 0.2 * dt_ms)
        if self._ema_detect_ms > self._fast_thresh_ms and not self._use_fast_tier:
            self._use_fast_tier = True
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
            last = highres_monotonic()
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
                start_now = highres_monotonic()
                if (start_now - timestamp) * 1000 > tracker.config.stale_ms:
                    now = start_now
                    result = tracker.invalid(Reason.STALE, timestamp, now)
                else:
                    detections = detector.detect(frame, timestamp)
                    now = highres_monotonic()
                    infer_now = start_now if detections is not None else now
                    result = (tracker.invalid(Reason.STALE, timestamp, now) if detections is None
                              else tracker.update(detections, timestamp, infer_now))
                self.publish(result, frame, 1 / max(now - last, 1e-9))
                last = now
        except Exception as exc:
            self.error = str(exc)
            self.publish(TrackResult(False, Reason.NO_HAND, None, 0, math.inf, highres_monotonic()), None, 0)
        finally:
            if capture is not None:
                capture.close(self.config.capture_join_seconds)
            if detector is not None:
                detector.close()
