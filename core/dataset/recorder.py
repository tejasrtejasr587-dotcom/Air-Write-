"""Non-blocking Collect-Data recorder writing strictly through 10A DatasetStorage."""
from __future__ import annotations

from dataclasses import asdict
from enum import Enum
import math
import queue
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np

from airwrite.config import Config, normalize_tracking_mode
from airwrite.filters import map_reach
from airwrite.pen_controller import PenController, PinchTrigger
from airwrite.tracker import Detection, Reason, TrackResult
from core.dataset.config import DatasetConfig, load_dataset_config
from core.dataset.prompts import build_character_coverage
from core.dataset.protocol import CollectionProtocolPlan, ProtocolPrompt, build_session_plan
from core.dataset.qc import FINGER_LANDMARK_MAP
from core.dataset.schema import (
    BlockMetadata,
    CalibrationAnchorSegment,
    CameraFingerprint,
    ConsentMetadata,
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    DatasetEvent,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    EventType,
    LabelType,
    MAX_VALID_FPS,
    MIN_FRAME_DT_S,
    PenStateLabel,
    PenStateQuality,
    TriggerType,
)
from core.dataset.storage import DatasetStorage
from core.dataset.stroke_cleaner import StrokeCleanerConfig, clean_strokes
from core.practice_curriculum import LETTER_EXERCISES

DEFAULT_ANCHOR_CORNERS: tuple[tuple[float, float], ...] = (
    (0.20, 0.20),
    (0.80, 0.20),
    (0.80, 0.80),
    (0.20, 0.80),
)


class PreRollRingBuffer:
    """Pre-allocated circular RAM buffer holding up to capacity idle frames cleanly."""

    def __init__(self, capacity: int = 64):
        cap = max(8, int(capacity))
        self.capacity = cap
        self._head = 0
        self._count = 0
        self.dropped_frames = 0
        self.t = np.zeros(cap, dtype=np.float64)
        self.frame_age_ms = np.zeros(cap, dtype=np.float32)
        self.measured_fps = np.zeros(cap, dtype=np.float32)
        self.seconds_since_rest = np.zeros(cap, dtype=np.float32)
        self.landmarks_raw = np.full((cap, 21, 3), np.nan, dtype=np.float32)
        self.world_landmarks = np.full((cap, 21, 3), np.nan, dtype=np.float32)
        self.has_world = np.zeros(cap, dtype=np.bool_)
        self.cap_xy = np.full((cap, 2), np.nan, dtype=np.float32)
        self.cap_conf = np.zeros(cap, dtype=np.float32)
        self.has_cap = np.zeros(cap, dtype=np.bool_)
        self.handedness: list[str] = [""] * cap
        self.confidence = np.zeros(cap, dtype=np.float32)
        self.tracking_valid = np.zeros(cap, dtype=np.bool_)
        self.invalid_reason: list[str] = [""] * cap
        self.trigger_signal = np.zeros(cap, dtype=np.float32)
        self.pen_state: list[str] = ["TRANSIT"] * cap
        self.tracking_mode: list[str] = ["LOCKED_HAND"] * cap
        self.tracking_source: list[str] = ["mediapipe"] * cap
        self.raw_2d_xy: list[tuple[float, float] | None] = [None] * cap
        self.display_2d_xy: list[tuple[float, float] | None] = [None] * cap

    @property
    def count(self) -> int:
        return self._count

    def clear(self, *, count_as_dropped: bool = False) -> None:
        if count_as_dropped:
            self.dropped_frames += self._count
        self._head = 0
        self._count = 0

    def push(
        self,
        *,
        t: float,
        frame_age_ms: float,
        measured_fps: float,
        seconds_since_rest: float,
        landmarks_raw: np.ndarray,
        world_landmarks: np.ndarray,
        has_world: bool,
        cap_xy: tuple[float, float] | None,
        cap_conf: float,
        handedness: str,
        confidence: float,
        tracking_valid: bool,
        invalid_reason: str,
        trigger_signal: float,
        pen_state: str,
        tracking_mode: str = "LOCKED_HAND",
        tracking_source: str = "mediapipe",
        raw_2d_xy: tuple[float, float] | None = None,
        display_2d_xy: tuple[float, float] | None = None,
    ) -> None:
        if self._count < self.capacity:
            idx = (self._head + self._count) % self.capacity
            self._count += 1
        else:
            idx = self._head
            self._head = (self._head + 1) % self.capacity
            self.dropped_frames += 1
        self.t[idx] = float(t)
        self.frame_age_ms[idx] = float(frame_age_ms)
        self.measured_fps[idx] = float(measured_fps)
        self.seconds_since_rest[idx] = float(seconds_since_rest)
        self.landmarks_raw[idx] = landmarks_raw
        self.world_landmarks[idx] = world_landmarks
        self.has_world[idx] = bool(has_world)
        if cap_xy is not None and math.isfinite(float(cap_xy[0])) and math.isfinite(float(cap_xy[1])):
            self.cap_xy[idx, 0] = float(cap_xy[0])
            self.cap_xy[idx, 1] = float(cap_xy[1])
            self.cap_conf[idx] = float(cap_conf) if math.isfinite(float(cap_conf)) else 0.0
            self.has_cap[idx] = True
        else:
            self.cap_xy[idx, 0] = math.nan
            self.cap_xy[idx, 1] = math.nan
            self.cap_conf[idx] = 0.0
            self.has_cap[idx] = False
        self.handedness[idx] = handedness
        self.confidence[idx] = float(confidence)
        self.tracking_valid[idx] = bool(tracking_valid)
        self.invalid_reason[idx] = invalid_reason
        self.trigger_signal[idx] = float(trigger_signal)
        self.pen_state[idx] = pen_state
        self.tracking_mode[idx] = str(tracking_mode or "LOCKED_HAND")
        self.tracking_source[idx] = str(tracking_source or "mediapipe")
        self.raw_2d_xy[idx] = raw_2d_xy
        self.display_2d_xy[idx] = display_2d_xy

    def drain_since(self, min_t: float) -> list[dict[str, Any]]:
        """Drain buffered frames with t >= min_t in chronological order and clear ring."""
        out: list[dict[str, Any]] = []
        skipped = 0
        for offset in range(self._count):
            idx = (self._head + offset) % self.capacity
            ts = float(self.t[idx])
            if ts < float(min_t):
                skipped += 1
                continue
            has_c = bool(self.has_cap[idx])
            out.append({
                "t": ts,
                "frame_age_ms": float(self.frame_age_ms[idx]),
                "measured_fps": float(self.measured_fps[idx]),
                "seconds_since_rest": float(self.seconds_since_rest[idx]),
                "landmarks_raw": self.landmarks_raw[idx].copy(),
                "world_landmarks": self.world_landmarks[idx].copy(),
                "has_world": bool(self.has_world[idx]),
                "cap_xy": (float(self.cap_xy[idx, 0]), float(self.cap_xy[idx, 1])) if has_c else None,
                "cap_conf": float(self.cap_conf[idx]) if has_c else 0.0,
                "handedness": self.handedness[idx],
                "confidence": float(self.confidence[idx]),
                "tracking_valid": bool(self.tracking_valid[idx]),
                "invalid_reason": self.invalid_reason[idx],
                "trigger_signal": float(self.trigger_signal[idx]),
                "pen_state": self.pen_state[idx],
                "tracking_mode": self.tracking_mode[idx],
                "tracking_source": self.tracking_source[idx],
                "raw_2d_xy": self.raw_2d_xy[idx],
                "display_2d_xy": self.display_2d_xy[idx],
            })
        self.dropped_frames += skipped
        self._head = 0
        self._count = 0
        return out

VARIATION_NUDGE_GRID: tuple[tuple[str, str], ...] = (
    ("normal", "normal"),
    ("fast", "normal"),
    ("slow", "normal"),
    ("normal", "small"),
    ("normal", "large"),
)


def classify_target_text(text: str) -> str:
    stripped = str(text or "").strip()
    if len(stripped) == 1:
        if stripped.isalpha():
            return LabelType.LETTER.value
        if stripped.isdigit():
            return LabelType.DIGIT.value
        return LabelType.PUNCT.value
    if any(ch.isspace() for ch in stripped):
        return LabelType.SENTENCE.value
    return LabelType.WORD.value


class RecorderPhase(str, Enum):
    ANCHOR_HOLD = "ANCHOR_HOLD"
    ANCHOR_CORNERS = "ANCHOR_CORNERS"
    PROMPT_READY = "PROMPT_READY"
    RECORDING = "RECORDING"
    REVIEW_FLAGGED = "REVIEW_FLAGGED"
    REST = "REST"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"


def _software_version_string() -> str:
    return "airwrite-step10b"


def _detrended_jitter_px(valid_xy: np.ndarray, config: Config) -> float | None:
    """Measure RMS 2nd-difference jitter in canvas pixel units on valid samples."""
    if valid_xy.shape[0] < 3:
        return None
    x0, y0, x1, y1 = config.reach_box
    sx = (config.canvas_width - 1) / max(x1 - x0, 1e-6)
    sy = (config.canvas_height - 1) / max(y1 - y0, 1e-6)
    px = np.empty_like(valid_xy, dtype=np.float64)
    px[:, 0] = valid_xy[:, 0] * sx
    px[:, 1] = valid_xy[:, 1] * sy
    # Second finite difference suppresses linear handwriting velocity while isolating jitter.
    d2 = px[2:] - 2.0 * px[1:-1] + px[:-2]
    sq_norm = np.sum(d2 * d2, axis=1) / 6.0
    return float(np.sqrt(np.mean(sq_norm)))


class DatasetRecorder:
    """Session-based air-writing dataset recorder using 10A storage & existing controllers.

    Reuses `Config`, `PenController`, `PinchTrigger`, `TrackResult`, `Detection`,
    and persists ONLY via `DatasetStorage`. Frame observation is purely in-memory
    and lock-bounded; serialization runs on a dedicated background writer thread.
    """

    def __init__(
        self,
        storage: DatasetStorage,
        *,
        writer_id: str,
        session_id: str | None = None,
        plan: CollectionProtocolPlan | None = None,
        config: DatasetConfig | None = None,
        app_config: Config | None = None,
        camera_fingerprint: CameraFingerprint | dict[str, Any] | None = None,
        hand: str = "Right",
        mirror_state: bool = True,
        distance_tag: str = "normal",
        lighting_tag: str = "normal",
        software_version: str | None = None,
        clock=time.monotonic,
        wall_clock=time.time,
        skip_anchor: bool = False,
        data_origin: str = DataOrigin.REAL.value,
        async_save: bool = True,
        corner_radius: float = 0.12,
        stay_on_target: bool | None = None,
        target_reps: int | None = None,
        guide_mode: str | None = None,
        variation_nudge: bool | None = None,
        pipeline_snapshot: dict[str, Any] | None = None,
        initial_target_counts: dict[str, int] | None = None,
        cleaner_config: StrokeCleanerConfig | None = None,
    ):
        self.storage = storage
        self.config = (config if config is not None else storage.config).validate()
        self.app_config = (app_config if app_config is not None else Config()).validate()
        self.clock = clock
        self.wall_clock = wall_clock
        self.corner_radius = float(corner_radius)
        self.async_save = bool(async_save)

        consent_rec = self.storage.require_consent(writer_id)
        self.writer_id = consent_rec.writer_id
        self.consent_meta = ConsentMetadata(
            version=consent_rec.consent_version,
            timestamp=consent_rec.timestamp,
            writer_id=self.writer_id,
        )
        self.session_id = session_id or f"s_{uuid4().hex[:12]}"
        self.plan = plan or build_session_plan(
            "PILOT",
            seed=0,
            session_index=0,
            config=self.config,
            distance_tag=distance_tag,
            lighting_tag=lighting_tag,
        )
        self._prompts: list[ProtocolPrompt] = list(self.plan.prompts)
        if camera_fingerprint is None:
            self.camera_fingerprint = CameraFingerprint(
                device_name=getattr(self.app_config, "camera_name", None) or "Unknown Camera",
                actual_width=int(self.app_config.camera_width),
                actual_height=int(self.app_config.camera_height),
                actual_fps=float(self.app_config.reference_fps),
                camera_id=int(self.app_config.camera),
                device_id=str(getattr(self.app_config, "camera_device_id", "") or ""),
                mode=str(getattr(self.app_config, "tracking_mode", "HAND")),
            )
        elif isinstance(camera_fingerprint, CameraFingerprint):
            self.camera_fingerprint = camera_fingerprint.validate()
        else:
            self.camera_fingerprint = CameraFingerprint.from_dict(camera_fingerprint)

        resolved_hand = self.config.hand or hand
        if resolved_hand not in ("Left", "Right", "Auto"):
            resolved_hand = "Right"
        self.hand = resolved_hand
        self.mirror_state = bool(mirror_state)
        self.distance_tag = str(distance_tag)
        self.lighting_tag = str(lighting_tag)
        self.software_version = software_version or _software_version_string()
        self.data_origin = data_origin
        self.created_at = float(self.wall_clock())

        self.stay_on_target = bool(self.config.stay_on_target if stay_on_target is None else stay_on_target)
        self.target_reps = int(target_reps) if (target_reps is not None and int(target_reps) >= 1) else None
        self.guide_mode = str(self.config.guide_mode if guide_mode is None else guide_mode)
        if self.guide_mode not in ("none", "baseline", "ghost"):
            self.guide_mode = "ghost"
        self.variation_nudge = bool(self.config.variation_nudge if variation_nudge is None else variation_nudge)
        self.pipeline_snapshot = dict(pipeline_snapshot) if pipeline_snapshot is not None else None
        self.cleaner_config = cleaner_config or StrokeCleanerConfig()
        self._last_sample_clean: dict[str, Any] | None = None

        self.trigger_type = self.config.trigger
        self.pen_state_quality = (
            PenStateQuality.DERIVED.value
            if self.trigger_type == TriggerType.PINCH.value
            else PenStateQuality.EXACT.value
        )
        self.app_config.trigger_mode = (
            "pinch"
            if self.trigger_type == TriggerType.PINCH.value
            else ("toggle_space" if self.trigger_type == TriggerType.TOGGLE_SPACE.value else "space")
        )
        self._pinch = PinchTrigger(self.app_config)
        self._pen = PenController(self.app_config)

        # In-memory per-frame buffers (no disk writes inside observe_frame)
        self._lock = threading.RLock()
        self._t: list[float] = []
        self._frame_age_ms: list[float] = []
        self._measured_fps: list[float] = []
        self._seconds_since_rest: list[float] = []
        self._landmarks_raw: list[np.ndarray] = []
        self._world_landmarks: list[np.ndarray] = []
        self._saw_world_landmarks = False
        self._cap_xy: list[tuple[float, float]] = []
        self._cap_conf: list[float] = []
        self._saw_cap = False
        self._handedness: list[str] = []
        self._confidence: list[float] = []
        self._tracking_valid: list[bool] = []
        self._invalid_reason: list[str] = []
        self._trigger_signal: list[float] = []
        self._pen_state: list[str] = []
        self._tracking_mode_frame: list[str] = []
        self._tracking_source: list[str] = []
        self._raw_2d_xy: list[tuple[float, float] | None] = []
        self._display_2d_xy: list[tuple[float, float] | None] = []

        self._events: list[DatasetEvent] = []
        self._samples: list[DatasetSample] = []
        self._blocks: list[BlockMetadata] = []
        self._calibration_anchor: CalibrationAnchorSegment | None = None
        self._calibration_anchor_id: str | None = None

        # State machine & Studio tracking
        self._phase = RecorderPhase.PROMPT_READY if skip_anchor else RecorderPhase.ANCHOR_HOLD
        self._prompt_index = 0
        self._sample_counter = 0
        self._current_target_count = 0
        self._target_counts: dict[str, int] = {}
        self._initial_target_counts: dict[str, int] = (
            dict(initial_target_counts)
            if initial_target_counts is not None
            else dict(self.storage.writer_target_counts(self.writer_id, exclude_session_id=self.session_id))
        )
        self._has_custom_prompts = False
        self._filmstrip_cache: dict[str, list[list[list[float]]]] = {}
        self._toggle_space_ink = False
        self._clock_offset = 0.0
        self._clock_aligned = False
        self._prev_t: float | None = None
        self._rest_anchor_t: float | None = None
        self._block_start_t: float | None = None
        self._block_start_frame = 0
        self._block_id = 0
        self._rest_started_t: float | None = None
        self._rest_due = False

        # Anchor state
        self._anchor_start_frame = 0
        self._anchor_hold_start_t: float | None = None
        self._anchor_hold_start_frame = 0
        self._anchor_hold_origin: tuple[float, float] | None = None
        self._anchor_last_valid_t: float | None = None
        self._anchor_corner_idx = 0
        self._anchor_corner_frames: list[int] = []

        # Sample recording state
        self._sample_start_frame: int | None = None
        self._sample_id: str | None = None
        self._saw_ink_in_sample = False
        self._idle_since_t: float | None = None
        self._prev_space_held = False
        self._last_sample_flagged = False
        self._last_sample_reasons: list[str] = []
        ring_cap = max(32, int(math.ceil(max(0.5, float(self.config.pre_roll_s)) * 60.0)) + 8)
        self._preroll_ring = PreRollRingBuffer(capacity=ring_cap)
        self._last_observed_t: float | None = None

        # Metrics & bounded non-blocking background persistence worker
        self.max_observe_ms = 0.0
        self.save_generation = 0
        self.writer_queue_coalesced = 0
        self._save_error: BaseException | None = None
        self._save_queue: queue.Queue[DatasetSession | None] = queue.Queue(maxsize=4)
        self._queue_lock = threading.Lock()
        self._writer_thread: threading.Thread | None = None
        self._closed = False

        if skip_anchor:
            t0 = float(self.clock())
            self._rest_anchor_t = t0
            self._block_start_t = t0
            self._events.append(DatasetEvent(t=t0, frame_idx=0, event_type=EventType.BLOCK_START.value, block_id=0))

        if self.async_save:
            self._writer_thread = threading.Thread(
                target=self._writer_loop, daemon=True, name="airwrite-dataset-writer"
            )
            self._writer_thread.start()

    @classmethod
    def resume(
        cls,
        storage: DatasetStorage,
        writer_id: str,
        session_id: str,
        *,
        app_config: Config | None = None,
        clock=time.monotonic,
        wall_clock=time.time,
        async_save: bool = True,
    ) -> "DatasetRecorder":
        """Restore a recorder session cleanly from 10A storage without losing prior samples."""
        storage.require_consent(writer_id)
        sess = storage.load_session(writer_id, session_id)
        meta = sess.metadata
        fc = dict(meta.filter_config or {})
        rstate = dict(fc.get("recorder_state") or {})
        dcfg = DatasetConfig(
            trigger=meta.trigger_type,
            hand=meta.hand,
            mirror_state=meta.mirror_state,
            block_length_s=float(rstate.get("block_length_s", storage.config.block_length_s)),
            rest_s=float(rstate.get("rest_s", storage.config.rest_s)),
            min_fps_gate=float(rstate.get("min_fps_gate", storage.config.min_fps_gate)),
            min_visible_hand_pct=float(rstate.get("min_visible_hand_pct", storage.config.min_visible_hand_pct)),
            idle_timeout_s=float(rstate.get("idle_timeout_s", storage.config.idle_timeout_s)),
            pre_roll_s=float(rstate.get("pre_roll_s", storage.config.pre_roll_s)),
            guide_mode=str(rstate.get("guide_mode", storage.config.guide_mode)),
            stay_on_target=bool(rstate.get("stay_on_target", storage.config.stay_on_target)),
            variation_nudge=bool(rstate.get("variation_nudge", storage.config.variation_nudge)),
            anchor_hold_seconds=float(rstate.get("anchor_hold_seconds", storage.config.anchor_hold_seconds)),
            consent_version=meta.consent.version,
        ).validate()
        plan = build_session_plan(
            meta.protocol_id,
            seed=int(rstate.get("seed", 0)),
            session_index=int(rstate.get("session_index", 0)),
            config=dcfg,
            distance_tag=meta.distance_tag,
            lighting_tag=meta.lighting_tag,
        )
        acfg_kwargs = {k: v for k, v in fc.items() if k in Config.__dataclass_fields__}
        for tk in ("reach_box", "ink_bgr", "background_bgr", "tuning_betas", "calibration_guide", "pinch_pair", "multi_finger_colors"):
            if tk in acfg_kwargs and isinstance(acfg_kwargs[tk], list):
                acfg_kwargs[tk] = tuple(acfg_kwargs[tk])
        resolved_acfg = app_config or Config(**acfg_kwargs).validate()

        rec = cls(
            storage,
            writer_id=meta.writer_id,
            session_id=meta.session_id,
            plan=plan,
            config=dcfg,
            app_config=resolved_acfg,
            camera_fingerprint=meta.camera_fingerprint,
            hand=meta.hand,
            mirror_state=meta.mirror_state,
            distance_tag=meta.distance_tag,
            lighting_tag=meta.lighting_tag,
            software_version=meta.software_version,
            clock=clock,
            wall_clock=wall_clock,
            skip_anchor=True,
            data_origin=meta.data_origin,
            async_save=async_save,
            stay_on_target=dcfg.stay_on_target,
            target_reps=rstate.get("target_reps"),
            guide_mode=dcfg.guide_mode,
            variation_nudge=dcfg.variation_nudge,
            pipeline_snapshot=fc.get("pipeline_snapshot"),
        )
        # Replace initialized empty buffers with persisted arrays
        n = sess.num_frames
        rec._t = [float(x) for x in sess.t]
        rec._frame_age_ms = [float(x) for x in sess.frame_age_ms]
        rec._measured_fps = [float(x) for x in sess.measured_fps]
        rec._seconds_since_rest = [float(x) for x in sess.seconds_since_rest]
        rec._landmarks_raw = [sess.landmarks_raw[i].copy() for i in range(n)]
        if sess.world_landmarks is not None:
            rec._world_landmarks = [sess.world_landmarks[i].copy() for i in range(n)]
            rec._saw_world_landmarks = True
        if sess.cap_xy is not None and sess.cap_conf is not None:
            rec._cap_xy = [(float(sess.cap_xy[i, 0]), float(sess.cap_xy[i, 1])) for i in range(n)]
            rec._cap_conf = [float(sess.cap_conf[i]) for i in range(n)]
            rec._saw_cap = bool(meta.has_cap)
        rec._handedness = [str(x) for x in sess.handedness]
        rec._confidence = [float(x) for x in sess.confidence]
        rec._tracking_valid = [bool(x) for x in sess.tracking_valid]
        rec._invalid_reason = [str(x) for x in sess.invalid_reason]
        rec._trigger_signal = [float(x) for x in sess.trigger_signal]
        rec._pen_state = [str(x) for x in sess.pen_state]
        default_mode = normalize_tracking_mode(getattr(resolved_acfg, "tracking_mode", "LOCKED_HAND"))
        rec._tracking_mode_frame = (
            [str(x) for x in sess.tracking_mode_frame]
            if sess.tracking_mode_frame is not None else [default_mode] * n
        )
        rec._tracking_source = (
            [str(x) for x in sess.tracking_source]
            if sess.tracking_source is not None else ["mediapipe"] * n
        )
        rec._raw_2d_xy = [None] * n
        rec._display_2d_xy = [None] * n
        rec._events = list(sess.events)
        rec._samples = list(sess.samples)
        for smp in rec._samples:
            if not smp.discarded:
                rec._target_counts[smp.target_text] = rec._target_counts.get(smp.target_text, 0) + 1
        rec._block_id = int(rstate.get("block_id", max(0, len(meta.blocks) - 1)))
        rec._blocks = [b for b in meta.blocks if b.block_id != rec._block_id]
        rec._calibration_anchor = sess.calibration_anchor
        rec._calibration_anchor_id = meta.calibration_anchor_id
        custom_prompts_raw = rstate.get("custom_prompts")
        if isinstance(custom_prompts_raw, list) and custom_prompts_raw:
            restored_prompts: list[ProtocolPrompt] = []
            for p_raw in custom_prompts_raw:
                if not isinstance(p_raw, dict):
                    continue
                raw_guides = p_raw.get("guide_strokes") or ()
                guides = tuple(
                    tuple((float(pt[0]), float(pt[1])) for pt in st)
                    for st in raw_guides
                )
                restored_prompts.append(ProtocolPrompt(
                    prompt_id=str(p_raw["prompt_id"]),
                    task_id=str(p_raw.get("task_id", "CUSTOM")),
                    target_text=str(p_raw["target_text"]),
                    label_type=str(p_raw["label_type"]),
                    repetition=int(p_raw.get("repetition", 1)),
                    style=str(p_raw.get("style", "custom")),
                    instruction=str(p_raw.get("instruction", "")),
                    guide_strokes=guides,
                    drill_kind=p_raw.get("drill_kind"),
                    speed_tag=str(p_raw.get("speed_tag", "normal")),
                    size_tag=str(p_raw.get("size_tag", "normal")),
                    distance_tag=str(p_raw.get("distance_tag", meta.distance_tag)),
                    lighting_tag=str(p_raw.get("lighting_tag", meta.lighting_tag)),
                ))
            if restored_prompts:
                rec._prompts = restored_prompts
                rec._has_custom_prompts = True

        rec._sample_counter = int(rstate.get("sample_counter", len(rec._samples)))
        rec._prompt_index = min(int(rstate.get("prompt_index", len(rec._samples))), len(rec._prompts))
        if rec._prompt_index < len(rec._prompts):
            cur_txt = rec._prompts[rec._prompt_index].target_text
            rec._current_target_count = rec._target_counts.get(cur_txt, 0)
        rec._block_start_frame = int(rstate.get("block_start_frame", n))
        # Preserve original block start time if resumed inside same block, else fallback
        prev_blk = next((b for b in meta.blocks if b.block_id == rec._block_id), None)
        t_fallback = float(rec.clock())
        rec._block_start_t = (
            prev_blk.start_t
            if prev_blk is not None
            else (rec._t[0] if rec._t else t_fallback)
        )
        if n > 0:
            rec._rest_anchor_t = max(0.0, rec._t[-1] - float(sess.seconds_since_rest[-1]))
        elif rec._rest_anchor_t is None:
            rec._rest_anchor_t = t_fallback
        rec._prev_t = rec._t[-1] if rec._t else None
        rec._clock_aligned = False  # Align new process clock safely on next observe_frame

        if rec._prompt_index >= len(rec._prompts):
            rec._phase = RecorderPhase.COMPLETED
        else:
            # Never trap resumed sessions back in ANCHOR_HOLD / ANCHOR_CORNERS.
            rec._phase = RecorderPhase.PROMPT_READY
        return rec

    def _aligned_t(self, raw_timestamp: float) -> float:
        t = float(raw_timestamp)
        if not self._clock_aligned:
            if self._prev_t is not None and (t + self._clock_offset) <= self._prev_t:
                self._clock_offset = (self._prev_t + 1.0 / max(1.0, self.app_config.reference_fps)) - t
            self._clock_aligned = True
        t_out = t + self._clock_offset
        if self._prev_t is not None and t_out <= self._prev_t:
            t_out = self._prev_t + 1e-6
        self._prev_t = t_out
        return t_out

    @property
    def current_prompt(self) -> ProtocolPrompt | None:
        if 0 <= self._prompt_index < len(self._prompts):
            return self._prompts[self._prompt_index]
        return None

    def _current_sample_quality_locked(self) -> dict[str, Any]:
        if self._sample_start_frame is None or len(self._t) <= self._sample_start_frame:
            if self._samples:
                last = self._samples[-1]
                return {
                    "frames": max(0, last.end_frame - last.start_frame),
                    "visible_hand_pct": last.visible_hand_pct,
                    "longest_gap_ms": 0.0,
                    "jitter_rms_px": None,
                    "measured_fps": last.measured_fps,
                    "fps_flag": last.fps_flag,
                    "visibility_flag": last.visibility_flag,
                    "flagged": bool(last.fps_flag or last.visibility_flag),
                }
            return {
                "frames": 0,
                "visible_hand_pct": None,
                "longest_gap_ms": 0.0,
                "jitter_rms_px": None,
                "measured_fps": None,
                "fps_flag": False,
                "visibility_flag": False,
                "flagged": False,
            }
        return self._compute_quality_slice_locked(self._sample_start_frame, len(self._t))

    def _active_pen_tip_index(self) -> int:
        if getattr(self.app_config, "track_selected_finger", False):
            return self.app_config.fingers.get(self.app_config.pen_finger, self.app_config.index_tip)
        return self.app_config.index_tip

    def _compute_quality_slice_locked(self, s0: int, s1: int) -> dict[str, Any]:
        n = max(0, s1 - s0)
        if n == 0:
            return {
                "frames": 0,
                "visible_hand_pct": 0.0,
                "longest_gap_ms": 0.0,
                "jitter_rms_px": None,
                "measured_fps": None,
                "fps_flag": False,
                "visibility_flag": True,
                "flagged": True,
            }
        val_slice = self._tracking_valid[s0:s1]
        t_slice = self._t[s0:s1]
        pen_slice = self._pen_state[s0:s1]
        fps_slice = [x for x in self._measured_fps[s0:s1] if math.isfinite(x) and 0.0 < x <= MAX_VALID_FPS]

        # Measure visibility and gaps over the active INK window so empty pre-roll or
        # post-release idle frames (before idle_timeout_s) do not falsely flag clean strokes.
        ink_idxs = [idx for idx, p in enumerate(pen_slice) if p == PenStateLabel.INK.value]
        if ink_idxs:
            active_val = val_slice[ink_idxs[0]:ink_idxs[-1] + 1]
            active_t = t_slice[ink_idxs[0]:ink_idxs[-1] + 1]
        else:
            active_val = val_slice
            active_t = t_slice

        n_active = len(active_val)
        n_valid = sum(1 for v in active_val if v)
        vis_pct = round(100.0 * n_valid / n_active, 2) if n_active > 0 else 0.0

        longest_gap_ms = 0.0
        gap_start_t: float | None = None
        for idx, is_val in enumerate(active_val):
            if not is_val and gap_start_t is None:
                gap_start_t = active_t[idx - 1] if idx > 0 else active_t[idx]
            elif is_val and gap_start_t is not None:
                longest_gap_ms = max(longest_gap_ms, (active_t[idx] - gap_start_t) * 1000.0)
                gap_start_t = None
        if gap_start_t is not None:
            longest_gap_ms = max(longest_gap_ms, (active_t[-1] - gap_start_t) * 1000.0)

        span = t_slice[-1] - t_slice[0] if n >= 2 else 0.0
        if n >= 2 and span >= MIN_FRAME_DT_S:
            meas_fps: float | None = round(min(MAX_VALID_FPS, (n - 1) / span), 2)
        elif fps_slice:
            meas_fps = round(min(MAX_VALID_FPS, float(np.median(fps_slice))), 2)
        else:
            meas_fps = None

        pen_idx = self._active_pen_tip_index()
        valid_xy_list = [
            self._landmarks_raw[i][pen_idx, :2]
            for i in range(s0, s1)
            if self._tracking_valid[i] and np.isfinite(self._landmarks_raw[i][pen_idx, :2]).all()
        ]
        jitter = (
            _detrended_jitter_px(np.asarray(valid_xy_list, dtype=np.float64), self.app_config)
            if len(valid_xy_list) >= 3 else None
        )
        fps_flag = bool(meas_fps is not None and meas_fps < self.config.min_fps_gate)
        vis_flag = bool(vis_pct < self.config.min_visible_hand_pct)
        return {
            "frames": n,
            "visible_hand_pct": vis_pct,
            "longest_gap_ms": round(longest_gap_ms, 2),
            "jitter_rms_px": round(jitter, 3) if jitter is not None else None,
            "measured_fps": meas_fps,
            "fps_flag": fps_flag,
            "visibility_flag": vis_flag,
            "flagged": bool(fps_flag or vis_flag),
        }

    def _active_variation_tags_locked(self, prompt: ProtocolPrompt | None) -> tuple[str, str]:
        if self.variation_nudge:
            return VARIATION_NUDGE_GRID[self._current_target_count % len(VARIATION_NUDGE_GRID)]
        if prompt is not None:
            return prompt.speed_tag, prompt.size_tag
        return "normal", "normal"

    def _filmstrip_strokes_for_sample_locked(self, smp: DatasetSample) -> list[list[list[float]]]:
        cached = self._filmstrip_cache.get(smp.sample_id)
        if cached is not None:
            return cached
        tip_idx = self._active_pen_tip_index()
        strokes: list[list[list[float]]] = []
        cur: list[list[float]] = []
        for idx in range(smp.start_frame, min(smp.end_frame, len(self._landmarks_raw))):
            valid = bool(self._tracking_valid[idx])
            is_ink = (self._pen_state[idx] == PenStateLabel.INK.value)
            if valid and is_ink:
                pt = self._landmarks_raw[idx][tip_idx, :2]
                if np.isfinite(pt).all():
                    cur.append([round(float(pt[0]), 4), round(float(pt[1]), 4)])
                elif idx < len(self._cap_xy):
                    cxy = self._cap_xy[idx]
                    if math.isfinite(cxy[0]) and math.isfinite(cxy[1]):
                        cur.append([round(float(cxy[0]), 4), round(float(cxy[1]), 4)])
                    elif cur:
                        strokes.append(self._decimate_polyline(cur, max_pts=32))
                        cur = []
                elif cur:
                    strokes.append(self._decimate_polyline(cur, max_pts=32))
                    cur = []
            elif cur:
                strokes.append(self._decimate_polyline(cur, max_pts=32))
                cur = []
        if cur:
            strokes.append(self._decimate_polyline(cur, max_pts=32))
        self._filmstrip_cache[smp.sample_id] = strokes
        return strokes

    @staticmethod
    def _decimate_polyline(pts: list[list[float]], max_pts: int = 32) -> list[list[float]]:
        if len(pts) <= max_pts:
            return pts
        step = (len(pts) - 1) / float(max_pts - 1)
        return [pts[int(round(i * step))] for i in range(max_pts)]

    def _build_filmstrip_locked(self, target_text: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        matching = [
            s for s in self._samples
            if target_text is None or s.target_text == target_text
        ]
        selected = matching[-max(1, int(limit)):]
        items: list[dict[str, Any]] = []
        for seq_idx, smp in enumerate(matching, start=1):
            if smp not in selected:
                continue
            items.append({
                "sample_id": smp.sample_id,
                "seq_num": seq_idx,
                "target_text": smp.target_text,
                "label_type": smp.label_type,
                "confirmed": smp.confirmed,
                "discarded": smp.discarded,
                "fps_flag": smp.fps_flag,
                "visibility_flag": smp.visibility_flag,
                "measured_fps": smp.measured_fps,
                "visible_hand_pct": smp.visible_hand_pct,
                "guide_mode": smp.guide_mode,
                "condition_tags": dict(smp.condition_tags),
                "strokes": self._filmstrip_strokes_for_sample_locked(smp),
                "raw_strokes": smp.raw_strokes,
                "cleaned_strokes": smp.cleaned_strokes,
                "removed_segments": smp.removed_segments,
                "attempt_index": int(getattr(smp, "attempt_index", 1)),
            })
        return items

    def set_studio_options(
        self,
        *,
        stay_on_target: bool | None = None,
        target_reps: int | None = None,
        clear_target_reps: bool = False,
        guide_mode: str | None = None,
        variation_nudge: bool | None = None,
        pipeline_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if stay_on_target is not None:
                self.stay_on_target = bool(stay_on_target)
            if clear_target_reps:
                self.target_reps = None
            elif target_reps is not None:
                reps = int(target_reps)
                if not 1 <= reps <= 100:
                    raise ValueError("target_reps must be in [1, 100]")
                self.target_reps = reps
            if guide_mode is not None:
                gm = str(guide_mode).strip().lower()
                if gm not in ("none", "baseline", "ghost"):
                    raise ValueError(f"Invalid guide_mode {guide_mode!r}")
                self.guide_mode = gm
            if variation_nudge is not None:
                self.variation_nudge = bool(variation_nudge)
            if pipeline_snapshot is not None:
                self.pipeline_snapshot = dict(pipeline_snapshot)
            self._schedule_save_locked()
        return self.state()

    def set_custom_target(
        self,
        target_text: str,
        *,
        reps: int | None = None,
        stay_on_target: bool | None = None,
        guide_mode: str | None = None,
    ) -> dict[str, Any]:
        clean = str(target_text or "").strip()
        if not clean or len(clean) > 80:
            raise ValueError("Custom target text must be 1 to 80 non-whitespace characters.")
        ltype = classify_target_text(clean)
        guides = (
            tuple(tuple(tuple(pt) for pt in ex.points) for ex in LETTER_EXERCISES.get(clean.lower(), ()))
            if len(clean) == 1 else ()
        )
        with self._lock:
            if stay_on_target is not None:
                self.stay_on_target = bool(stay_on_target)
            if reps is not None:
                r = int(reps)
                if not 1 <= r <= 100:
                    raise ValueError("reps must be in [1, 100]")
                self.target_reps = r
            if guide_mode is not None:
                gm = str(guide_mode).strip().lower()
                if gm not in ("none", "baseline", "ghost"):
                    raise ValueError(f"Invalid guide_mode {guide_mode!r}")
                self.guide_mode = gm

            custom_prompt = ProtocolPrompt(
                prompt_id=f"CUSTOM:{clean}:{len(self._samples) + 1}",
                task_id="CUSTOM",
                target_text=clean,
                label_type=ltype,
                repetition=1,
                style="custom",
                instruction=f"Write {clean!r}. Repeat freely or click Confirm / Enter when done.",
                guide_strokes=guides,
                distance_tag=self.distance_tag,
                lighting_tag=self.lighting_tag,
            )
            if self._phase == RecorderPhase.COMPLETED:
                self._prompts.append(custom_prompt)
                self._prompt_index = len(self._prompts) - 1
                self._phase = RecorderPhase.PROMPT_READY
            else:
                self._prompts.insert(self._prompt_index, custom_prompt)
                if self._phase == RecorderPhase.RECORDING:
                    self._sample_start_frame = None
                    self._sample_id = None
                    self._saw_ink_in_sample = False
                    self._idle_since_t = None
                    self._phase = RecorderPhase.PROMPT_READY
            self._has_custom_prompts = True
            self._current_target_count = sum(
                1 for s in self._samples if s.target_text == clean and not s.discarded
            )
            self._schedule_save_locked()
        return self.state()

    def set_custom_targets(
        self,
        targets: list[str] | tuple[str, ...],
        *,
        reps: int | None = None,
        stay_on_target: bool | None = None,
        guide_mode: str | None = None,
        replace_queue: bool = True,
    ) -> dict[str, Any]:
        """Queue a user-defined list of target strings as sequential prompts."""
        cleaned = [str(t or "").strip() for t in targets if str(t or "").strip()]
        if not cleaned:
            raise ValueError("Custom target list must contain at least one non-empty item.")
        with self._lock:
            if stay_on_target is not None:
                self.stay_on_target = bool(stay_on_target)
            if reps is not None:
                r = int(reps)
                if not 1 <= r <= 100:
                    raise ValueError("reps must be in [1, 100]")
                self.target_reps = r
            if guide_mode is not None:
                gm = str(guide_mode).strip().lower()
                if gm not in ("none", "baseline", "ghost"):
                    raise ValueError(f"Invalid guide_mode {guide_mode!r}")
                self.guide_mode = gm

            new_prompts: list[ProtocolPrompt] = []
            for idx, txt in enumerate(cleaned):
                if len(txt) > 80:
                    txt = txt[:80]
                ltype = classify_target_text(txt)
                guides = (
                    tuple(tuple(tuple(pt) for pt in ex.points) for ex in LETTER_EXERCISES.get(txt.lower(), ()))
                    if len(txt) == 1 else ()
                )
                new_prompts.append(ProtocolPrompt(
                    prompt_id=f"CUSTOM_LIST:{idx + 1}:{txt}",
                    task_id="CUSTOM",
                    target_text=txt,
                    label_type=ltype,
                    repetition=1,
                    style="custom",
                    instruction=f"Write {txt!r}. Repeat freely or click Confirm / Enter when done.",
                    guide_strokes=guides,
                    distance_tag=self.distance_tag,
                    lighting_tag=self.lighting_tag,
                ))
            if replace_queue:
                self._prompts = new_prompts
                self._prompt_index = 0
            else:
                self._prompts[self._prompt_index:self._prompt_index] = new_prompts
            if self._phase in (RecorderPhase.RECORDING, RecorderPhase.COMPLETED):
                self._sample_start_frame = None
                self._sample_id = None
                self._saw_ink_in_sample = False
                self._idle_since_t = None
                self._phase = RecorderPhase.PROMPT_READY
            first_txt = cleaned[0][:80]
            self._has_custom_prompts = True
            self._current_target_count = sum(
                1 for s in self._samples if s.target_text == first_txt and not s.discarded
            )
            self._schedule_save_locked()
        return self.state()

    def next_target(self) -> dict[str, Any]:
        """Advance cleanly to the next queued prompt target (skipping remaining stay-on-target reps)."""
        with self._lock:
            t = self._prev_t if self._prev_t is not None else float(self.clock())
            if self._phase == RecorderPhase.COMPLETED:
                return self.state()
            self._sample_start_frame = None
            self._sample_id = None
            self._saw_ink_in_sample = False
            self._idle_since_t = None
            self._toggle_space_ink = False
            self._last_sample_flagged = False
            self._last_sample_reasons = []
            self._current_target_count = 0
            self._prompt_index += 1
            if self._prompt_index >= len(self._prompts):
                self._close_current_block_locked(t, end_frame=len(self._t))
                self._phase = RecorderPhase.COMPLETED
            elif self._rest_due:
                self._start_rest_locked(t, len(self._t))
            else:
                self._phase = RecorderPhase.PROMPT_READY
            self._schedule_save_locked()
        return self.state()

    def repeat_current_target(self, count: int = 1) -> dict[str, Any]:
        """Queue '+ Another Sample of This' for the active/last prompt on demand."""
        add_n = max(1, min(50, int(count)))
        with self._lock:
            ref = self.current_prompt or (self._prompts[-1] if self._prompts else None)
            if ref is None:
                raise ValueError("No active prompt to repeat.")
            if self._phase == RecorderPhase.COMPLETED:
                base_idx = len(self._prompts)
                for j in range(add_n):
                    self._prompts.append(ProtocolPrompt(
                        prompt_id=f"{ref.prompt_id}:rep{len(self._prompts) + j}",
                        task_id=ref.task_id,
                        target_text=ref.target_text,
                        label_type=ref.label_type,
                        repetition=ref.repetition + 1 + j,
                        style=ref.style,
                        instruction=ref.instruction,
                        guide_strokes=ref.guide_strokes,
                        drill_kind=ref.drill_kind,
                        speed_tag=ref.speed_tag,
                        size_tag=ref.size_tag,
                        distance_tag=ref.distance_tag,
                        lighting_tag=ref.lighting_tag,
                    ))
                self._prompt_index = base_idx
                self._phase = RecorderPhase.PROMPT_READY
            else:
                for j in range(add_n):
                    self._prompts.insert(self._prompt_index + 1 + j, ProtocolPrompt(
                        prompt_id=f"{ref.prompt_id}:extra{len(self._prompts) + j}",
                        task_id=ref.task_id,
                        target_text=ref.target_text,
                        label_type=ref.label_type,
                        repetition=ref.repetition + 1 + j,
                        style=ref.style,
                        instruction=ref.instruction,
                        guide_strokes=ref.guide_strokes,
                        drill_kind=ref.drill_kind,
                        speed_tag=ref.speed_tag,
                        size_tag=ref.size_tag,
                        distance_tag=ref.distance_tag,
                        lighting_tag=ref.lighting_tag,
                    ))
                if self.stay_on_target and self.target_reps is not None:
                    self.target_reps += add_n
            self._schedule_save_locked()
        return self.state()

    def state(self) -> dict[str, Any]:
        with self._lock:
            now = float(self.clock())
            if self._clock_aligned and self._prev_t is not None:
                aligned_now = max(self._prev_t, now + self._clock_offset)
            else:
                aligned_now = now
            prompt = self.current_prompt
            block_elapsed = (
                max(0.0, aligned_now - self._block_start_t)
                if self._block_start_t is not None else 0.0
            )
            rest_remaining = (
                max(0.0, self.config.rest_s - (aligned_now - self._rest_started_t))
                if self._phase == RecorderPhase.REST and self._rest_started_t is not None else 0.0
            )
            anchor_hold_elapsed = (
                max(0.0, aligned_now - self._anchor_hold_start_t)
                if self._phase == RecorderPhase.ANCHOR_HOLD and self._anchor_hold_start_t is not None else 0.0
            )
            quality = self._current_sample_quality_locked()
            if self.trigger_type == TriggerType.PINCH.value:
                ready_cue = "READY (pinch auto-start)"
            elif self.trigger_type == TriggerType.TOGGLE_SPACE.value:
                ready_cue = "Press Space once to start / press again to finish"
            else:
                ready_cue = "Hold Space to draw (ends on release + idle)"
            var_speed, var_size = self._active_variation_tags_locked(prompt)
            tgt_text = prompt.target_text if prompt is not None else None
            live_sec_since_rest = (
                max(0.0, aligned_now - self._rest_anchor_t)
                if self._rest_anchor_t is not None
                else (self._seconds_since_rest[-1] if self._seconds_since_rest else 0.0)
            )
            cum_counts = dict(self._initial_target_counts)
            for tgt_k, tgt_v in self._target_counts.items():
                cum_counts[tgt_k] = cum_counts.get(tgt_k, 0) + int(tgt_v)
            return {
                "active": self._phase != RecorderPhase.COMPLETED,
                "phase": self._phase.value,
                "schema_version": DATASET_SCHEMA_VERSION,
                "writer_id": self.writer_id,
                "session_id": self.session_id,
                "protocol_id": self.plan.protocol_id,
                "trigger_type": self.trigger_type,
                "pen_state_quality": self.pen_state_quality,
                "hand": self.hand,
                "mirror_state": self.mirror_state,
                "countdown_enabled": False,
                "ready_cue": ready_cue,
                "prompt_index": self._prompt_index,
                "total_prompts": len(self._prompts),
                "progress_pct": round(100.0 * self._prompt_index / max(1, len(self._prompts)), 2),
                "completed_samples": sum(1 for s in self._samples if s.confirmed),
                "saved_samples": len(self._samples),
                "discarded_samples": sum(1 for s in self._samples if s.discarded),
                "flagged_samples": sum(1 for s in self._samples if s.fps_flag or s.visibility_flag),
                "stay_on_target": self.stay_on_target,
                "target_reps": self.target_reps,
                "current_target_count": self._target_counts.get(tgt_text, 0) if tgt_text else 0,
                "cumulative_target_count": cum_counts.get(tgt_text, 0) if tgt_text else 0,
                "counts_by_target": dict(self._target_counts),
                "cumulative_counts_by_target": cum_counts,
                "coverage": build_character_coverage(cum_counts),
                "last_sample_clean": dict(self._last_sample_clean) if self._last_sample_clean else None,
                "guide_mode": self.guide_mode,
                "variation_nudge": self.variation_nudge,
                "current_condition_tags": {
                    "speed_tag": var_speed,
                    "size_tag": var_size,
                    "distance_tag": self.distance_tag,
                    "lighting_tag": self.lighting_tag,
                },
                "filmstrip": self._build_filmstrip_locked(target_text=tgt_text, limit=20),
                "block_id": self._block_id,
                "block_elapsed_s": round(block_elapsed, 2),
                "block_length_s": self.config.block_length_s,
                "break_reminder": bool(self._rest_due or block_elapsed >= self.config.block_length_s),
                "rest_remaining_s": round(rest_remaining, 2),
                "rest_s": self.config.rest_s,
                "seconds_since_rest": round(live_sec_since_rest, 3),
                "anchor": {
                    "done": self._calibration_anchor is not None,
                    "hold_elapsed_s": round(anchor_hold_elapsed, 2),
                    "hold_target_s": self.config.anchor_hold_seconds,
                    "corner_index": self._anchor_corner_idx,
                    "corner_target": (
                        list(DEFAULT_ANCHOR_CORNERS[self._anchor_corner_idx])
                        if self._phase == RecorderPhase.ANCHOR_CORNERS and self._anchor_corner_idx < 4
                        else None
                    ),
                },
                "prompt": prompt.to_dict() if prompt is not None else None,
                "quality": quality,
                "flagged_review": {
                    "active": self._phase == RecorderPhase.REVIEW_FLAGGED,
                    "reasons": list(self._last_sample_reasons),
                    "offer_redo": self._phase == RecorderPhase.REVIEW_FLAGGED,
                },
                "total_frames": len(self._t),
                "preroll_buffered_frames": self._preroll_ring.count,
                "idle_frames_dropped": self._preroll_ring.dropped_frames,
                "writer_queue_depth": self._save_queue.qsize(),
                "writer_queue_coalesced": self.writer_queue_coalesced,
                "save_generation": self.save_generation,
                "max_observe_ms": round(self.max_observe_ms, 3),
            }

    def latest_sample_slices(self) -> dict[str, Any] | None:
        """Return lightweight arrays + 2D strokes for the latest active or finalized sample."""
        with self._lock:
            if self._phase == RecorderPhase.RECORDING and self._sample_start_frame is not None:
                s0, s1 = self._sample_start_frame, len(self._t)
                raw_strokes: list[list[list[float]]] = []
                cur: list[list[float]] = []
                for idx in range(s0, s1):
                    if self._pen_state[idx] == PenStateLabel.INK.value and self._tracking_valid[idx]:
                        pt = self._raw_2d_xy[idx] if idx < len(self._raw_2d_xy) else None
                        if pt is not None:
                            cur.append([float(pt[0]), float(pt[1])])
                    elif cur:
                        raw_strokes.append(cur)
                        cur = []
                if cur:
                    raw_strokes.append(cur)
            elif self._samples:
                last = self._samples[-1]
                s0, s1 = last.start_frame, min(last.end_frame, len(self._t))
                raw_strokes = list(last.raw_strokes or [])
            else:
                return None

            if s1 <= s0:
                return None
            return {
                "landmarks": np.stack(self._landmarks_raw[s0:s1], axis=0),
                "tracking_valid": np.asarray(self._tracking_valid[s0:s1], dtype=np.bool_),
                "pen_state": np.asarray(self._pen_state[s0:s1], dtype="U8"),
                "cap_xy": np.asarray(self._cap_xy[s0:s1], dtype=np.float32) if self._saw_cap else None,
                "finger": str(self.app_config.pen_finger),
                "raw_strokes": raw_strokes,
            }

    def _commit_frame_locked(
        self,
        *,
        t: float,
        frame_age_ms: float,
        measured_fps: float,
        seconds_since_rest: float,
        landmarks_raw: np.ndarray,
        world_landmarks: np.ndarray,
        has_world: bool,
        cap_xy: tuple[float, float] | None,
        cap_conf: float,
        handedness: str,
        confidence: float,
        tracking_valid: bool,
        invalid_reason: str,
        trigger_signal: float,
        pen_state: str,
        tracking_mode: str = "LOCKED_HAND",
        tracking_source: str = "mediapipe",
        raw_2d_xy: tuple[float, float] | None = None,
        display_2d_xy: tuple[float, float] | None = None,
    ) -> int:
        idx = len(self._t)
        self._t.append(float(t))
        self._frame_age_ms.append(float(frame_age_ms))
        self._measured_fps.append(float(measured_fps))
        self._seconds_since_rest.append(float(seconds_since_rest))
        self._landmarks_raw.append(landmarks_raw)
        self._world_landmarks.append(world_landmarks)
        if has_world:
            self._saw_world_landmarks = True
        if cap_xy is not None and math.isfinite(float(cap_xy[0])) and math.isfinite(float(cap_xy[1])):
            self._cap_xy.append((float(cap_xy[0]), float(cap_xy[1])))
            self._cap_conf.append(float(cap_conf) if math.isfinite(float(cap_conf)) else 0.0)
            self._saw_cap = True
        else:
            self._cap_xy.append((math.nan, math.nan))
            self._cap_conf.append(0.0)
        self._handedness.append(handedness)
        self._confidence.append(float(confidence))
        self._tracking_valid.append(bool(tracking_valid))
        self._invalid_reason.append(invalid_reason)
        self._trigger_signal.append(float(trigger_signal))
        self._pen_state.append(pen_state)
        self._tracking_mode_frame.append(str(tracking_mode or "LOCKED_HAND"))
        self._tracking_source.append(str(tracking_source or "mediapipe"))
        self._raw_2d_xy.append(raw_2d_xy)
        self._display_2d_xy.append(display_2d_xy)
        return idx

    def _flush_preroll_to_active_locked(self, current_t: float) -> int:
        pre_start = len(self._t)
        min_t = float(current_t) - float(self.config.pre_roll_s)
        entries = self._preroll_ring.drain_since(min_t)
        for item in entries:
            self._commit_frame_locked(**item)
        return pre_start

    # -- Frame Observation (strictly O(1) in-memory; never touches disk) -------
    def observe_frame(
        self,
        track: TrackResult,
        detection: Detection | None = None,
        *,
        space_held: bool = False,
        frame_age_ms: float = 0.0,
        measured_fps: float | None = None,
        cap_xy: tuple[float, float] | None = None,
        cap_conf: float | None = None,
        toggle_active_override: bool | None = None,
        return_state: bool = True,
        raw_2d_xy: tuple[float, float] | None = None,
        display_2d_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any] | None:
        t0_perf = time.perf_counter()
        with self._lock:
            if self._phase == RecorderPhase.COMPLETED:
                return self.state() if return_state else None

            t = self._aligned_t(track.timestamp)
            if self._rest_anchor_t is None:
                self._rest_anchor_t = t
            if self._block_start_t is None and self._phase not in (RecorderPhase.ANCHOR_HOLD, RecorderPhase.ANCHOR_CORNERS):
                self._block_start_t = t

            valid = bool(track.valid)

            lm = np.full((21, 3), np.nan, dtype=np.float32)
            wl = np.full((21, 3), np.nan, dtype=np.float32)
            has_world_row = False
            hand_str = ""
            conf = 0.0
            if detection is not None and detection.landmarks is not None:
                arr = np.asarray(detection.landmarks, dtype=np.float32)
                if arr.shape == (21, 3):
                    lm = arr
                elif arr.shape == (21, 2):
                    lm[:, :2] = arr
                    lm[:, 2] = 0.0
                if detection.world_landmarks is not None:
                    warr = np.asarray(detection.world_landmarks, dtype=np.float32)
                    if warr.shape == (21, 3):
                        wl = warr
                        has_world_row = True
                hand_str = str(detection.handedness or "")
                conf = float(detection.confidence) if math.isfinite(detection.confidence) else 0.0
            elif valid and track.point_xy is not None:
                # Reconstruct tip if caller only supplied TrackResult without Detection (e.g. CAP_ONLY)
                pen_idx = self.app_config.fingers.get(self.app_config.pen_finger, self.app_config.index_tip)
                lm[pen_idx, :2] = np.asarray(track.point_xy, dtype=np.float32)
                lm[pen_idx, 2] = 0.0
                hand_str = self.hand if self.hand in ("Left", "Right") else ""
                conf = 1.0

            last_valid_fps = next(
                (x for x in reversed(self._measured_fps) if math.isfinite(x) and 0.0 < x <= MAX_VALID_FPS),
                None,
            )
            if measured_fps is not None and math.isfinite(measured_fps) and 0.0 < measured_fps <= MAX_VALID_FPS:
                fps_val = float(measured_fps)
            elif self._last_observed_t is not None and (t - self._last_observed_t) >= MIN_FRAME_DT_S:
                fps_val = min(MAX_VALID_FPS, float(1.0 / (t - self._last_observed_t)))
            elif len(self._t) > 0 and (t - self._t[-1]) >= MIN_FRAME_DT_S:
                fps_val = min(MAX_VALID_FPS, float(1.0 / (t - self._t[-1])))
            elif last_valid_fps is not None:
                fps_val = float(last_valid_fps)
            else:
                fps_val = min(MAX_VALID_FPS, max(0.0, float(self.app_config.reference_fps)))
            self._last_observed_t = t

            if self.trigger_type == TriggerType.HOLD_SPACE.value:
                trig_sig = 1.0 if space_held else 0.0
                is_ink = bool(space_held)
            elif self.trigger_type == TriggerType.TOGGLE_SPACE.value:
                if toggle_active_override is not None:
                    self._toggle_space_ink = bool(toggle_active_override)
                elif space_held and not self._prev_space_held:
                    self._toggle_space_ink = not self._toggle_space_ink
                trig_sig = 1.0 if self._toggle_space_ink else 0.0
                is_ink = bool(self._toggle_space_ink)
            else:
                pr = float(track.pinch_ratio) if (valid and math.isfinite(track.pinch_ratio)) else math.nan
                trig_sig = pr
                trig_active = self._pinch.update(pr) if (valid and math.isfinite(pr)) else self._pinch.active
                self._pen.update(valid, trig_active)
                is_ink = (self._pen.state.value == "WRITING")

            pen_lbl = PenStateLabel.INK.value if is_ink else PenStateLabel.TRANSIT.value

            # Advance REST countdown cleanly BEFORE computing seconds_since_rest so reset takes effect immediately
            just_finished_rest = False
            if self._phase == RecorderPhase.REST:
                if self._rest_started_t is not None and (t - self._rest_started_t) >= self.config.rest_s:
                    self._finish_rest_locked(t, next_block_frame=len(self._t))
                    just_finished_rest = True
                    self._preroll_ring.clear(count_as_dropped=True)

            sec_since_rest = max(0.0, t - self._rest_anchor_t)

            # Check block timer
            if (
                self._block_start_t is not None
                and self._phase in (RecorderPhase.PROMPT_READY, RecorderPhase.RECORDING, RecorderPhase.REVIEW_FLAGGED)
                and (t - self._block_start_t) >= self.config.block_length_s
            ):
                self._rest_due = True

            eff_cap_xy = cap_xy if cap_xy is not None else getattr(track, "cap_xy", None)
            eff_cap_conf = cap_conf if cap_conf is not None else (getattr(track, "cap_conf", None) if eff_cap_xy is not None else None)
            cap_pair = (float(eff_cap_xy[0]), float(eff_cap_xy[1])) if eff_cap_xy is not None else None
            cap_conf_val = float(eff_cap_conf) if (eff_cap_conf is not None and math.isfinite(float(eff_cap_conf))) else 0.0
            frame_mode = normalize_tracking_mode(getattr(track, "tracking_mode", None) or getattr(self.app_config, "tracking_mode", "LOCKED_HAND"))
            frame_src = str(getattr(track, "tracking_source", None) or ("cap" if cap_pair is not None else "mediapipe"))
            if raw_2d_xy is not None:
                eff_raw_2d = (round(float(raw_2d_xy[0]), 2), round(float(raw_2d_xy[1]), 2))
            elif valid and track.point_xy is not None and math.isfinite(track.point_xy[0]) and math.isfinite(track.point_xy[1]):
                mx, my = map_reach(track.point_xy, self.app_config)
                eff_raw_2d = (round(float(mx), 2), round(float(my), 2))
            else:
                eff_raw_2d = None
            eff_disp_2d = (
                (round(float(display_2d_xy[0]), 2), round(float(display_2d_xy[1]), 2))
                if display_2d_xy is not None else eff_raw_2d
            )
            row_kwargs = dict(
                t=t,
                frame_age_ms=float(frame_age_ms),
                measured_fps=fps_val,
                seconds_since_rest=float(sec_since_rest),
                landmarks_raw=lm,
                world_landmarks=wl,
                has_world=has_world_row,
                cap_xy=cap_pair,
                cap_conf=cap_conf_val,
                handedness=hand_str,
                confidence=conf,
                tracking_valid=valid,
                invalid_reason=track.reason.value,
                trigger_signal=trig_sig,
                pen_state=pen_lbl,
                tracking_mode=frame_mode,
                tracking_source=frame_src,
                raw_2d_xy=eff_raw_2d if is_ink else None,
                display_2d_xy=eff_disp_2d if is_ink else None,
            )

            # Phase state machine + active-segment gating (never bloat idle/rest to disk)
            if self._phase == RecorderPhase.ANCHOR_HOLD:
                frame_idx = self._commit_frame_locked(**row_kwargs)
                self._step_anchor_hold_locked(frame_idx, t, valid, track.point_xy)
            elif self._phase == RecorderPhase.ANCHOR_CORNERS:
                frame_idx = self._commit_frame_locked(**row_kwargs)
                self._step_anchor_corners_locked(frame_idx, t, valid, track.point_xy)
            elif self._phase == RecorderPhase.RECORDING:
                frame_idx = self._commit_frame_locked(**row_kwargs)
                self._step_recording_locked(frame_idx, t, valid, space_held, is_ink)
            elif self._phase == RecorderPhase.PROMPT_READY:
                if self._rest_due:
                    self._commit_frame_locked(**row_kwargs)
                    self._preroll_ring.clear(count_as_dropped=True)
                    self._start_rest_locked(t, len(self._t))
                elif just_finished_rest:
                    frame_idx = self._commit_frame_locked(**row_kwargs)
                    if self._should_auto_start_sample_locked(valid, space_held, is_ink):
                        self._start_sample_locked(
                            frame_idx, t, space_held=space_held, is_ink=is_ink, pre_start_frame=frame_idx
                        )
                elif self._should_auto_start_sample_locked(valid, space_held, is_ink):
                    pre_start = self._flush_preroll_to_active_locked(t)
                    frame_idx = self._commit_frame_locked(**row_kwargs)
                    self._start_sample_locked(
                        frame_idx, t, space_held=space_held, is_ink=is_ink, pre_start_frame=pre_start
                    )
                else:
                    self._preroll_ring.push(**row_kwargs)
            elif just_finished_rest:
                self._commit_frame_locked(**row_kwargs)
            else:
                self._preroll_ring.push(**row_kwargs)

            self._prev_space_held = bool(space_held)

        elapsed_ms = (time.perf_counter() - t0_perf) * 1000.0
        if elapsed_ms > self.max_observe_ms:
            self.max_observe_ms = elapsed_ms
        return self.state() if return_state else None

    def _step_anchor_hold_locked(self, frame_idx: int, t: float, valid: bool, point_xy: tuple[float, float] | None) -> None:
        if not valid or point_xy is None:
            grace_s = min(0.25, 0.5 * max(0.05, float(self.config.anchor_hold_seconds)))
            if (
                self._anchor_hold_start_t is not None
                and self._anchor_last_valid_t is not None
                and (t - self._anchor_last_valid_t) <= grace_s
            ):
                return
            self._anchor_hold_start_t = None
            self._anchor_hold_origin = None
            self._anchor_last_valid_t = None
            return
        self._anchor_last_valid_t = t
        if self._anchor_hold_start_t is None:
            if not any(e.event_type == EventType.ANCHOR_START.value for e in self._events):
                self._anchor_start_frame = frame_idx
                self._events.append(DatasetEvent(t=t, frame_idx=frame_idx, event_type=EventType.ANCHOR_START.value))
            self._anchor_hold_start_t = t
            self._anchor_hold_start_frame = frame_idx
            self._anchor_hold_origin = point_xy
            return
        dist = math.hypot(point_xy[0] - self._anchor_hold_origin[0], point_xy[1] - self._anchor_hold_origin[1])
        if dist > self.app_config.calibration_hold_radius:
            self._anchor_hold_start_t = t
            self._anchor_hold_start_frame = frame_idx
            self._anchor_hold_origin = point_xy
            return
        if (t - self._anchor_hold_start_t) >= self.config.anchor_hold_seconds:
            self._phase = RecorderPhase.ANCHOR_CORNERS
            self._anchor_corner_idx = 0
            self._anchor_corner_frames = []

    def _step_anchor_corners_locked(self, frame_idx: int, t: float, valid: bool, point_xy: tuple[float, float] | None) -> None:
        if not valid or point_xy is None or self._anchor_corner_idx >= len(DEFAULT_ANCHOR_CORNERS):
            return
        cx, cy = DEFAULT_ANCHOR_CORNERS[self._anchor_corner_idx]
        if math.hypot(point_xy[0] - cx, point_xy[1] - cy) <= self.corner_radius:
            self._anchor_corner_frames.append(frame_idx)
            self._anchor_corner_idx += 1
            if self._anchor_corner_idx >= len(DEFAULT_ANCHOR_CORNERS):
                anchor_id = f"anc_{self.session_id}"
                self._calibration_anchor = CalibrationAnchorSegment(
                    anchor_id=anchor_id,
                    start_frame=self._anchor_start_frame,
                    end_frame=frame_idx + 1,
                    hold_start_frame=self._anchor_hold_start_frame,
                    hold_end_frame=self._anchor_corner_frames[0],
                    corner_frames=list(self._anchor_corner_frames),
                )
                self._calibration_anchor_id = anchor_id
                self._events.append(DatasetEvent(t=t, frame_idx=frame_idx, event_type=EventType.ANCHOR_END.value))
                self._block_id = 0
                self._block_start_frame = frame_idx + 1
                self._block_start_t = t
                self._rest_anchor_t = t
                self._events.append(DatasetEvent(t=t, frame_idx=frame_idx + 1, event_type=EventType.BLOCK_START.value, block_id=0))
                self._phase = RecorderPhase.PROMPT_READY
                self._schedule_save_locked()

    def skip_anchor(self) -> dict[str, Any]:
        """Advance ANCHOR_HOLD / ANCHOR_CORNERS directly to PROMPT_READY."""
        with self._lock:
            if self._phase in (RecorderPhase.ANCHOR_HOLD, RecorderPhase.ANCHOR_CORNERS):
                self._phase = RecorderPhase.PROMPT_READY
                self._anchor_hold_start_t = None
                self._anchor_hold_origin = None
                self._anchor_last_valid_t = None
                self._anchor_corner_idx = 0
                now = self._aligned_t(self.clock())
                if self._rest_anchor_t is None:
                    self._rest_anchor_t = now
                if self._block_start_t is None:
                    self._block_start_t = now
                    self._events.append(
                        DatasetEvent(
                            t=now,
                            frame_idx=len(self._t),
                            event_type=EventType.BLOCK_START.value,
                            block_id=self._block_id,
                        )
                    )
                self._schedule_save_locked()
        return self.state()

    def _should_auto_start_sample_locked(self, valid: bool, space_held: bool, is_ink: bool = False) -> bool:
        if self.current_prompt is None:
            return False
        if self.trigger_type == TriggerType.HOLD_SPACE.value:
            return bool(space_held and not self._prev_space_held)
        if self.trigger_type == TriggerType.TOGGLE_SPACE.value:
            return bool(is_ink and space_held and not self._prev_space_held)
        return bool(valid and self.config.pinch_ready_cue)

    def _start_sample_locked(
        self,
        frame_idx: int,
        t: float,
        *,
        space_held: bool,
        is_ink: bool = False,
        pre_start_frame: int | None = None,
    ) -> None:
        prompt = self.current_prompt
        if prompt is None:
            return
        self._sample_counter += 1
        self._sample_id = f"smp_{self._sample_counter:04d}"
        min_allowed = max(
            self._calibration_anchor.end_frame if self._calibration_anchor else 0,
            self._samples[-1].end_frame if self._samples else 0,
        )
        if pre_start_frame is not None:
            self._sample_start_frame = max(min_allowed, int(pre_start_frame))
        else:
            fps_est = self._measured_fps[-1] if self._measured_fps else self.app_config.reference_fps
            lead_frames = max(0, int(round(self.config.pre_roll_s * max(1.0, fps_est))))
            self._sample_start_frame = max(min_allowed, frame_idx - lead_frames)
        if self.trigger_type == TriggerType.HOLD_SPACE.value:
            self._saw_ink_in_sample = bool(space_held)
        elif self.trigger_type == TriggerType.TOGGLE_SPACE.value:
            self._saw_ink_in_sample = bool(is_ink)
        else:
            self._saw_ink_in_sample = False
        self._idle_since_t = None
        self._phase = RecorderPhase.RECORDING
        self._events.append(DatasetEvent(
            t=t,
            frame_idx=frame_idx,
            event_type=EventType.PROMPT_START.value,
            block_id=self._block_id,
            sample_id=self._sample_id,
            payload={
                "prompt_id": prompt.prompt_id,
                "target_text": prompt.target_text,
                "guide_mode": self.guide_mode,
            },
        ))
        if self.trigger_type in (TriggerType.HOLD_SPACE.value, TriggerType.TOGGLE_SPACE.value) and (space_held or is_ink):
            self._events.append(DatasetEvent(
                t=t, frame_idx=frame_idx, event_type=EventType.KEY_DOWN.value,
                block_id=self._block_id, sample_id=self._sample_id,
            ))

    def _step_recording_locked(self, frame_idx: int, t: float, valid: bool, space_held: bool, is_ink: bool) -> None:
        if self.trigger_type == TriggerType.HOLD_SPACE.value:
            if space_held and not self._prev_space_held:
                self._events.append(DatasetEvent(
                    t=t, frame_idx=frame_idx, event_type=EventType.KEY_DOWN.value,
                    block_id=self._block_id, sample_id=self._sample_id,
                ))
            elif not space_held and self._prev_space_held:
                self._events.append(DatasetEvent(
                    t=t, frame_idx=frame_idx, event_type=EventType.KEY_UP.value,
                    block_id=self._block_id, sample_id=self._sample_id,
                ))
        elif self.trigger_type == TriggerType.TOGGLE_SPACE.value:
            if space_held and not self._prev_space_held:
                evt = EventType.KEY_DOWN.value if is_ink else EventType.KEY_UP.value
                self._events.append(DatasetEvent(
                    t=t, frame_idx=frame_idx, event_type=evt,
                    block_id=self._block_id, sample_id=self._sample_id,
                ))

        if is_ink:
            self._saw_ink_in_sample = True
            self._idle_since_t = None
        elif self._saw_ink_in_sample:
            if self._idle_since_t is None:
                self._idle_since_t = t
            elif (t - self._idle_since_t) >= self.config.idle_timeout_s:
                self._finalize_sample_locked(end_frame=frame_idx + 1, t=t)

    def _finalize_sample_locked(self, *, end_frame: int, t: float, discarded: bool = False) -> None:
        prompt = self.current_prompt
        if prompt is None or self._sample_start_frame is None or self._sample_id is None:
            return
        s0 = self._sample_start_frame
        s1 = max(s0, end_frame)
        q = self._compute_quality_slice_locked(s0, s1)
        flagged = bool(q["flagged"])
        reasons: list[str] = []
        if q["fps_flag"]:
            reasons.append("LOW_FPS")
        if q["visibility_flag"]:
            reasons.append("LOW_VISIBILITY")

        spd_tag, sz_tag = self._active_variation_tags_locked(prompt)
        cond_tags = {
            "speed_tag": spd_tag,
            "size_tag": sz_tag,
            "distance_tag": self.distance_tag,
            "lighting_tag": self.lighting_tag,
            "variation_nudge": bool(self.variation_nudge),
        }
        ink_labels = list(self._pen_state[s0:s1])
        strokes_2d: list[dict[str, Any]] = []
        raw_strokes_2d: list[list[list[float]]] = []
        raw_stroke_times: list[list[float]] = []
        cur_raw: list[list[float]] = []
        cur_disp: list[list[float]] = []
        cur_times: list[float] = []
        for idx in range(s0, min(s1, len(self._pen_state))):
            is_ink_f = (self._pen_state[idx] == PenStateLabel.INK.value) and bool(self._tracking_valid[idx])
            rpt = self._raw_2d_xy[idx] if idx < len(self._raw_2d_xy) else None
            dpt = self._display_2d_xy[idx] if idx < len(self._display_2d_xy) else None
            if is_ink_f and (rpt is not None or dpt is not None):
                pt_r = [float((rpt or dpt)[0]), float((rpt or dpt)[1])]
                pt_d = [float((dpt or rpt)[0]), float((dpt or rpt)[1])]
                cur_raw.append(pt_r)
                cur_disp.append(pt_d)
                cur_times.append(float(self._t[idx]))
            elif cur_raw:
                strokes_2d.append({"raw_points": cur_raw, "display_points": cur_disp})
                raw_strokes_2d.append(cur_raw)
                raw_stroke_times.append(cur_times)
                cur_raw, cur_disp, cur_times = [], [], []
        if cur_raw:
            strokes_2d.append({"raw_points": cur_raw, "display_points": cur_disp})
            raw_strokes_2d.append(cur_raw)
            raw_stroke_times.append(cur_times)

        clean_res = clean_strokes(
            raw_strokes_2d,
            timestamps=raw_stroke_times if raw_stroke_times else None,
            config=self.cleaner_config,
        ) if raw_strokes_2d else None
        if clean_res is not None:
            self._last_sample_clean = {"sample_id": self._sample_id, **clean_res}

        attempt_idx = (
            int(self._initial_target_counts.get(prompt.target_text, 0))
            + int(self._target_counts.get(prompt.target_text, 0))
            + 1
        )
        active_t_mode = normalize_tracking_mode(getattr(self.app_config, "tracking_mode", "LOCKED_HAND"))
        smp = DatasetSample(
            sample_id=self._sample_id,
            target_text=prompt.target_text,
            label_type=prompt.label_type,
            confirmed=bool(not discarded and not flagged),
            start_frame=s0,
            end_frame=s1,
            block_id=self._block_id,
            prompt_id=prompt.prompt_id,
            ink_transit_labels=ink_labels,
            fps_flag=bool(q["fps_flag"]),
            visibility_flag=bool(q["visibility_flag"]),
            discarded=bool(discarded),
            measured_fps=q["measured_fps"],
            visible_hand_pct=q["visible_hand_pct"],
            data_origin=self.data_origin,
            guide_mode=self.guide_mode,
            condition_tags=cond_tags,
            attempt_index=attempt_idx,
            tracking_mode=active_t_mode,
            finger=str(self.app_config.pen_finger),
            strokes_2d=strokes_2d or None,
            raw_strokes=clean_res["raw_strokes"] if clean_res is not None else None,
            cleaned_strokes=clean_res["cleaned_strokes"] if clean_res is not None else None,
            removed_segments=clean_res["removed_segments"] if clean_res is not None else None,
            verified_text=prompt.target_text,
        )
        self._samples.append(smp)
        if not discarded:
            self._current_target_count += 1
            self._target_counts[prompt.target_text] = self._target_counts.get(prompt.target_text, 0) + 1
        self._events.append(DatasetEvent(
            t=t,
            frame_idx=s1 - 1 if s1 > 0 else 0,
            event_type=EventType.PROMPT_END.value,
            block_id=self._block_id,
            sample_id=self._sample_id,
            payload={"flagged": flagged, "discarded": discarded, "guide_mode": self.guide_mode},
        ))

        self._sample_start_frame = None
        self._sample_id = None
        self._saw_ink_in_sample = False
        self._idle_since_t = None
        self._toggle_space_ink = False

        if discarded:
            self._advance_prompt_locked(t, frame_idx=s1, was_discarded=True)
        elif flagged:
            self._last_sample_flagged = True
            self._last_sample_reasons = reasons
            self._phase = RecorderPhase.REVIEW_FLAGGED
        else:
            self._last_sample_flagged = False
            self._last_sample_reasons = []
            self._advance_prompt_locked(t, frame_idx=s1, was_discarded=False)

        self._schedule_save_locked()

    def _advance_prompt_locked(self, t: float, *, frame_idx: int, was_discarded: bool = False) -> None:
        if self.stay_on_target and not was_discarded:
            if self.target_reps is None or self._current_target_count < self.target_reps:
                if self._rest_due:
                    self._start_rest_locked(t, frame_idx)
                else:
                    self._phase = RecorderPhase.PROMPT_READY
                return
            self._current_target_count = 0

        self._prompt_index += 1
        if not was_discarded:
            self._current_target_count = 0
        if self._prompt_index >= len(self._prompts):
            self._close_current_block_locked(t, end_frame=frame_idx)
            self._phase = RecorderPhase.COMPLETED
            return
        if self._rest_due:
            self._start_rest_locked(t, frame_idx)
        else:
            self._phase = RecorderPhase.PROMPT_READY

    def _close_current_block_locked(self, t: float, *, end_frame: int) -> None:
        if any(b.block_id == self._block_id for b in self._blocks):
            return
        p = self._prompts[min(self._prompt_index, max(0, len(self._prompts) - 1))] if self._prompts else None
        spd = p.speed_tag if p else "normal"
        sz = p.size_tag if p else "normal"
        if end_frame >= self._block_start_frame:
            self._blocks.append(BlockMetadata(
                block_id=self._block_id,
                speed_tag=spd,
                size_tag=sz,
                distance_tag=self.distance_tag,
                lighting_tag=self.lighting_tag,
                start_t=float(self._block_start_t if self._block_start_t is not None else t),
                end_t=float(t),
                start_frame=self._block_start_frame,
                end_frame=end_frame,
            ))

    def _start_rest_locked(self, t: float, frame_idx: int) -> None:
        self._close_current_block_locked(t, end_frame=frame_idx)
        self._rest_due = False
        self._rest_started_t = t
        self._phase = RecorderPhase.REST
        self._events.append(DatasetEvent(
            t=t, frame_idx=frame_idx, event_type=EventType.REST_START.value, block_id=self._block_id
        ))
        self._schedule_save_locked()

    def _finish_rest_locked(self, t: float, *, next_block_frame: int) -> None:
        self._events.append(DatasetEvent(
            t=t, frame_idx=next_block_frame, event_type=EventType.REST_END.value, block_id=self._block_id
        ))
        self._block_id += 1
        self._block_start_frame = next_block_frame
        self._block_start_t = t
        self._rest_started_t = None
        self._rest_anchor_t = t
        self._rest_due = False
        self._events.append(DatasetEvent(
            t=t, frame_idx=next_block_frame, event_type=EventType.BLOCK_START.value, block_id=self._block_id
        ))
        self._phase = RecorderPhase.COMPLETED if self._prompt_index >= len(self._prompts) else RecorderPhase.PROMPT_READY
        self._schedule_save_locked()

    # -- Explicit user controls ------------------------------------------------
    def confirm_sample(self) -> dict[str, Any]:
        """Confirm/accept the active sample or a flagged sample awaiting review."""
        with self._lock:
            t = self._prev_t if self._prev_t is not None else float(self.clock())
            if self._phase == RecorderPhase.RECORDING:
                self._finalize_sample_locked(end_frame=len(self._t), t=t)
            elif self._phase == RecorderPhase.REVIEW_FLAGGED and self._samples:
                last = self._samples[-1]
                self._samples[-1] = DatasetSample(**{**last.__dict__, "confirmed": True})
                self._last_sample_flagged = False
                self._last_sample_reasons = []
                self._advance_prompt_locked(t, frame_idx=len(self._t))
                self._schedule_save_locked()
            else:
                raise ValueError("INVALID_STATE: No active or flagged sample to confirm.")
        return self.state()

    def redo_sample(self, sample_id: str | None = None) -> dict[str, Any]:
        """Redo active/target sample cleanly while preserving immutable audit trail."""
        with self._lock:
            t = self._prev_t if self._prev_t is not None else float(self.clock())
            if sample_id is not None:
                idx = next((i for i, s in enumerate(self._samples) if s.sample_id == sample_id), None)
                if idx is None:
                    raise KeyError(f"Sample {sample_id!r} not found in session")
                old = self._samples[idx]
                if not old.discarded:
                    self._target_counts[old.target_text] = max(0, self._target_counts.get(old.target_text, 0) - 1)
                self._samples[idx] = DatasetSample(**{**old.__dict__, "discarded": True, "confirmed": False})
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.REDO.value,
                    block_id=self._block_id,
                    sample_id=old.sample_id,
                ))
                if self._phase == RecorderPhase.REVIEW_FLAGGED and idx == len(self._samples) - 1:
                    self._last_sample_flagged = False
                    self._last_sample_reasons = []
                self._phase = RecorderPhase.PROMPT_READY
                self._schedule_save_locked()
            elif self._phase == RecorderPhase.RECORDING:
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.REDO.value,
                    block_id=self._block_id,
                    sample_id=self._sample_id,
                ))
                self._sample_start_frame = None
                self._sample_id = None
                self._saw_ink_in_sample = False
                self._idle_since_t = None
                self._toggle_space_ink = False
                self._phase = RecorderPhase.PROMPT_READY
                self._schedule_save_locked()
            elif self._phase == RecorderPhase.REVIEW_FLAGGED and self._samples:
                last = self._samples[-1]
                if not last.discarded:
                    self._target_counts[last.target_text] = max(0, self._target_counts.get(last.target_text, 0) - 1)
                    if self.stay_on_target:
                        self._current_target_count = max(0, self._current_target_count - 1)
                self._samples[-1] = DatasetSample(**{**last.__dict__, "discarded": True, "confirmed": False})
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.REDO.value,
                    block_id=self._block_id,
                    sample_id=last.sample_id,
                ))
                self._last_sample_flagged = False
                self._last_sample_reasons = []
                self._phase = RecorderPhase.PROMPT_READY
                self._schedule_save_locked()
            elif self._samples:
                # Allow immediate undo/redo of last confirmed sample when returning to PROMPT_READY
                last = self._samples[-1]
                if not last.discarded:
                    self._target_counts[last.target_text] = max(0, self._target_counts.get(last.target_text, 0) - 1)
                    if self.stay_on_target:
                        self._current_target_count = max(0, self._current_target_count - 1)
                self._samples[-1] = DatasetSample(**{**last.__dict__, "discarded": True, "confirmed": False})
                if not self.stay_on_target and self._prompt_index > 0:
                    self._prompt_index -= 1
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.REDO.value,
                    block_id=self._block_id,
                    sample_id=last.sample_id,
                ))
                self._phase = RecorderPhase.PROMPT_READY
                self._schedule_save_locked()
            else:
                raise ValueError("INVALID_STATE: Nothing recorded yet to redo.")
        return self.state()

    def discard_sample(self, sample_id: str | None = None) -> dict[str, Any]:
        """Mark active, flagged, or target card sample as discarded (immutable audit log)."""
        with self._lock:
            t = self._prev_t if self._prev_t is not None else float(self.clock())
            if sample_id is not None:
                idx = next((i for i, s in enumerate(self._samples) if s.sample_id == sample_id), None)
                if idx is None:
                    raise KeyError(f"Sample {sample_id!r} not found in session")
                old = self._samples[idx]
                if not old.discarded:
                    self._target_counts[old.target_text] = max(0, self._target_counts.get(old.target_text, 0) - 1)
                self._samples[idx] = DatasetSample(**{**old.__dict__, "discarded": True, "confirmed": False})
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.DISCARD.value,
                    block_id=self._block_id,
                    sample_id=old.sample_id,
                ))
                if self._phase == RecorderPhase.REVIEW_FLAGGED and idx == len(self._samples) - 1:
                    self._last_sample_flagged = False
                    self._last_sample_reasons = []
                    self._advance_prompt_locked(t, frame_idx=len(self._t), was_discarded=True)
                self._schedule_save_locked()
            elif self._phase == RecorderPhase.RECORDING:
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.DISCARD.value,
                    block_id=self._block_id,
                    sample_id=self._sample_id,
                ))
                self._finalize_sample_locked(end_frame=len(self._t), t=t, discarded=True)
            elif self._phase == RecorderPhase.REVIEW_FLAGGED and self._samples:
                last = self._samples[-1]
                if not last.discarded:
                    self._target_counts[last.target_text] = max(0, self._target_counts.get(last.target_text, 0) - 1)
                self._samples[-1] = DatasetSample(**{**last.__dict__, "discarded": True, "confirmed": False})
                self._events.append(DatasetEvent(
                    t=t,
                    frame_idx=max(0, len(self._t) - 1),
                    event_type=EventType.DISCARD.value,
                    block_id=self._block_id,
                    sample_id=last.sample_id,
                ))
                self._last_sample_flagged = False
                self._last_sample_reasons = []
                self._advance_prompt_locked(t, frame_idx=len(self._t), was_discarded=True)
                self._schedule_save_locked()
            else:
                raise ValueError("INVALID_STATE: No active or flagged sample to discard.")
        return self.state()

    def trigger_rest(self) -> dict[str, Any]:
        with self._lock:
            t = self._prev_t if self._prev_t is not None else float(self.clock())
            if self._phase == RecorderPhase.RECORDING:
                self._rest_due = True
                self._finalize_sample_locked(end_frame=len(self._t), t=t)
            elif self._phase == RecorderPhase.PROMPT_READY:
                self._start_rest_locked(t, len(self._t))
            else:
                raise ValueError("INVALID_STATE: Cannot enter rest from current recorder phase.")
        return self.state()

    def complete_rest(self, *, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._phase != RecorderPhase.REST:
                raise ValueError("INVALID_STATE: Recorder is not currently resting.")
            now = self._aligned_t(float(self.clock()))
            elapsed = now - (self._rest_started_t or now)
            if not force and elapsed < self.config.rest_s:
                remaining = self.config.rest_s - elapsed
                raise ValueError(f"REST_IN_PROGRESS: Rest countdown has {remaining:.1f}s remaining.")
            self._finish_rest_locked(now, next_block_frame=len(self._t))
        return self.state()

    # -- Snapshot & Async Storage Serialization --------------------------------
    def build_session_snapshot(self) -> DatasetSession:
        with self._lock:
            n = len(self._t)
            t_end = self._t[-1] if n > 0 else float(self.clock())
            cur_prompt = self.current_prompt
            blocks = list(self._blocks)
            if (not any(b.block_id == self._block_id for b in blocks)
                    and (self._calibration_anchor is not None or self._phase != RecorderPhase.ANCHOR_HOLD)):
                if n > self._block_start_frame:
                    blocks.append(BlockMetadata(
                        block_id=self._block_id,
                        speed_tag=cur_prompt.speed_tag if cur_prompt else "normal",
                        size_tag=cur_prompt.size_tag if cur_prompt else "normal",
                        distance_tag=self.distance_tag,
                        lighting_tag=self.lighting_tag,
                        start_t=float(self._block_start_t if self._block_start_t is not None else (self._t[self._block_start_frame] if n > self._block_start_frame else t_end)),
                        end_t=float(t_end),
                        start_frame=self._block_start_frame,
                        end_frame=n,
                    ))

            fc = asdict(self.app_config)
            fc["recorder_state"] = {
                "seed": self.plan.seed,
                "session_index": self.plan.session_index,
                "prompt_index": self._prompt_index,
                "sample_counter": self._sample_counter,
                "block_id": self._block_id,
                "block_start_frame": self._block_start_frame,
                "anchor_done": self._phase not in (RecorderPhase.ANCHOR_HOLD, RecorderPhase.ANCHOR_CORNERS),
                "block_length_s": self.config.block_length_s,
                "rest_s": self.config.rest_s,
                "min_fps_gate": self.config.min_fps_gate,
                "min_visible_hand_pct": self.config.min_visible_hand_pct,
                "idle_timeout_s": self.config.idle_timeout_s,
                "pre_roll_s": self.config.pre_roll_s,
                "anchor_hold_seconds": self.config.anchor_hold_seconds,
                "guide_mode": self.guide_mode,
                "stay_on_target": self.stay_on_target,
                "target_reps": self.target_reps,
                "variation_nudge": self.variation_nudge,
                "idle_frames_dropped": self._preroll_ring.dropped_frames,
                "custom_prompts": [p.to_dict() for p in self._prompts] if self._has_custom_prompts else None,
            }
            if self.pipeline_snapshot is not None:
                fc["pipeline_snapshot"] = dict(self.pipeline_snapshot)

            meta = DatasetSessionMetadata(
                schema_version=DATASET_SCHEMA_VERSION,
                writer_id=self.writer_id,
                session_id=self.session_id,
                protocol_id=self.plan.protocol_id,
                hand=self.hand,
                mirror_state=self.mirror_state,
                trigger_type=self.trigger_type,
                pen_state_quality=self.pen_state_quality,
                distance_tag=self.distance_tag,
                lighting_tag=self.lighting_tag,
                blocks=blocks,
                camera_fingerprint=self.camera_fingerprint,
                software_version=self.software_version,
                config_hash=self.config.config_hash(),
                consent=self.consent_meta,
                calibration_anchor_id=self._calibration_anchor_id,
                data_origin=self.data_origin,
                has_world_landmarks=self._saw_world_landmarks,
                has_cap=self._saw_cap,
                filter_config=fc,
                created_at=self.created_at,
            )

            landmarks_arr = (
                np.stack(self._landmarks_raw, axis=0).astype(np.float32)
                if n > 0 else np.zeros((0, 21, 3), dtype=np.float32)
            )
            world_arr = (
                np.stack(self._world_landmarks, axis=0).astype(np.float32)
                if (n > 0 and self._saw_world_landmarks) else None
            )
            cap_xy_arr = (
                np.asarray(self._cap_xy, dtype=np.float32)
                if (n > 0 and self._saw_cap) else None
            )
            cap_conf_arr = (
                np.asarray(self._cap_conf, dtype=np.float32)
                if (n > 0 and self._saw_cap) else None
            )

            return DatasetSession(
                metadata=meta,
                t=np.asarray(self._t, dtype=np.float64),
                frame_age_ms=np.asarray(self._frame_age_ms, dtype=np.float32),
                measured_fps=np.asarray(self._measured_fps, dtype=np.float32),
                seconds_since_rest=np.asarray(self._seconds_since_rest, dtype=np.float32),
                landmarks_raw=landmarks_arr,
                world_landmarks=world_arr,
                handedness=np.asarray(self._handedness, dtype="U8"),
                confidence=np.asarray(self._confidence, dtype=np.float32),
                tracking_valid=np.asarray(self._tracking_valid, dtype=np.bool_),
                invalid_reason=np.asarray(self._invalid_reason, dtype="U20"),
                trigger_signal=np.asarray(self._trigger_signal, dtype=np.float32),
                pen_state=np.asarray(self._pen_state, dtype="U8"),
                events=list(self._events),
                samples=list(self._samples),
                calibration_anchor=self._calibration_anchor,
                cap_xy=cap_xy_arr,
                cap_conf=cap_conf_arr,
                tracking_mode_frame=(
                    np.asarray(self._tracking_mode_frame, dtype="U20")
                    if len(self._tracking_mode_frame) == n else None
                ),
                tracking_source=(
                    np.asarray(self._tracking_source, dtype="U20")
                    if len(self._tracking_source) == n else None
                ),
            )

    def _writer_loop(self) -> None:
        while True:
            item = self._save_queue.get()
            try:
                if item is None:
                    return
                # Coalesce multiple queued snapshots: always save latest snapshot cleanly
                latest = item
                saw_sentinel = False
                with self._queue_lock:
                    while True:
                        try:
                            nxt = self._save_queue.get_nowait()
                            self._save_queue.task_done()
                            if nxt is None:
                                saw_sentinel = True
                                break
                            self.writer_queue_coalesced += 1
                            latest = nxt
                        except queue.Empty:
                            break
                self.storage.save_session(latest)
                self.save_generation += 1
                if saw_sentinel:
                    return
            except BaseException as exc:
                self._save_error = exc
            finally:
                self._save_queue.task_done()

    def _schedule_save_locked(self) -> None:
        if self._closed:
            return
        snap = self.build_session_snapshot()
        if self.async_save and self._writer_thread is not None and self._writer_thread.is_alive():
            with self._queue_lock:
                while self._save_queue.full():
                    try:
                        dropped = self._save_queue.get_nowait()
                        self._save_queue.task_done()
                        if dropped is None:
                            self._save_queue.put_nowait(None)
                            return
                        self.writer_queue_coalesced += 1
                    except queue.Empty:
                        break
                self._save_queue.put_nowait(snap)
        else:
            self.storage.save_session(snap)
            self.save_generation += 1

    def flush(self, timeout: float = 10.0) -> None:
        """Persist latest state and wait for background writer queue to finish."""
        with self._lock:
            if self._save_error is not None:
                err = self._save_error
                self._save_error = None
                raise err
            snap = self.build_session_snapshot()
        if self.async_save and self._writer_thread is not None and self._writer_thread.is_alive():
            self._save_queue.put(snap)
            self._save_queue.join()
            if self._save_error is not None:
                err = self._save_error
                self._save_error = None
                raise err
        else:
            self.storage.save_session(snap)
            self.save_generation += 1

    def close(self) -> None:
        """Flush final snapshot and cleanly stop background persistence thread."""
        if self._closed:
            return
        self.flush()
        self._closed = True
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._save_queue.put(None)
            self._writer_thread.join(timeout=5.0)
