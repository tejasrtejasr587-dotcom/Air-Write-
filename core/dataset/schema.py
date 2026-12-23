"""Versioned dataset schema definitions, validation, and canonical containers.

Stores derived landmarks, trigger signals, events, sample labels, and hardware
metadata only. Camera frames, images, thumbnails, or video are strictly forbidden.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from airwrite.tracker import Reason

DATASET_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (1, 2)
MIN_FRAME_DT_S: float = 1e-3
MAX_VALID_FPS: float = 240.0

FORBIDDEN_MEDIA_EXTENSIONS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tiff", ".tif",
    ".ico", ".svg", ".avi", ".mp4", ".mov", ".mkv", ".wmv", ".flv", ".webm",
})
ALLOWED_DATASET_EXTENSIONS: frozenset[str] = frozenset({".npz", ".json", ".jsonl"})

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
VALID_REASONS: frozenset[str] = frozenset(r.value for r in Reason)


class SchemaVersionError(ValueError):
    """Raised when dataset metadata or archive carries an unsupported schema version."""


class ConsentRequiredError(PermissionError):
    """Raised when attempting to record dataset sessions without stored writer consent."""

    code = "CONSENT_REQUIRED"


class TriggerType(str, Enum):
    HOLD_SPACE = "HOLD_SPACE"
    TOGGLE_SPACE = "TOGGLE_SPACE"
    PINCH = "PINCH"


class PenStateQuality(str, Enum):
    EXACT = "EXACT"
    DERIVED = "DERIVED"


class PenStateLabel(str, Enum):
    INK = "INK"
    TRANSIT = "TRANSIT"


class LabelType(str, Enum):
    LETTER = "LETTER"
    DIGIT = "DIGIT"
    PUNCT = "PUNCT"
    WORD = "WORD"
    SENTENCE = "SENTENCE"
    TRANSIT = "TRANSIT"
    FREE = "FREE"


class EventType(str, Enum):
    KEY_DOWN = "KEY_DOWN"
    KEY_UP = "KEY_UP"
    PROMPT_START = "PROMPT_START"
    PROMPT_END = "PROMPT_END"
    REDO = "REDO"
    DISCARD = "DISCARD"
    BLOCK_START = "BLOCK_START"
    REST_START = "REST_START"
    REST_END = "REST_END"
    ANCHOR_START = "ANCHOR_START"
    ANCHOR_END = "ANCHOR_END"


class DataOrigin(str, Enum):
    REAL = "REAL"
    SYNTHETIC = "SYNTHETIC"


def assert_allowed_dataset_path(path: str | Path) -> Path:
    """Enforce dataset privacy/security file-type allowlist before any disk write."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in FORBIDDEN_MEDIA_EXTENSIONS:
        raise ValueError(
            f"PRIVACY_VIOLATION: Refusing to write image/video file inside dataset: {p.name}"
        )
    if suffix not in ALLOWED_DATASET_EXTENSIONS:
        raise ValueError(
            f"INVALID_FILE_TYPE: Only {sorted(ALLOWED_DATASET_EXTENSIONS)} allowed in dataset, got {suffix!r}"
        )
    return p


def assert_valid_schema_version(obj: dict[str, Any], context: str = "dataset") -> int:
    ver = obj.get("schema_version")
    if isinstance(ver, bool) or not isinstance(ver, int):
        raise SchemaVersionError(f"{context} missing integer schema_version: {ver!r}")
    if ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise SchemaVersionError(
            f"Unsupported {context} schema_version {ver}; supported versions are {SUPPORTED_SCHEMA_VERSIONS}"
        )
    return ver


def validate_safe_id(value: str, field_name: str = "id") -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {field_name} {value!r}: must match {SAFE_ID_RE.pattern} (no paths or spaces)"
        )
    return value


def ensure_finite_tree(value: Any, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
    elif isinstance(value, dict):
        for k, v in value.items():
            ensure_finite_tree(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            ensure_finite_tree(v, f"{path}[{i}]")


@dataclass(frozen=True)
class CameraFingerprint:
    device_name: str
    actual_width: int
    actual_height: int
    actual_fps: float
    camera_id: int = 0
    device_id: str = ""
    instance_key: str = ""
    backend: str = ""
    mode: str = "HAND"
    is_virtual: bool = False

    def validate(self) -> "CameraFingerprint":
        if not isinstance(self.device_name, str) or not self.device_name.strip():
            raise ValueError("camera_fingerprint.device_name must be non-empty")
        if not isinstance(self.actual_width, int) or self.actual_width <= 0:
            raise ValueError("camera_fingerprint.actual_width must be > 0")
        if not isinstance(self.actual_height, int) or self.actual_height <= 0:
            raise ValueError("camera_fingerprint.actual_height must be > 0")
        if not isinstance(self.actual_fps, (int, float)) or not math.isfinite(self.actual_fps) or self.actual_fps < 0:
            raise ValueError("camera_fingerprint.actual_fps must be finite and >= 0")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraFingerprint":
        if not isinstance(data, dict):
            raise ValueError("camera_fingerprint must be a dict")
        return cls(
            device_name=str(data.get("device_name") or data.get("camera_name") or "Unknown Camera"),
            actual_width=int(data.get("actual_width", data.get("width", 0))),
            actual_height=int(data.get("actual_height", data.get("height", 0))),
            actual_fps=float(data.get("actual_fps", data.get("fps", 0.0))),
            camera_id=int(data.get("camera_id", 0)),
            device_id=str(data.get("device_id", "")),
            instance_key=str(data.get("instance_key", "")),
            backend=str(data.get("backend", "")),
            mode=str(data.get("mode", "HAND")),
            is_virtual=bool(data.get("is_virtual", False)),
        ).validate()


@dataclass(frozen=True)
class ConsentMetadata:
    version: str
    timestamp: float
    writer_id: str | None = None

    def validate(self) -> "ConsentMetadata":
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("consent.version must be non-empty")
        if not isinstance(self.timestamp, (int, float)) or not math.isfinite(self.timestamp) or self.timestamp <= 0:
            raise ValueError("consent.timestamp must be a positive finite timestamp")
        if self.writer_id is not None:
            validate_safe_id(self.writer_id, "consent.writer_id")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out = {"version": self.version, "timestamp": float(self.timestamp)}
        if self.writer_id is not None:
            out["writer_id"] = self.writer_id
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsentMetadata":
        if not isinstance(data, dict):
            raise ValueError("consent metadata must be a dict")
        return cls(
            version=str(data.get("version", "")),
            timestamp=float(data.get("timestamp", 0.0)),
            writer_id=data.get("writer_id"),
        ).validate()


@dataclass(frozen=True)
class BlockMetadata:
    block_id: int
    speed_tag: str = "normal"
    size_tag: str = "normal"
    distance_tag: str = "normal"
    lighting_tag: str = "normal"
    start_t: float = 0.0
    end_t: float = 0.0
    start_frame: int = 0
    end_frame: int = 0

    def validate(self) -> "BlockMetadata":
        if isinstance(self.block_id, bool) or not isinstance(self.block_id, int) or self.block_id < 0:
            raise ValueError("block_id must be a non-negative integer")
        if self.speed_tag not in ("slow", "normal", "fast", "mixed"):
            raise ValueError(f"Invalid speed_tag: {self.speed_tag!r}")
        if self.size_tag not in ("small", "normal", "large", "mixed"):
            raise ValueError(f"Invalid size_tag: {self.size_tag!r}")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("Invalid block frame range")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BlockMetadata":
        return cls(
            block_id=int(data["block_id"]),
            speed_tag=str(data.get("speed_tag", "normal")),
            size_tag=str(data.get("size_tag", "normal")),
            distance_tag=str(data.get("distance_tag", "normal")),
            lighting_tag=str(data.get("lighting_tag", "normal")),
            start_t=float(data.get("start_t", 0.0)),
            end_t=float(data.get("end_t", 0.0)),
            start_frame=int(data.get("start_frame", 0)),
            end_frame=int(data.get("end_frame", 0)),
        ).validate()


@dataclass(frozen=True)
class DatasetEvent:
    t: float
    event_type: str
    frame_idx: int | None = None
    block_id: int | None = None
    sample_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def validate(self, num_frames: int | None = None) -> "DatasetEvent":
        if not isinstance(self.t, (int, float)) or not math.isfinite(self.t):
            raise ValueError("Event timestamp t must be finite")
        allowed_events = {e.value for e in EventType}
        if self.event_type not in allowed_events:
            raise ValueError(f"Unsupported event_type {self.event_type!r}; allowed: {sorted(allowed_events)}")
        if self.frame_idx is not None:
            if isinstance(self.frame_idx, bool) or not isinstance(self.frame_idx, int) or self.frame_idx < 0:
                raise ValueError(f"Invalid event frame_idx: {self.frame_idx!r}")
            if num_frames is not None and self.frame_idx > num_frames:
                raise ValueError(f"Event frame_idx {self.frame_idx} exceeds num_frames {num_frames}")
        ensure_finite_tree(self.payload, "event.payload")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "t": float(self.t),
            "event_type": self.event_type,
            "frame_idx": self.frame_idx,
            "block_id": self.block_id,
            "sample_id": self.sample_id,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetEvent":
        return cls(
            t=float(data["t"]),
            event_type=str(data["event_type"]),
            frame_idx=int(data["frame_idx"]) if data.get("frame_idx") is not None else None,
            block_id=int(data["block_id"]) if data.get("block_id") is not None else None,
            sample_id=str(data["sample_id"]) if data.get("sample_id") is not None else None,
            payload=dict(data.get("payload") or {}),
        ).validate()


@dataclass(frozen=True)
class DatasetSample:
    sample_id: str
    target_text: str
    label_type: str
    confirmed: bool
    start_frame: int
    end_frame: int
    block_id: int = 0
    prompt_id: str = ""
    letter_boundaries: list[dict[str, Any]] | None = None
    ink_transit_labels: list[str] | None = None
    fps_flag: bool = False
    visibility_flag: bool = False
    discarded: bool = False
    measured_fps: float | None = None
    visible_hand_pct: float | None = None
    data_origin: str = DataOrigin.REAL.value
    label_revisions: list[dict[str, Any]] = field(default_factory=list)
    guide_mode: str = "none"
    condition_tags: dict[str, Any] = field(default_factory=dict)
    attempt_index: int = 1
    tracking_mode: str = "LOCKED_HAND"
    finger: str = "index"
    strokes_2d: list[dict[str, Any]] | None = None
    raw_strokes: list[list[list[float]]] | None = None
    cleaned_strokes: list[list[list[float]]] | None = None
    removed_segments: list[dict[str, Any]] | None = None
    verified_text: str | None = None

    def validate(self, num_frames: int | None = None) -> "DatasetSample":
        validate_safe_id(self.sample_id, "sample_id")
        if not isinstance(self.target_text, str):
            raise ValueError("target_text must be a string")
        allowed_labels = {t.value for t in LabelType}
        if self.label_type not in allowed_labels:
            raise ValueError(f"Unsupported label_type {self.label_type!r}; allowed: {sorted(allowed_labels)}")
        if not isinstance(self.confirmed, bool) or not isinstance(self.fps_flag, bool):
            raise ValueError("confirmed and fps_flag must be bools")
        if int(self.attempt_index) < 1:
            raise ValueError("attempt_index must be >= 1")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError(f"Invalid sample frame bounds [{self.start_frame}, {self.end_frame})")
        if num_frames is not None and self.end_frame > num_frames:
            raise ValueError(f"Sample end_frame {self.end_frame} exceeds session frame count {num_frames}")
        if self.ink_transit_labels is not None:
            valid_states = {p.value for p in PenStateLabel}
            if not all(lbl in valid_states for lbl in self.ink_transit_labels):
                raise ValueError("ink_transit_labels must contain only 'INK' or 'TRANSIT'")
        if self.data_origin not in (DataOrigin.REAL.value, DataOrigin.SYNTHETIC.value):
            raise ValueError(f"Invalid sample data_origin: {self.data_origin!r}")
        ensure_finite_tree(self.letter_boundaries, "sample.letter_boundaries")
        ensure_finite_tree(self.label_revisions, "sample.label_revisions")
        ensure_finite_tree(self.condition_tags, "sample.condition_tags")
        ensure_finite_tree(self.strokes_2d, "sample.strokes_2d")
        ensure_finite_tree(self.raw_strokes, "sample.raw_strokes")
        ensure_finite_tree(self.cleaned_strokes, "sample.cleaned_strokes")
        ensure_finite_tree(self.removed_segments, "sample.removed_segments")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out = {
            "sample_id": self.sample_id,
            "target_text": self.target_text,
            "label_type": self.label_type,
            "confirmed": bool(self.confirmed),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "block_id": int(self.block_id),
            "prompt_id": self.prompt_id,
            "letter_boundaries": self.letter_boundaries,
            "ink_transit_labels": self.ink_transit_labels,
            "fps_flag": bool(self.fps_flag),
            "visibility_flag": bool(self.visibility_flag),
            "discarded": bool(self.discarded),
            "measured_fps": float(self.measured_fps) if self.measured_fps is not None else None,
            "visible_hand_pct": float(self.visible_hand_pct) if self.visible_hand_pct is not None else None,
            "data_origin": self.data_origin,
            "label_revisions": list(self.label_revisions),
            "guide_mode": self.guide_mode,
            "condition_tags": dict(self.condition_tags),
            "attempt_index": int(self.attempt_index),
            "tracking_mode": str(self.tracking_mode),
            "finger": str(self.finger),
        }
        if self.strokes_2d is not None:
            out["strokes_2d"] = self.strokes_2d
        if self.raw_strokes is not None:
            out["raw_strokes"] = self.raw_strokes
        if self.cleaned_strokes is not None:
            out["cleaned_strokes"] = self.cleaned_strokes
        if self.removed_segments is not None:
            out["removed_segments"] = self.removed_segments
        if self.verified_text is not None:
            out["verified_text"] = str(self.verified_text)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetSample":
        return cls(
            sample_id=str(data["sample_id"]),
            target_text=str(data["target_text"]),
            label_type=str(data["label_type"]),
            confirmed=bool(data["confirmed"]),
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            block_id=int(data.get("block_id", 0)),
            prompt_id=str(data.get("prompt_id", "")),
            letter_boundaries=data.get("letter_boundaries"),
            ink_transit_labels=data.get("ink_transit_labels"),
            fps_flag=bool(data.get("fps_flag", False)),
            visibility_flag=bool(data.get("visibility_flag", False)),
            discarded=bool(data.get("discarded", False)),
            measured_fps=float(data["measured_fps"]) if data.get("measured_fps") is not None else None,
            visible_hand_pct=float(data["visible_hand_pct"]) if data.get("visible_hand_pct") is not None else None,
            data_origin=str(data.get("data_origin", DataOrigin.REAL.value)),
            label_revisions=list(data.get("label_revisions", [])),
            guide_mode=str(data.get("guide_mode", "none")),
            condition_tags=dict(data.get("condition_tags") or {}),
            attempt_index=int(data.get("attempt_index", 1)),
            tracking_mode=str(data.get("tracking_mode", "LOCKED_HAND")),
            finger=str(data.get("finger", "index")),
            strokes_2d=data.get("strokes_2d"),
            raw_strokes=data.get("raw_strokes"),
            cleaned_strokes=data.get("cleaned_strokes"),
            removed_segments=data.get("removed_segments"),
            verified_text=str(data["verified_text"]) if data.get("verified_text") is not None else None,
        ).validate()


@dataclass(frozen=True)
class CalibrationAnchorSegment:
    anchor_id: str
    start_frame: int
    end_frame: int
    hold_start_frame: int = 0
    hold_end_frame: int = 0
    corner_frames: list[int] = field(default_factory=list)

    def validate(self, num_frames: int | None = None) -> "CalibrationAnchorSegment":
        validate_safe_id(self.anchor_id, "anchor_id")
        if self.start_frame < 0 or self.end_frame < self.start_frame:
            raise ValueError("Invalid calibration anchor frame range")
        if num_frames is not None and self.end_frame > num_frames:
            raise ValueError("Calibration anchor frame range exceeds session frames")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationAnchorSegment":
        return cls(
            anchor_id=str(data["anchor_id"]),
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            hold_start_frame=int(data.get("hold_start_frame", 0)),
            hold_end_frame=int(data.get("hold_end_frame", 0)),
            corner_frames=[int(x) for x in data.get("corner_frames", [])],
        ).validate()


@dataclass(frozen=True)
class DatasetSessionMetadata:
    writer_id: str
    session_id: str
    protocol_id: str
    hand: str
    mirror_state: bool
    trigger_type: str
    pen_state_quality: str
    camera_fingerprint: CameraFingerprint
    software_version: str
    config_hash: str
    consent: ConsentMetadata
    calibration_anchor_id: str | None = None
    distance_tag: str = "normal"
    lighting_tag: str = "normal"
    blocks: list[BlockMetadata] = field(default_factory=list)
    data_origin: str = DataOrigin.REAL.value
    has_world_landmarks: bool = False
    has_cap: bool = False
    filter_config: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    # Compatibility default keeps manual float32/float64 DatasetSession construction exact;
    # DatasetRecorder and compact v2 pipelines write DATASET_SCHEMA_VERSION (2).
    schema_version: int = 1

    def validate(self) -> "DatasetSessionMetadata":
        if isinstance(self.schema_version, bool) or self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise SchemaVersionError(
                f"Unsupported session schema_version {self.schema_version!r} "
                f"(supported {SUPPORTED_SCHEMA_VERSIONS})"
            )
        validate_safe_id(self.writer_id, "writer_id")
        validate_safe_id(self.session_id, "session_id")
        if not isinstance(self.protocol_id, str) or not self.protocol_id.strip():
            raise ValueError("protocol_id must be non-empty")
        if self.hand not in ("Left", "Right", "Auto"):
            raise ValueError(f"hand must be 'Left', 'Right', or 'Auto', got {self.hand!r}")
        if not isinstance(self.mirror_state, bool):
            raise ValueError("mirror_state must be bool")
        if self.trigger_type not in (
            TriggerType.HOLD_SPACE.value,
            TriggerType.TOGGLE_SPACE.value,
            TriggerType.PINCH.value,
        ):
            raise ValueError(f"Invalid trigger_type: {self.trigger_type!r}")
        expected_quality = (
            PenStateQuality.DERIVED.value
            if self.trigger_type == TriggerType.PINCH.value
            else PenStateQuality.EXACT.value
        )
        if self.pen_state_quality not in (PenStateQuality.EXACT.value, PenStateQuality.DERIVED.value):
            raise ValueError(f"Invalid pen_state_quality: {self.pen_state_quality!r}")
        if self.pen_state_quality != expected_quality:
            raise ValueError(
                f"trigger_type={self.trigger_type} requires pen_state_quality={expected_quality}, "
                f"got {self.pen_state_quality}"
            )
        if self.data_origin not in (DataOrigin.REAL.value, DataOrigin.SYNTHETIC.value):
            raise ValueError(f"Invalid data_origin: {self.data_origin!r}")
        self.camera_fingerprint.validate()
        self.consent.validate()
        if not isinstance(self.software_version, str) or not self.software_version.strip():
            raise ValueError("software_version must be non-empty")
        if not isinstance(self.config_hash, str) or len(self.config_hash) < 16:
            raise ValueError("config_hash must be a valid hash hex string")
        if self.calibration_anchor_id is not None:
            validate_safe_id(self.calibration_anchor_id, "calibration_anchor_id")
        for b in self.blocks:
            b.validate()
        ensure_finite_tree(self.filter_config, "metadata.filter_config")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "writer_id": self.writer_id,
            "session_id": self.session_id,
            "protocol_id": self.protocol_id,
            "hand": self.hand,
            "mirror_state": bool(self.mirror_state),
            "trigger_type": self.trigger_type,
            "pen_state_quality": self.pen_state_quality,
            "distance_tag": self.distance_tag,
            "lighting_tag": self.lighting_tag,
            "blocks": [b.to_dict() for b in self.blocks],
            "camera_fingerprint": self.camera_fingerprint.to_dict(),
            "software_version": self.software_version,
            "config_hash": self.config_hash,
            "consent": self.consent.to_dict(),
            "calibration_anchor_id": self.calibration_anchor_id,
            "data_origin": self.data_origin,
            "has_world_landmarks": bool(self.has_world_landmarks),
            "has_cap": bool(self.has_cap),
            "filter_config": dict(self.filter_config),
            "created_at": float(self.created_at),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetSessionMetadata":
        assert_valid_schema_version(data, "session metadata")
        return cls(
            schema_version=int(data["schema_version"]),
            writer_id=str(data["writer_id"]),
            session_id=str(data["session_id"]),
            protocol_id=str(data["protocol_id"]),
            hand=str(data["hand"]),
            mirror_state=bool(data["mirror_state"]),
            trigger_type=str(data["trigger_type"]),
            pen_state_quality=str(data["pen_state_quality"]),
            distance_tag=str(data.get("distance_tag", "normal")),
            lighting_tag=str(data.get("lighting_tag", "normal")),
            blocks=[BlockMetadata.from_dict(b) for b in data.get("blocks", [])],
            camera_fingerprint=CameraFingerprint.from_dict(data["camera_fingerprint"]),
            software_version=str(data["software_version"]),
            config_hash=str(data["config_hash"]),
            consent=ConsentMetadata.from_dict(data["consent"]),
            calibration_anchor_id=data.get("calibration_anchor_id"),
            data_origin=str(data.get("data_origin", DataOrigin.REAL.value)),
            has_world_landmarks=bool(data.get("has_world_landmarks", False)),
            has_cap=bool(data.get("has_cap", False)),
            filter_config=dict(data.get("filter_config") or {}),
            created_at=float(data.get("created_at", 0.0)),
        ).validate()


@dataclass
class DatasetSession:
    """In-memory representation of one recorded session (per-frame arrays + manifest)."""

    metadata: DatasetSessionMetadata
    t: np.ndarray
    frame_age_ms: np.ndarray
    measured_fps: np.ndarray
    seconds_since_rest: np.ndarray
    landmarks_raw: np.ndarray
    handedness: np.ndarray
    confidence: np.ndarray
    tracking_valid: np.ndarray
    invalid_reason: np.ndarray
    trigger_signal: np.ndarray
    pen_state: np.ndarray
    events: list[DatasetEvent] = field(default_factory=list)
    samples: list[DatasetSample] = field(default_factory=list)
    calibration_anchor: CalibrationAnchorSegment | None = None
    world_landmarks: np.ndarray | None = None
    cap_xy: np.ndarray | None = None
    cap_conf: np.ndarray | None = None
    tracking_mode_frame: np.ndarray | None = None
    tracking_source: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(self.t.shape[0])

    def normalize_and_validate(self) -> "DatasetSession":
        """Coerce canonical dtypes, verify array shapes/enums, and validate manifest metadata."""
        self.t = np.asarray(self.t, dtype=np.float64)
        n = int(self.t.shape[0]) if self.t.ndim == 1 else -1
        if n < 0:
            raise ValueError(f"t must be 1D float64 array, got shape {self.t.shape}")
        if n > 0 and not np.isfinite(self.t).all():
            raise ValueError("t must contain only finite timestamps")
        if n > 1 and np.any(np.diff(self.t) < 0):
            raise ValueError("t timestamps must be monotonically non-decreasing")

        def _vec(arr, dtype, name):
            a = np.asarray(arr, dtype=dtype)
            if a.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {a.shape}")
            return a

        self.frame_age_ms = _vec(self.frame_age_ms, np.float32, "frame_age_ms")
        self.measured_fps = _vec(self.measured_fps, np.float32, "measured_fps")
        self.seconds_since_rest = _vec(self.seconds_since_rest, np.float32, "seconds_since_rest")
        self.confidence = _vec(self.confidence, np.float32, "confidence")
        self.tracking_valid = _vec(self.tracking_valid, np.bool_, "tracking_valid")
        self.trigger_signal = _vec(self.trigger_signal, np.float32, "trigger_signal")

        lm = np.asarray(self.landmarks_raw, dtype=np.float32)
        if lm.shape != (n, 21, 3):
            raise ValueError(f"landmarks_raw must have shape ({n}, 21, 3), got {lm.shape}")
        self.landmarks_raw = lm

        if self.world_landmarks is not None:
            wl = np.asarray(self.world_landmarks, dtype=np.float32)
            if wl.shape != (n, 21, 3):
                raise ValueError(f"world_landmarks must have shape ({n}, 21, 3), got {wl.shape}")
            self.world_landmarks = wl

        if (self.cap_xy is None) != (self.cap_conf is None):
            raise ValueError("cap_xy and cap_conf must both be present or both omitted")
        if self.cap_xy is not None:
            cxy = np.asarray(self.cap_xy, dtype=np.float32)
            cconf = np.asarray(self.cap_conf, dtype=np.float32)
            if cxy.shape != (n, 2) or cconf.shape != (n,):
                raise ValueError("cap_xy must be (T,2) and cap_conf must be (T,)")
            self.cap_xy = cxy
            self.cap_conf = cconf

        handed_strs = [str(x) for x in self.handedness]
        if len(handed_strs) != n:
            raise ValueError(f"handedness length {len(handed_strs)} != {n}")
        for h in handed_strs:
            if h not in ("", "Left", "Right"):
                raise ValueError(f"Invalid handedness value: {h!r}")
        self.handedness = np.asarray(handed_strs, dtype="U8")

        reason_strs = [str(x) for x in self.invalid_reason]
        if len(reason_strs) != n:
            raise ValueError(f"invalid_reason length {len(reason_strs)} != {n}")
        for r in reason_strs:
            if r not in VALID_REASONS:
                raise ValueError(f"Invalid invalid_reason value: {r!r}")
        self.invalid_reason = np.asarray(reason_strs, dtype="U20")

        pen_strs = [str(x) for x in self.pen_state]
        if len(pen_strs) != n:
            raise ValueError(f"pen_state length {len(pen_strs)} != {n}")
        allowed_pen = {p.value for p in PenStateLabel}
        for p in pen_strs:
            if p not in allowed_pen:
                raise ValueError(f"Invalid pen_state value: {p!r} (expected INK or TRANSIT)")
        self.pen_state = np.asarray(pen_strs, dtype="U8")

        if self.tracking_mode_frame is not None:
            tm_strs = [str(x) for x in self.tracking_mode_frame]
            if len(tm_strs) != n:
                raise ValueError(f"tracking_mode_frame length {len(tm_strs)} != {n}")
            self.tracking_mode_frame = np.asarray(tm_strs, dtype="U20")
        if self.tracking_source is not None:
            ts_strs = [str(x) for x in self.tracking_source]
            if len(ts_strs) != n:
                raise ValueError(f"tracking_source length {len(ts_strs)} != {n}")
            self.tracking_source = np.asarray(ts_strs, dtype="U20")

        # Keep metadata consistency flags synchronized
        self.metadata = DatasetSessionMetadata(
            **{
                **self.metadata.__dict__,
                "has_world_landmarks": self.world_landmarks is not None,
                "has_cap": self.cap_xy is not None,
            }
        ).validate()

        for ev in self.events:
            ev.validate(num_frames=n)
        for s in self.samples:
            s.validate(num_frames=n)
        if self.calibration_anchor is not None:
            self.calibration_anchor.validate(num_frames=n)

        return self

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        self.normalize_and_validate()
        if int(self.metadata.schema_version) >= 2:
            from core.dataset.codec import encode_session_v2
            return encode_session_v2(self)
        arrays: dict[str, np.ndarray] = {
            "t": self.t,
            "frame_age_ms": self.frame_age_ms,
            "measured_fps": self.measured_fps,
            "seconds_since_rest": self.seconds_since_rest,
            "landmarks_raw": self.landmarks_raw,
            "handedness": self.handedness,
            "confidence": self.confidence,
            "tracking_valid": self.tracking_valid,
            "invalid_reason": self.invalid_reason,
            "trigger_signal": self.trigger_signal,
            "pen_state": self.pen_state,
        }
        if self.world_landmarks is not None:
            arrays["world_landmarks"] = self.world_landmarks
        if self.cap_xy is not None and self.cap_conf is not None:
            arrays["cap_xy"] = self.cap_xy
            arrays["cap_conf"] = self.cap_conf
        if self.tracking_mode_frame is not None:
            arrays["tracking_mode_frame"] = self.tracking_mode_frame
        if self.tracking_source is not None:
            arrays["tracking_source"] = self.tracking_source
        return arrays

    def to_manifest_dict(self, *, npz_filename: str = "session.npz", npz_sha256: str = "", npz_size: int = 0) -> dict[str, Any]:
        self.normalize_and_validate()
        payload = self.metadata.to_dict()
        payload["num_frames"] = self.num_frames
        payload["npz_file"] = npz_filename
        payload["npz_sha256"] = npz_sha256
        payload["npz_size"] = int(npz_size)
        payload["events"] = [e.to_dict() for e in self.events]
        payload["samples"] = [s.to_dict() for s in self.samples]
        payload["calibration_anchor"] = (
            self.calibration_anchor.to_dict() if self.calibration_anchor is not None else None
        )
        return payload

    @classmethod
    def from_parts(cls, manifest: dict[str, Any], arrays: dict[str, np.ndarray]) -> "DatasetSession":
        if not isinstance(manifest, dict):
            raise ValueError("Session manifest must be a JSON object")
        meta = DatasetSessionMetadata.from_dict(manifest)
        events = [DatasetEvent.from_dict(e) for e in manifest.get("events", [])]
        samples = [DatasetSample.from_dict(s) for s in manifest.get("samples", [])]
        anchor_raw = manifest.get("calibration_anchor")
        anchor = CalibrationAnchorSegment.from_dict(anchor_raw) if anchor_raw else None

        if "v2_codec_version" in arrays or "v2_landmarks_bp" in arrays:
            from core.dataset.codec import decode_session_v2
            dec = decode_session_v2(arrays)
            return cls(
                metadata=meta,
                t=dec["t"],
                frame_age_ms=dec["frame_age_ms"],
                measured_fps=dec["measured_fps"],
                seconds_since_rest=dec["seconds_since_rest"],
                landmarks_raw=dec["landmarks_raw"],
                handedness=dec["handedness"],
                confidence=dec["confidence"],
                tracking_valid=dec["tracking_valid"],
                invalid_reason=dec["invalid_reason"],
                trigger_signal=dec["trigger_signal"],
                pen_state=dec["pen_state"],
                events=events,
                samples=samples,
                calibration_anchor=anchor,
                world_landmarks=dec.get("world_landmarks"),
                cap_xy=dec.get("cap_xy"),
                cap_conf=dec.get("cap_conf"),
                tracking_mode_frame=dec.get("tracking_mode_frame"),
                tracking_source=dec.get("tracking_source"),
            ).normalize_and_validate()

        required = (
            "t", "frame_age_ms", "measured_fps", "seconds_since_rest",
            "landmarks_raw", "handedness", "confidence", "tracking_valid",
            "invalid_reason", "trigger_signal", "pen_state",
        )
        missing = [k for k in required if k not in arrays]
        if missing:
            raise ValueError(f"Session NPZ missing required arrays: {missing}")
        return cls(
            metadata=meta,
            t=arrays["t"],
            frame_age_ms=arrays["frame_age_ms"],
            measured_fps=arrays["measured_fps"],
            seconds_since_rest=arrays["seconds_since_rest"],
            landmarks_raw=arrays["landmarks_raw"],
            handedness=arrays["handedness"],
            confidence=arrays["confidence"],
            tracking_valid=arrays["tracking_valid"],
            invalid_reason=arrays["invalid_reason"],
            trigger_signal=arrays["trigger_signal"],
            pen_state=arrays["pen_state"],
            events=events,
            samples=samples,
            calibration_anchor=anchor,
            world_landmarks=arrays.get("world_landmarks"),
            cap_xy=arrays.get("cap_xy"),
            cap_conf=arrays.get("cap_conf"),
            tracking_mode_frame=arrays.get("tracking_mode_frame"),
            tracking_source=arrays.get("tracking_source"),
        ).normalize_and_validate()
