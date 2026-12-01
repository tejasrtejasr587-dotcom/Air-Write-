"""Single source of defaults for Step 10 dataset collection & evaluation.

ALL timing, threshold, and gate defaults in this file are marked UNVALIDATED
until empirically measured and justified on real recorded sessions. Nothing
else in core/dataset should hard-code these values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from core.dataset.schema import (
    DATASET_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    SchemaVersionError,
    TriggerType,
)


# Fields whose numeric defaults have NOT yet been empirically validated on real sessions.
UNVALIDATED_FIELDS: tuple[str, ...] = (
    "block_length_s",
    "rest_s",
    "min_fps_gate",
    "min_visible_hand_pct",
    "idle_timeout_s",
    "pre_roll_s",
    "pinch_on",
    "pinch_off",
    "anchor_hold_seconds",
    "max_import_bytes",
    "max_import_files",
)


@dataclass
class DatasetConfig:
    """Validated dataset configuration (one config file; nothing hard-coded)."""

    schema_version: int = DATASET_SCHEMA_VERSION
    writers: int = 1  # single active writer default; storage schema supports many
    trigger: str = TriggerType.HOLD_SPACE.value  # HOLD_SPACE (EXACT), TOGGLE_SPACE (EXACT), or PINCH (DERIVED)
    hand: str | None = None  # None -> read from active PersonalProfile
    mirror_state: bool = True  # stored per session
    pinch_pair: tuple[str, str] = ("thumb", "index")
    pinch_on: float = 0.28  # UNVALIDATED default
    pinch_off: float = 0.38  # UNVALIDATED default
    guide_mode: str = "ghost"  # "none" | "baseline" | "ghost"
    stay_on_target: bool = False
    variation_nudge: bool = False

    # UNVALIDATED session pacing & quality gates
    block_length_s: float = 120.0  # UNVALIDATED default
    rest_s: float = 45.0  # UNVALIDATED default (break countdown shown)
    min_fps_gate: float = 15.0  # UNVALIDATED default
    min_visible_hand_pct: float = 90.0  # UNVALIDATED default
    idle_timeout_s: float = 1.5  # UNVALIDATED default
    pre_roll_s: float = 0.5  # UNVALIDATED default (circular RAM pre-roll buffer)
    countdown_enabled: bool = False  # No per-sample 3-2-1 countdown
    pinch_ready_cue: bool = True  # Single ready cue + auto-start when trigger == PINCH
    anchor_hold_seconds: float = 3.0  # UNVALIDATED default (calibration anchor)

    # Storage & privacy
    data_root: str = "data/dataset"
    consent_version: str = "1.0"
    allowed_extensions: tuple[str, ...] = (".npz", ".json", ".jsonl")
    forbidden_media_extensions: tuple[str, ...] = (
        ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tiff",
        ".avi", ".mp4", ".mov", ".mkv", ".wmv", ".flv", ".webm",
    )

    # Archive safety limits (UNVALIDATED)
    max_import_bytes: int = 250 * 1024 * 1024  # UNVALIDATED 250 MB guard
    max_import_files: int = 500  # UNVALIDATED file count guard

    def validate(self) -> "DatasetConfig":
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int) or self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise SchemaVersionError(
                f"Unsupported dataset config schema_version: {self.schema_version!r} "
                f"(supported {SUPPORTED_SCHEMA_VERSIONS})"
            )
        if not isinstance(self.writers, int) or self.writers < 1:
            raise ValueError("writers must be an integer >= 1")
        if self.trigger not in (TriggerType.HOLD_SPACE.value, TriggerType.TOGGLE_SPACE.value, TriggerType.PINCH.value):
            raise ValueError(f"trigger must be 'HOLD_SPACE', 'TOGGLE_SPACE', or 'PINCH', got {self.trigger!r}")
        if self.hand is not None and self.hand not in ("Left", "Right", "Auto"):
            raise ValueError(f"hand must be None, 'Left', 'Right', or 'Auto', got {self.hand!r}")
        if not isinstance(self.mirror_state, bool):
            raise ValueError("mirror_state must be a bool")
        valid_fingers = ("thumb", "index", "middle", "ring", "little")
        if len(self.pinch_pair) != 2 or any(p not in valid_fingers for p in self.pinch_pair) or self.pinch_pair[0] == self.pinch_pair[1]:
            raise ValueError("pinch_pair must name two distinct valid fingers")
        if not (0.0 < float(self.pinch_on) < float(self.pinch_off)):
            raise ValueError("pinch_on must be positive and below pinch_off")
        if self.guide_mode not in ("none", "baseline", "ghost"):
            raise ValueError(f"Invalid guide_mode: {self.guide_mode!r}")
        for key in ("block_length_s", "rest_s", "min_fps_gate", "idle_timeout_s", "anchor_hold_seconds"):
            val = getattr(self, key)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{key} must be a positive finite number")
        if not isinstance(self.pre_roll_s, (int, float)) or not math.isfinite(self.pre_roll_s) or self.pre_roll_s < 0:
            raise ValueError("pre_roll_s must be a non-negative finite number")
        if (not isinstance(self.min_visible_hand_pct, (int, float))
                or not math.isfinite(self.min_visible_hand_pct)
                or not (0.0 < self.min_visible_hand_pct <= 100.0)):
            raise ValueError("min_visible_hand_pct must be in (0, 100]")
        if not isinstance(self.data_root, str) or not self.data_root.strip():
            raise ValueError("data_root must be a non-empty path string")
        if not isinstance(self.consent_version, str) or not self.consent_version.strip():
            raise ValueError("consent_version must be non-empty")
        if not isinstance(self.max_import_bytes, int) or self.max_import_bytes < 1024:
            raise ValueError("max_import_bytes must be >= 1024")
        if not isinstance(self.max_import_files, int) or self.max_import_files < 1:
            raise ValueError("max_import_files must be >= 1")
        return self

    def resolved_data_root(self, project_root: str | Path | None = None) -> Path:
        root_path = Path(self.data_root)
        if root_path.is_absolute():
            return root_path.resolve()
        base = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
        return (base / root_path).resolve()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        data = asdict(self)
        data["allowed_extensions"] = list(self.allowed_extensions)
        data["forbidden_media_extensions"] = list(self.forbidden_media_extensions)
        data["pinch_pair"] = list(self.pinch_pair)
        data["unvalidated_fields"] = list(UNVALIDATED_FIELDS)
        return data

    def config_hash(self) -> str:
        payload = self.to_dict()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfig":
        if not isinstance(data, dict):
            raise ValueError("Dataset config JSON must be an object")
        ver = data.get("schema_version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver not in SUPPORTED_SCHEMA_VERSIONS:
            raise SchemaVersionError(
                f"Unsupported dataset config schema_version: {ver!r} (supported {SUPPORTED_SCHEMA_VERSIONS})"
            )
        filtered = dict(data)
        filtered.pop("unvalidated_fields", None)
        for key in ("allowed_extensions", "forbidden_media_extensions", "pinch_pair"):
            if key in filtered and isinstance(filtered[key], list):
                filtered[key] = tuple(str(x) for x in filtered[key])
        known_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(filtered.keys()) - known_fields)
        if unknown:
            raise ValueError(f"Unknown dataset config field(s): {unknown}")
        return cls(**filtered).validate()

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "DatasetConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def load_dataset_config(path: str | Path | None = None) -> DatasetConfig:
    """Load DatasetConfig from path if provided and present, else validated defaults."""
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Dataset config file not found: {cfg_path}")
        return DatasetConfig.load(cfg_path)
    return DatasetConfig().validate()
