"""Step 10 dataset schema, privacy/consent controls, storage, and replay."""
from __future__ import annotations

from core.dataset.card import compute_dataset_card, format_dataset_card
from core.dataset.config import DatasetConfig, UNVALIDATED_FIELDS, load_dataset_config
from core.dataset.privacy import (
    CONSENT_TEXTS,
    ConsentRecord,
    SelfReportedFields,
    get_consent_text,
    new_pseudonymous_writer_id,
)
from core.dataset.replay import (
    ReplayResult,
    config_from_session,
    derive_pen_state_with_controller,
    replay_filtered,
)
from core.dataset.schema import (
    ALLOWED_DATASET_EXTENSIONS,
    BlockMetadata,
    CalibrationAnchorSegment,
    CameraFingerprint,
    ConsentMetadata,
    ConsentRequiredError,
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    DatasetEvent,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    EventType,
    FORBIDDEN_MEDIA_EXTENSIONS,
    LabelType,
    PenStateLabel,
    PenStateQuality,
    SchemaVersionError,
    TriggerType,
    assert_allowed_dataset_path,
)
from core.dataset.storage import DatasetStorage

__all__ = [
    "ALLOWED_DATASET_EXTENSIONS",
    "BlockMetadata",
    "CONSENT_TEXTS",
    "CalibrationAnchorSegment",
    "CameraFingerprint",
    "ConsentMetadata",
    "ConsentRecord",
    "ConsentRequiredError",
    "DATASET_SCHEMA_VERSION",
    "DataOrigin",
    "DatasetConfig",
    "DatasetEvent",
    "DatasetSample",
    "DatasetSession",
    "DatasetSessionMetadata",
    "DatasetStorage",
    "EventType",
    "FORBIDDEN_MEDIA_EXTENSIONS",
    "LabelType",
    "PenStateLabel",
    "PenStateQuality",
    "ReplayResult",
    "SchemaVersionError",
    "SelfReportedFields",
    "TriggerType",
    "UNVALIDATED_FIELDS",
    "assert_allowed_dataset_path",
    "compute_dataset_card",
    "config_from_session",
    "derive_pen_state_with_controller",
    "format_dataset_card",
    "get_consent_text",
    "load_dataset_config",
    "new_pseudonymous_writer_id",
    "replay_filtered",
]
