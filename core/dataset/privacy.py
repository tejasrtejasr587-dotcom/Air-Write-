"""Privacy controls, pseudonymous writer IDs, and versioned consent records."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from typing import Any
from uuid import uuid4

from core.dataset.schema import (
    DATASET_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    assert_valid_schema_version,
    validate_safe_id,
)

CONSENT_TEXTS: dict[str, str] = {
    "1.0": (
        "AirWrite Local Dataset Consent (v1.0): "
        "When you opt in to dataset collection, AirWrite stores ONLY derived 21-point hand "
        "landmarks, trigger signals, event timestamps, prompt labels, and non-identifying device "
        "metadata inside your configured local dataset folder. No camera frames, photos, thumbnails, "
        "or video are ever saved. Your writer ID is pseudonymous (never your name). Nothing is "
        "uploaded or leaves this computer. You may delete all of your recorded dataset files at "
        "any time using 'Delete my data'."
    ),
}

ALLOWED_HANDEDNESS_REPORT = ("", "Left", "Right", "Ambidextrous")
ALLOWED_AGE_BRACKETS = ("", "18-24", "25-34", "35-44", "45-54", "55+", "prefer_not_to_say")


def get_consent_text(version: str = "1.0") -> str:
    if version not in CONSENT_TEXTS:
        raise ValueError(f"Unknown consent version: {version!r}")
    return CONSENT_TEXTS[version]


def new_pseudonymous_writer_id(seed_token: str | None = None) -> str:
    """Create a pseudonymous writer identifier (never containing PII/profile name)."""
    if seed_token is not None:
        digest = hashlib.sha256(seed_token.encode("utf-8")).hexdigest()[:16]
        return f"w_{digest}"
    return f"w_{uuid4().hex[:16]}"


@dataclass(frozen=True)
class SelfReportedFields:
    """Optional non-PII self-reported writer metadata."""

    handedness_self_report: str = ""
    age_bracket: str = ""
    motor_notes: str = ""
    experience_note: str = ""

    def validate(self) -> "SelfReportedFields":
        if self.handedness_self_report not in ALLOWED_HANDEDNESS_REPORT:
            raise ValueError(f"Invalid self-reported handedness: {self.handedness_self_report!r}")
        if self.age_bracket not in ALLOWED_AGE_BRACKETS:
            raise ValueError(f"Invalid self-reported age_bracket: {self.age_bracket!r}")
        for attr in ("motor_notes", "experience_note"):
            val = getattr(self, attr)
            if not isinstance(val, str) or len(val) > 200:
                raise ValueError(f"{attr} must be a string <= 200 chars")
            if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in val):
                raise ValueError(f"{attr} contains invalid control characters")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SelfReportedFields":
        if not data:
            return cls()
        if not isinstance(data, dict):
            raise ValueError("self_reported must be a dict")
        return cls(
            handedness_self_report=str(data.get("handedness_self_report", "")),
            age_bracket=str(data.get("age_bracket", "")),
            motor_notes=str(data.get("motor_notes", "")),
            experience_note=str(data.get("experience_note", "")),
        ).validate()


@dataclass(frozen=True)
class ConsentRecord:
    """Stored writer consent record inside data_root/writers/<writer_id>/consent.json."""

    writer_id: str
    consent_version: str
    consent_text: str
    accepted: bool
    timestamp: float
    self_reported: SelfReportedFields = field(default_factory=SelfReportedFields)
    revoked: bool = False
    schema_version: int = DATASET_SCHEMA_VERSION

    def validate(self) -> "ConsentRecord":
        if isinstance(self.schema_version, bool) or self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported consent schema_version: {self.schema_version!r}")
        validate_safe_id(self.writer_id, "writer_id")
        if not isinstance(self.consent_version, str) or not self.consent_version.strip():
            raise ValueError("consent_version must be non-empty")
        if not isinstance(self.consent_text, str) or not self.consent_text.strip():
            raise ValueError("consent_text must be non-empty")
        if not isinstance(self.accepted, bool) or not isinstance(self.revoked, bool):
            raise ValueError("accepted and revoked must be booleans")
        if not isinstance(self.timestamp, (int, float)) or not math.isfinite(self.timestamp) or self.timestamp <= 0:
            raise ValueError("consent timestamp must be a positive finite number")
        self.self_reported.validate()
        return self

    def is_active(self) -> bool:
        return bool(self.accepted and not self.revoked)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "writer_id": self.writer_id,
            "consent_version": self.consent_version,
            "consent_text": self.consent_text,
            "accepted": bool(self.accepted),
            "revoked": bool(self.revoked),
            "timestamp": float(self.timestamp),
            "self_reported": self.self_reported.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConsentRecord":
        if not isinstance(data, dict):
            raise ValueError("consent record must be a JSON object")
        assert_valid_schema_version(data, "consent record")
        return cls(
            schema_version=int(data["schema_version"]),
            writer_id=str(data["writer_id"]),
            consent_version=str(data["consent_version"]),
            consent_text=str(data["consent_text"]),
            accepted=bool(data["accepted"]),
            revoked=bool(data.get("revoked", False)),
            timestamp=float(data["timestamp"]),
            self_reported=SelfReportedFields.from_dict(data.get("self_reported")),
        ).validate()
