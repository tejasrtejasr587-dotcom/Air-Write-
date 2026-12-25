"""Disk storage, integrity verification, consent gating, deletion, and archive import/export.

Privacy & Safety Invariants:
- All raw data stays inside one configurable `data_root`.
- No frames, images, thumbnails, or video extensions are ever written or imported.
- Writer consent is strictly verified before saving any session.
- Per-writer delete removes every file and index/manifest trace of that writer.
- Every file in an exported/imported archive carries a SHA-256 digest and byte size.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from typing import Any
from uuid import uuid4
import zipfile

import numpy as np

from core.dataset.codec import extract_npz_summary
from core.dataset.config import DatasetConfig, load_dataset_config
from core.dataset.privacy import ConsentRecord, SelfReportedFields, get_consent_text
from core.dataset.schema import (
    ALLOWED_DATASET_EXTENSIONS,
    ConsentRequiredError,
    DATASET_SCHEMA_VERSION,
    DatasetSession,
    FORBIDDEN_MEDIA_EXTENSIONS,
    SchemaVersionError,
    assert_allowed_dataset_path,
    assert_valid_schema_version,
    validate_safe_id,
)

ARCHIVE_FORMAT_ID = "airwrite_dataset_archive"
ARCHIVE_MANIFEST_NAME = "archive_manifest.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 8, delay_s: float = 0.02) -> None:
    """Atomic replace with short retry backoff for Windows Defender / indexer file locks."""
    for idx in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if idx == attempts - 1:
                raise
            time.sleep(delay_s)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    assert_allowed_dataset_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex}{path.suffix}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        _replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> bytes:
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)
    return encoded


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> tuple[str, int]:
    assert_allowed_dataset_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex}.npz.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        digest, size = _sha256_file(tmp)
        _replace_with_retry(tmp, path)
        return digest, size
    finally:
        tmp.unlink(missing_ok=True)


def _safe_rel_zip_path(member_name: str) -> PurePosixPath:
    if not isinstance(member_name, str) or not member_name:
        raise ValueError("Archive contains empty entry path")
    if "\x00" in member_name or any(ord(c) < 32 for c in member_name):
        raise ValueError(f"Archive entry contains control characters: {member_name!r}")
    if "\\" in member_name or member_name.startswith("/"):
        raise ValueError(f"Archive contains unsafe path: {member_name!r}")
    # Check Windows drive letter pattern like C:...
    if len(member_name) >= 2 and member_name[1] == ":":
        raise ValueError(f"Archive contains absolute drive path: {member_name!r}")
    pure = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise ValueError(f"Archive contains path traversal: {member_name!r}")
    return pure


class DatasetStorage:
    """Manages consented air-writing dataset persistence under one configurable root."""

    def __init__(self, data_root: str | Path | None = None, config: DatasetConfig | None = None):
        self.config = config.validate() if config is not None else load_dataset_config()
        if data_root is not None:
            self.root = Path(data_root).resolve()
        else:
            self.root = self.config.resolved_data_root()
        self.writers_dir = self.root / "writers"
        self.manifest_path = self.root / "manifest.json"
        self.index_path = self.root / "index.jsonl"
        self._meta_lock = threading.Lock()
        self._cached_index_rows: list[dict[str, Any]] | None = None
        self._cached_index_sig: tuple[int, int] | None = None
        self._root_manifest_cache: dict[str, Any] | None = None

    def _writer_dir(self, writer_id: str) -> Path:
        wid = validate_safe_id(writer_id, "writer_id")
        target = (self.writers_dir / wid).resolve()
        if target.parent != self.writers_dir.resolve():
            raise ValueError("writer_id escapes dataset root")
        return target

    def _session_dir(self, writer_id: str, session_id: str) -> Path:
        wdir = self._writer_dir(writer_id)
        sid = validate_safe_id(session_id, "session_id")
        target = (wdir / "sessions" / sid).resolve()
        if target.parent != (wdir / "sessions").resolve():
            raise ValueError("session_id escapes writer folder")
        return target

    def consent_path(self, writer_id: str) -> Path:
        return self._writer_dir(writer_id) / "consent.json"

    # -- Consent management ----------------------------------------------------
    def save_consent(
        self,
        writer_id: str,
        *,
        accepted: bool = True,
        consent_version: str | None = None,
        timestamp: float | None = None,
        self_reported: SelfReportedFields | dict[str, Any] | None = None,
        revoked: bool = False,
    ) -> ConsentRecord:
        ver = consent_version or self.config.consent_version
        text = get_consent_text(ver)
        sr = (
            self_reported
            if isinstance(self_reported, SelfReportedFields)
            else SelfReportedFields.from_dict(self_reported)
        )
        record = ConsentRecord(
            writer_id=writer_id,
            consent_version=ver,
            consent_text=text,
            accepted=bool(accepted),
            revoked=bool(revoked),
            timestamp=float(timestamp if timestamp is not None else time.time()),
            self_reported=sr,
        ).validate()
        consent_bytes = _atomic_write_json(self.consent_path(writer_id), record.to_dict())
        self._upsert_root_consent(writer_id, record, consent_bytes)
        return record

    def load_consent(self, writer_id: str) -> ConsentRecord | None:
        path = self.consent_path(writer_id)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ConsentRecord.from_dict(data)

    def has_active_consent(self, writer_id: str) -> bool:
        try:
            rec = self.load_consent(writer_id)
        except Exception:
            return False
        return bool(rec is not None and rec.is_active())

    def require_consent(self, writer_id: str) -> ConsentRecord:
        rec = self.load_consent(writer_id)
        if rec is None or not rec.is_active():
            raise ConsentRequiredError(
                f"CONSENT_REQUIRED: Recording is blocked until writer '{writer_id}' accepts "
                f"the local dataset consent (v{self.config.consent_version})."
            )
        return rec

    # -- Session CRUD ----------------------------------------------------------
    def save_session(self, session: DatasetSession) -> Path:
        """Persist one validated DatasetSession cleanly under writers/<wid>/sessions/<sid>/."""
        session.normalize_and_validate()
        wid = session.metadata.writer_id
        sid = session.metadata.session_id
        self.require_consent(wid)

        sdir = self._session_dir(wid, sid)
        npz_path = sdir / "session.npz"
        man_path = sdir / "manifest.json"
        npz_sha256, npz_size = _atomic_write_npz(npz_path, session.to_npz_dict())
        manifest_payload = session.to_manifest_dict(
            npz_filename="session.npz",
            npz_sha256=npz_sha256,
            npz_size=npz_size,
        )
        manifest_bytes = _atomic_write_json(man_path, manifest_payload)
        man_sha = _sha256_bytes(manifest_bytes)
        man_size = len(manifest_bytes)
        duration_s = float(session.t[-1] - session.t[0]) if session.t.size >= 2 else 0.0
        valid_frames = int(np.count_nonzero(session.tracking_valid))
        num_frames = int(session.num_frames)
        self._upsert_root_session(
            wid=wid,
            sid=sid,
            sdir=sdir,
            man=manifest_payload,
            npz_sha256=npz_sha256,
            npz_size=npz_size,
            man_sha256=man_sha,
            man_size=man_size,
            num_frames=num_frames,
            valid_frames=valid_frames,
            duration_s=duration_s,
        )
        return sdir

    def revise_sample_label(
        self,
        writer_id: str,
        session_id: str,
        sample_id: str,
        *,
        action: str,
        corrected_text: str | None = None,
        letter_boundaries: list[dict[str, Any]] | None = None,
        note: str = "",
        timestamp: float | None = None,
    ):
        """Append a non-destructive label revision while keeping original sample.target_text intact."""
        sess = self.load_session(writer_id, session_id)
        act = str(action).strip().upper()
        if act not in ("CORRECT", "WRONG_TEXT", "DISCARD", "BOUNDARIES"):
            raise ValueError(f"Unsupported review action {action!r}")

        target_idx = next((i for i, s in enumerate(sess.samples) if s.sample_id == sample_id), None)
        if target_idx is None:
            raise KeyError(f"Sample {sample_id!r} not found in session {session_id!r}")

        from core.dataset.schema import DatasetSample, ensure_finite_tree
        old = sess.samples[target_idx]
        revs = list(old.label_revisions)
        prev_effective = old.target_text
        for r in reversed(revs):
            if isinstance(r.get("new_text"), str) and r["new_text"] != "":
                prev_effective = r["new_text"]
                break

        rev_ts = float(timestamp if timestamp is not None else time.time())
        new_confirmed = old.confirmed
        new_discarded = old.discarded
        new_boundaries = old.letter_boundaries
        new_text: str | None = None

        if act == "CORRECT":
            new_confirmed = True
            new_discarded = False
            new_text = prev_effective
        elif act == "DISCARD":
            new_confirmed = False
            new_discarded = True
        elif act == "WRONG_TEXT":
            if corrected_text is None or not str(corrected_text).strip():
                raise ValueError("WRONG_TEXT revision requires non-empty corrected_text")
            new_text = str(corrected_text).strip()
            new_confirmed = True
            new_discarded = False
        elif act == "BOUNDARIES":
            if not isinstance(letter_boundaries, list):
                raise ValueError("BOUNDARIES revision requires a list of boundary dicts")
            ensure_finite_tree(letter_boundaries, "letter_boundaries")
            new_boundaries = list(letter_boundaries)

        rev_entry = {
            "revision_id": len(revs) + 1,
            "timestamp": rev_ts,
            "action": act,
            "original_text": old.target_text,
            "previous_text": prev_effective,
            "new_text": new_text,
            "confirmed": bool(new_confirmed),
            "discarded": bool(new_discarded),
            "letter_boundaries": new_boundaries,
            "note": str(note or "")[:200],
        }
        revs.append(rev_entry)

        # Keep original old.target_text untouched so the original label is never lost.
        guide_mode_old = str(getattr(old, "guide_mode", "none") or "none")
        condition_tags_old = dict(getattr(old, "condition_tags", {}) or {})
        updated = DatasetSample(
            sample_id=old.sample_id,
            target_text=old.target_text,
            label_type=old.label_type,
            confirmed=bool(new_confirmed),
            start_frame=old.start_frame,
            end_frame=old.end_frame,
            block_id=old.block_id,
            prompt_id=old.prompt_id,
            letter_boundaries=new_boundaries,
            ink_transit_labels=old.ink_transit_labels,
            fps_flag=old.fps_flag,
            visibility_flag=old.visibility_flag,
            discarded=bool(new_discarded),
            measured_fps=old.measured_fps,
            visible_hand_pct=old.visible_hand_pct,
            data_origin=old.data_origin,
            label_revisions=revs,
            guide_mode=guide_mode_old,
            condition_tags=condition_tags_old,
            attempt_index=int(getattr(old, "attempt_index", 1) or 1),
            tracking_mode=str(getattr(old, "tracking_mode", "LOCKED_HAND") or "LOCKED_HAND"),
            finger=str(getattr(old, "finger", "index") or "index"),
            strokes_2d=old.strokes_2d,
            raw_strokes=old.raw_strokes,
            cleaned_strokes=old.cleaned_strokes,
            removed_segments=old.removed_segments,
            verified_text=(new_text if act == "WRONG_TEXT" else old.verified_text),
        )
        sess.samples[target_idx] = updated
        self.save_session(sess)
        return updated

    def load_session(self, writer_id: str, session_id: str) -> DatasetSession:
        """Load and integrity-check one recorded session from disk."""
        sdir = self._session_dir(writer_id, session_id)
        man_path = sdir / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Session manifest not found: {man_path}")

        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Session manifest must be a JSON object")
        assert_valid_schema_version(manifest, "session manifest")

        # Verify against root manifest if recorded there
        if self.manifest_path.is_file():
            root_man = self._read_root_manifest()
            rel_man = man_path.relative_to(self.root).as_posix()
            for entry in root_man.get("sessions", []):
                if entry.get("manifest_relpath") == rel_man:
                    actual_man_sha, actual_man_size = _sha256_file(man_path)
                    if entry.get("manifest_sha256") and actual_man_sha != entry["manifest_sha256"]:
                        raise ValueError(
                            f"Checksum mismatch for session manifest {rel_man}: "
                            f"expected {entry['manifest_sha256']}, got {actual_man_sha}"
                        )
                    if entry.get("manifest_size") is not None and actual_man_size != entry["manifest_size"]:
                        raise ValueError(f"Size mismatch for session manifest {rel_man}")

        npz_name = str(manifest.get("npz_file", "session.npz"))
        _safe_rel_zip_path(npz_name)
        npz_path = (sdir / npz_name).resolve()
        if npz_path.parent != sdir.resolve() or not npz_path.is_file():
            raise FileNotFoundError(f"Session NPZ missing: {npz_path}")
        assert_allowed_dataset_path(npz_path)

        expected_sha = str(manifest.get("npz_sha256", ""))
        expected_size = manifest.get("npz_size")
        actual_sha, actual_size = _sha256_file(npz_path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {npz_path.name}: expected {expected_sha}, got {actual_sha}"
            )
        if expected_size is not None and actual_size != int(expected_size):
            raise ValueError(
                f"Size mismatch for {npz_path.name}: expected {expected_size}, got {actual_size}"
            )

        with np.load(npz_path, allow_pickle=False) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}

        return DatasetSession.from_parts(manifest, arrays)

    def _read_root_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"schema_version": DATASET_SCHEMA_VERSION, "sessions": [], "writers": []}
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Root dataset manifest must be a JSON object")
        assert_valid_schema_version(data, "dataset manifest")
        return data

    @staticmethod
    def _make_session_rows(
        *,
        root: Path,
        wid: str,
        sid: str,
        man_path: Path,
        npz_path: Path,
        man: dict[str, Any],
        npz_sha256: str,
        npz_size: int,
        man_sha256: str,
        man_size: int,
        num_frames: int,
        valid_frames: int,
        duration_s: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        samples = man.get("samples", [])
        fps_flagged = sum(1 for s in samples if s.get("fps_flag"))
        man_ver = int(man.get("schema_version", DATASET_SCHEMA_VERSION))
        manifest_entry = {
            "schema_version": man_ver,
            "writer_id": wid,
            "session_id": sid,
            "protocol_id": man.get("protocol_id"),
            "data_origin": man.get("data_origin", "REAL"),
            "npz_relpath": npz_path.relative_to(root).as_posix(),
            "npz_sha256": npz_sha256,
            "npz_size": int(npz_size),
            "manifest_relpath": man_path.relative_to(root).as_posix(),
            "manifest_sha256": man_sha256,
            "manifest_size": int(man_size),
            "num_frames": int(num_frames),
            "num_samples": len(samples),
        }
        index_row = {
            "schema_version": man_ver,
            "writer_id": wid,
            "session_id": sid,
            "protocol_id": man.get("protocol_id"),
            "data_origin": man.get("data_origin", "REAL"),
            "hand": man.get("hand"),
            "mirror_state": man.get("mirror_state"),
            "trigger_type": man.get("trigger_type"),
            "pen_state_quality": man.get("pen_state_quality"),
            "distance_tag": man.get("distance_tag"),
            "lighting_tag": man.get("lighting_tag"),
            "num_frames": int(num_frames),
            "valid_frames": int(valid_frames),
            "duration_s": round(float(duration_s), 6),
            "num_samples": len(samples),
            "fps_flagged_samples": fps_flagged,
            "blocks": man.get("blocks", []),
            "created_at": man.get("created_at", 0.0),
            "manifest_relpath": man_path.relative_to(root).as_posix(),
            "npz_relpath": npz_path.relative_to(root).as_posix(),
            "npz_sha256": npz_sha256,
            "manifest_sha256": man_sha256,
        }
        return manifest_entry, index_row

    def _write_root_metadata_locked(self, root_manifest: dict[str, Any], index_rows: list[dict[str, Any]]) -> None:
        _atomic_write_json(self.manifest_path, root_manifest)
        jsonl_text = "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in index_rows)
        if jsonl_text:
            jsonl_text += "\n"
        _atomic_write_bytes(self.index_path, jsonl_text.encode("utf-8"))
        self._root_manifest_cache = root_manifest
        self._cached_index_rows = [dict(r) for r in index_rows]
        if self.index_path.is_file():
            st = self.index_path.stat()
            self._cached_index_sig = (int(st.st_mtime_ns), int(st.st_size))
        else:
            self._cached_index_sig = None

    def _upsert_root_consent(self, writer_id: str, record: ConsentRecord, consent_bytes: bytes) -> None:
        wid = validate_safe_id(writer_id, "writer_id")
        cpath = self.consent_path(wid)
        c_info = {
            "writer_id": wid,
            "consent_relpath": cpath.relative_to(self.root).as_posix(),
            "consent_sha256": _sha256_bytes(consent_bytes),
            "consent_size": len(consent_bytes),
            "consent_version": record.consent_version,
            "accepted": bool(record.accepted) and not bool(record.revoked),
        }
        with self._meta_lock:
            if not self.manifest_path.is_file() or not self.index_path.is_file():
                self._rebuild_root_metadata_locked()
                return
            try:
                root_man = self._read_root_manifest()
                rows = self._read_index_rows_from_disk_locked()
            except Exception:
                self._rebuild_root_metadata_locked()
                return
            writers = [w for w in root_man.get("writers", []) if w.get("writer_id") != wid]
            writers.append(c_info)
            writers.sort(key=lambda w: str(w.get("writer_id", "")))
            root_man["schema_version"] = DATASET_SCHEMA_VERSION
            root_man["config_hash"] = self.config.config_hash()
            root_man["updated_at"] = float(time.time())
            root_man["writers"] = writers
            self._write_root_metadata_locked(root_man, rows)

    def _upsert_root_session(
        self,
        *,
        wid: str,
        sid: str,
        sdir: Path,
        man: dict[str, Any],
        npz_sha256: str,
        npz_size: int,
        man_sha256: str,
        man_size: int,
        num_frames: int,
        valid_frames: int,
        duration_s: float,
    ) -> None:
        man_path = sdir / "manifest.json"
        npz_path = sdir / "session.npz"
        man_entry, idx_row = self._make_session_rows(
            root=self.root,
            wid=wid,
            sid=sid,
            man_path=man_path,
            npz_path=npz_path,
            man=man,
            npz_sha256=npz_sha256,
            npz_size=npz_size,
            man_sha256=man_sha256,
            man_size=man_size,
            num_frames=num_frames,
            valid_frames=valid_frames,
            duration_s=duration_s,
        )
        with self._meta_lock:
            if not self.manifest_path.is_file() or not self.index_path.is_file():
                self._rebuild_root_metadata_locked()
                return
            try:
                root_man = self._read_root_manifest()
                rows = self._read_index_rows_from_disk_locked()
            except Exception:
                self._rebuild_root_metadata_locked()
                return
            sessions = [
                s for s in root_man.get("sessions", [])
                if not (s.get("writer_id") == wid and s.get("session_id") == sid)
            ]
            sessions.append(man_entry)
            sessions.sort(key=lambda s: (str(s.get("writer_id", "")), str(s.get("session_id", ""))))
            new_rows = [
                r for r in rows
                if not (r.get("writer_id") == wid and r.get("session_id") == sid)
            ]
            new_rows.append(idx_row)
            new_rows.sort(key=lambda r: (str(r.get("writer_id", "")), str(r.get("session_id", ""))))

            root_man["schema_version"] = DATASET_SCHEMA_VERSION
            root_man["config_hash"] = self.config.config_hash()
            root_man["updated_at"] = float(time.time())
            root_man["sessions"] = sessions
            self._write_root_metadata_locked(root_man, new_rows)

    def _rebuild_root_metadata(self) -> None:
        """Deterministically rebuild root manifest.json and index.jsonl from writer dirs."""
        with self._meta_lock:
            self._rebuild_root_metadata_locked()

    def _rebuild_root_metadata_locked(self) -> None:
        session_entries: list[dict[str, Any]] = []
        index_rows: list[dict[str, Any]] = []
        writer_entries: dict[str, dict[str, Any]] = {}

        if self.writers_dir.is_dir():
            for wdir in sorted(self.writers_dir.iterdir(), key=lambda p: p.name):
                if not wdir.is_dir():
                    continue
                wid = wdir.name
                cpath = wdir / "consent.json"
                c_info: dict[str, Any] = {"writer_id": wid}
                if cpath.is_file():
                    c_sha, c_size = _sha256_file(cpath)
                    c_data = json.loads(cpath.read_text(encoding="utf-8"))
                    c_info.update({
                        "consent_relpath": cpath.relative_to(self.root).as_posix(),
                        "consent_sha256": c_sha,
                        "consent_size": c_size,
                        "consent_version": c_data.get("consent_version"),
                        "accepted": bool(c_data.get("accepted")) and not bool(c_data.get("revoked")),
                    })
                writer_entries[wid] = c_info

                sessions_parent = wdir / "sessions"
                if not sessions_parent.is_dir():
                    continue
                for sdir in sorted(sessions_parent.iterdir(), key=lambda p: p.name):
                    man_path = sdir / "manifest.json"
                    npz_path = sdir / "session.npz"
                    if not (sdir.is_dir() and man_path.is_file() and npz_path.is_file()):
                        continue
                    man_sha, man_size = _sha256_file(man_path)
                    npz_sha, npz_size = _sha256_file(npz_path)
                    man = json.loads(man_path.read_text(encoding="utf-8"))
                    assert_valid_schema_version(man, "session manifest")
                    sid = str(man["session_id"])

                    with np.load(npz_path, allow_pickle=False) as z:
                        num_frames, valid_frames, duration_s = extract_npz_summary(z)

                    m_entry, i_row = self._make_session_rows(
                        root=self.root,
                        wid=wid,
                        sid=sid,
                        man_path=man_path,
                        npz_path=npz_path,
                        man=man,
                        npz_sha256=npz_sha,
                        npz_size=npz_size,
                        man_sha256=man_sha,
                        man_size=man_size,
                        num_frames=num_frames,
                        valid_frames=valid_frames,
                        duration_s=duration_s,
                    )
                    session_entries.append(m_entry)
                    index_rows.append(i_row)

        root_manifest = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "config_hash": self.config.config_hash(),
            "updated_at": float(time.time()),
            "writers": list(writer_entries.values()),
            "sessions": session_entries,
        }
        self._write_root_metadata_locked(root_manifest, index_rows)

    def _read_index_rows_from_disk_locked(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            self._cached_index_rows = []
            self._cached_index_sig = None
            return []
        st = self.index_path.stat()
        sig = (int(st.st_mtime_ns), int(st.st_size))
        if self._cached_index_rows is not None and self._cached_index_sig == sig:
            return [dict(r) for r in self._cached_index_rows]
        rows: list[dict[str, Any]] = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            assert_valid_schema_version(row, "index row")
            rows.append(row)
        self._cached_index_rows = [dict(r) for r in rows]
        self._cached_index_sig = sig
        return rows

    def list_sessions(self, writer_id: str | None = None, include_synthetic: bool = True) -> list[dict[str, Any]]:
        with self._meta_lock:
            rows = self._read_index_rows_from_disk_locked()
        out: list[dict[str, Any]] = []
        for row in rows:
            if writer_id is not None and row.get("writer_id") != writer_id:
                continue
            if not include_synthetic and row.get("data_origin") == "SYNTHETIC":
                continue
            out.append(row)
        return out

    def list_writers(self) -> list[str]:
        if not self.writers_dir.is_dir():
            return []
        return sorted(p.name for p in self.writers_dir.iterdir() if p.is_dir())

    def writer_target_counts(
        self,
        writer_id: str,
        *,
        include_synthetic: bool = True,
        exclude_session_id: str | None = None,
    ) -> dict[str, int]:
        """Count non-discarded samples per target text for a writer from JSON manifests."""
        wid = validate_safe_id(writer_id, "writer_id")
        sparent = self._writer_dir(wid) / "sessions"
        counts: dict[str, int] = {}
        if not sparent.is_dir():
            return counts
        for sdir in sparent.iterdir():
            if not sdir.is_dir():
                continue
            if exclude_session_id and sdir.name == exclude_session_id:
                continue
            mpath = sdir / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                man = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not include_synthetic and man.get("data_origin") == "SYNTHETIC":
                continue
            for smp in man.get("samples", []):
                if not isinstance(smp, dict) or smp.get("discarded"):
                    continue
                eff = str(smp.get("target_text") or "")
                for rev in smp.get("label_revisions", []):
                    if isinstance(rev, dict) and rev.get("action") == "WRONG_TEXT" and rev.get("corrected_text") is not None:
                        eff = str(rev.get("corrected_text"))
                if eff:
                    counts[eff] = counts.get(eff, 0) + 1
        return counts

    def delete_writer(self, writer_id: str) -> dict[str, Any]:
        """Remove EVERY file and index/manifest entry belonging to writer_id."""
        wid = validate_safe_id(writer_id, "writer_id")
        wdir = self._writer_dir(wid)
        removed_files: list[str] = []
        if wdir.exists():
            for p in sorted(wdir.rglob("*"), reverse=True):
                if p.is_file():
                    removed_files.append(p.relative_to(self.root).as_posix())
            shutil.rmtree(wdir)

        # Clean up root metadata so zero trace of writer_id remains in manifest or index
        if self.root.exists():
            self._rebuild_root_metadata()

        return {
            "writer_id": wid,
            "deleted": bool(removed_files),
            "files_removed": len(removed_files),
        }

    # -- Recoverable Trash Bin & Non-Destructive Restore -----------------------
    @property
    def trash_dir(self) -> Path:
        return self.root / "_trash"

    @staticmethod
    def _summarize_session_dir(sdir: Path) -> dict[str, Any]:
        disk_bytes = 0
        for p in sdir.rglob("*"):
            if p.is_file():
                try:
                    disk_bytes += p.stat().st_size
                except OSError:
                    pass
        sample_count = 0
        targets_summary: dict[str, int] = {}
        man_path = sdir / "manifest.json"
        if man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                for smp in man.get("samples", []):
                    if not isinstance(smp, dict):
                        continue
                    sample_count += 1
                    lbl = str(smp.get("verified_text") or smp.get("target_text") or "").strip()
                    if lbl:
                        targets_summary[lbl] = targets_summary.get(lbl, 0) + 1
            except (OSError, ValueError):
                pass
        return {
            "sample_count": sample_count,
            "disk_bytes": disk_bytes,
            "targets_summary": targets_summary,
        }

    @staticmethod
    def _merge_target_counts(dst: dict[str, int], src: dict[str, int]) -> None:
        for k, v in src.items():
            dst[k] = dst.get(k, 0) + int(v)

    def _new_trash_id(self) -> str:
        return f"tr_{int(time.time() * 1000)}_{uuid4().hex[:6]}"

    def trash_session(
        self,
        writer_id: str,
        session_id: str,
        *,
        reason: str = "user_delete",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Soft-delete one session by moving it atomically into _trash/<trash_id>/session/."""
        wid = validate_safe_id(writer_id, "writer_id")
        sid = validate_safe_id(session_id, "session_id")
        sdir = self._session_dir(wid, sid)
        if not sdir.is_dir():
            raise FileNotFoundError(f"Session {wid}/{sid} not found")

        summary = self._summarize_session_dir(sdir)
        trash_id = self._new_trash_id()
        entry_dir = self.trash_dir / trash_id
        dst_dir = entry_dir / "session"
        deleted_at = float(timestamp if timestamp is not None else time.time())

        with self._meta_lock:
            entry_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(sdir), str(dst_dir))
            meta = {
                "trash_id": trash_id,
                "kind": "session",
                "writer_id": wid,
                "session_id": sid,
                "deleted_at": deleted_at,
                "reason": str(reason or "user_delete")[:200],
                "session_count": 1,
                "sample_count": summary["sample_count"],
                "disk_bytes": summary["disk_bytes"],
                "targets_summary": summary["targets_summary"],
            }
            _atomic_write_json(entry_dir / "trash_meta.json", meta)
            if self.root.exists():
                self._rebuild_root_metadata_locked()
        return {"ok": True, **meta}

    def trash_writer_data(
        self,
        writer_id: str,
        *,
        reason: str = "user_delete",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Soft-delete a writer's dataset atomically into _trash/<trash_id>/writer/."""
        wid = validate_safe_id(writer_id, "writer_id")
        wdir = self._writer_dir(wid)
        if not wdir.is_dir():
            raise FileNotFoundError(f"Writer dataset {wid!r} not found")

        session_count = 0
        sample_count = 0
        disk_bytes = 0
        targets_summary: dict[str, int] = {}
        for p in wdir.rglob("*"):
            if p.is_file():
                try:
                    disk_bytes += p.stat().st_size
                except OSError:
                    pass
        sparent = wdir / "sessions"
        if sparent.is_dir():
            for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
                if sdir.is_dir() and (sdir / "manifest.json").is_file():
                    session_count += 1
                    ss = self._summarize_session_dir(sdir)
                    sample_count += ss["sample_count"]
                    self._merge_target_counts(targets_summary, ss["targets_summary"])

        trash_id = self._new_trash_id()
        entry_dir = self.trash_dir / trash_id
        dst_dir = entry_dir / "writer"
        deleted_at = float(timestamp if timestamp is not None else time.time())

        with self._meta_lock:
            entry_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wdir), str(dst_dir))
            meta = {
                "trash_id": trash_id,
                "kind": "writer",
                "writer_id": wid,
                "session_id": None,
                "deleted_at": deleted_at,
                "reason": str(reason or "user_delete")[:200],
                "session_count": session_count,
                "sample_count": sample_count,
                "disk_bytes": disk_bytes,
                "targets_summary": targets_summary,
            }
            _atomic_write_json(entry_dir / "trash_meta.json", meta)
            if self.root.exists():
                self._rebuild_root_metadata_locked()
        return {"ok": True, **meta}

    def list_trash(self, writer_id: str | None = None) -> list[dict[str, Any]]:
        """List recoverable trashed datasets and sessions sorted newest-first."""
        if not self.trash_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for entry_dir in self.trash_dir.iterdir():
            if not entry_dir.is_dir():
                continue
            mpath = entry_dir / "trash_meta.json"
            if not mpath.is_file():
                continue
            try:
                meta = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            if writer_id is not None and meta.get("writer_id") != writer_id:
                continue
            items.append({
                "trash_id": str(meta.get("trash_id") or entry_dir.name),
                "kind": str(meta.get("kind") or "session"),
                "writer_id": str(meta.get("writer_id") or ""),
                "session_id": meta.get("session_id"),
                "deleted_at": float(meta.get("deleted_at") or 0.0),
                "reason": str(meta.get("reason") or "user_delete"),
                "session_count": int(meta.get("session_count") or 0),
                "sample_count": int(meta.get("sample_count") or 0),
                "disk_bytes": int(meta.get("disk_bytes") or 0),
                "targets_summary": dict(meta.get("targets_summary") or {}),
            })
        items.sort(key=lambda x: (-x["deleted_at"], x["trash_id"]))
        return items

    def _restore_session_folder_locked(self, src_sdir: Path, wid: str, preferred_sid: str) -> tuple[str, int]:
        sessions_root = self._writer_dir(wid) / "sessions"
        sessions_root.mkdir(parents=True, exist_ok=True)
        sid = validate_safe_id(preferred_sid, "session_id")
        dst_sdir = sessions_root / sid
        renamed = False
        if dst_sdir.exists():
            sid = f"{sid}_restored_{uuid4().hex[:6]}"
            dst_sdir = sessions_root / sid
            renamed = True
        shutil.move(str(src_sdir), str(dst_sdir))
        man_path = dst_sdir / "manifest.json"
        if renamed and man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                man["session_id"] = sid
                _atomic_write_json(man_path, man)
            except (OSError, ValueError):
                pass
        ss = self._summarize_session_dir(dst_sdir)
        return sid, int(ss["sample_count"])

    def restore_trash(self, trash_id: str) -> dict[str, Any]:
        """Merge-safely restore a trashed session or writer archive back into active storage."""
        tid = validate_safe_id(trash_id, "trash_id")
        entry_dir = self.trash_dir / tid
        mpath = entry_dir / "trash_meta.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Trash entry {tid!r} not found")
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        kind = str(meta.get("kind") or "")
        wid = validate_safe_id(str(meta.get("writer_id") or ""), "writer_id")

        restored_sessions: list[str] = []
        restored_samples = 0

        with self._meta_lock:
            if kind == "session":
                src = entry_dir / "session"
                if not src.is_dir():
                    raise FileNotFoundError(f"Trashed session payload missing for {tid!r}")
                pref_sid = str(meta.get("session_id") or "restored_session")
                rsid, rcnt = self._restore_session_folder_locked(src, wid, pref_sid)
                restored_sessions.append(rsid)
                restored_samples += rcnt
            elif kind == "writer":
                src_w = entry_dir / "writer"
                if not src_w.is_dir():
                    raise FileNotFoundError(f"Trashed writer payload missing for {tid!r}")
                dst_w = self._writer_dir(wid)
                dst_w.mkdir(parents=True, exist_ok=True)
                # Restore consent/index files only when absent so newer metadata is preserved.
                for item in src_w.iterdir():
                    if item.name == "sessions":
                        continue
                    dst_item = dst_w / item.name
                    if not dst_item.exists():
                        if item.is_dir():
                            shutil.move(str(item), str(dst_item))
                        else:
                            shutil.move(str(item), str(dst_item))
                src_sessions = src_w / "sessions"
                if src_sessions.is_dir():
                    for sdir in sorted(src_sessions.iterdir(), key=lambda p: p.name):
                        if not sdir.is_dir():
                            continue
                        rsid, rcnt = self._restore_session_folder_locked(sdir, wid, sdir.name)
                        restored_sessions.append(rsid)
                        restored_samples += rcnt
            else:
                raise ValueError(f"INVALID_ARGUMENT: Unsupported trash kind {kind!r}")

            if self.root.exists():
                self._rebuild_root_metadata_locked()
            shutil.rmtree(entry_dir, ignore_errors=True)

        return {
            "ok": True,
            "trash_id": tid,
            "kind": kind,
            "writer_id": wid,
            "restored_sessions": restored_sessions,
            "restored_samples": restored_samples,
        }

    def purge_trash(self, trash_id: str | None = None, *, writer_id: str | None = None) -> dict[str, Any]:
        """Permanently delete one trash entry or all entries for writer_id (or all)."""
        if not self.trash_dir.is_dir():
            return {"ok": True, "purged_count": 0}
        purged = 0
        with self._meta_lock:
            if trash_id is not None:
                tid = validate_safe_id(trash_id, "trash_id")
                target = self.trash_dir / tid
                if target.is_dir():
                    shutil.rmtree(target)
                    purged = 1
            else:
                for entry_dir in list(self.trash_dir.iterdir()):
                    if not entry_dir.is_dir():
                        continue
                    if writer_id is not None:
                        mpath = entry_dir / "trash_meta.json"
                        if not mpath.is_file():
                            continue
                        try:
                            meta = json.loads(mpath.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        if meta.get("writer_id") != writer_id:
                            continue
                    shutil.rmtree(entry_dir)
                    purged += 1
        return {"ok": True, "purged_count": purged}

    def restore_discarded_samples(
        self,
        writer_id: str,
        *,
        samples: list[dict[str, Any]] | None = None,
        target: str | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Non-destructively restore discarded samples back to active OK status."""
        wid = validate_safe_id(writer_id, "writer_id")
        ts = float(timestamp if timestamp is not None else time.time())
        restored = 0
        errors: list[dict[str, str]] = []

        if samples is not None:
            for item in samples:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("session_id") or "").strip()
                smp_id = str(item.get("sample_id") or "").strip()
                e_wid = str(item.get("writer_id") or wid).strip()
                if not sid or not smp_id:
                    errors.append({"sample_id": smp_id, "error": "Missing session_id or sample_id"})
                    continue
                try:
                    self.revise_sample_label(
                        e_wid,
                        sid,
                        smp_id,
                        action="CORRECT",
                        note="user_restore",
                        timestamp=ts,
                    )
                    restored += 1
                except Exception as exc:
                    errors.append({"sample_id": smp_id, "session_id": sid, "error": str(exc)})
            return {"ok": True, "restored_count": restored, "errors": errors}

        sparent = self._writer_dir(wid) / "sessions"
        if not sparent.is_dir():
            return {"ok": True, "restored_count": 0, "errors": []}

        wanted = str(target).strip() if target is not None and str(target).strip() != "" else None
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            mpath = sdir / "manifest.json"
            if not (sdir.is_dir() and mpath.is_file()):
                continue
            try:
                man = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            sid = str(man.get("session_id") or sdir.name)
            for smp in man.get("samples", []):
                if not isinstance(smp, dict) or not smp.get("discarded"):
                    continue
                if wanted is not None:
                    eff = str(smp.get("verified_text") or "").strip()
                    if not eff:
                        revs = smp.get("label_revisions") or []
                        for r in reversed(revs):
                            if isinstance(r, dict) and str(r.get("new_text") or "").strip():
                                eff = str(r["new_text"]).strip()
                                break
                    if not eff:
                        eff = str(smp.get("target_text") or "").strip()
                    if eff != wanted:
                        continue
                smp_id = str(smp.get("sample_id") or "")
                if not smp_id:
                    continue
                try:
                    self.revise_sample_label(
                        wid,
                        sid,
                        smp_id,
                        action="CORRECT",
                        note="user_restore",
                        timestamp=ts,
                    )
                    restored += 1
                except Exception as exc:
                    errors.append({"sample_id": smp_id, "session_id": sid, "error": str(exc)})
        return {"ok": True, "restored_count": restored, "errors": errors}

    # -- SHA-256 Archive Export & Import --------------------------------------
    def export_archive(
        self,
        output_zip: str | Path,
        *,
        writer_id: str | None = None,
        session_ids: set[str] | list[str] | None = None,
    ) -> Path:
        """Bundle validated dataset files with per-file SHA-256 into a zip archive."""
        if writer_id is not None:
            validate_safe_id(writer_id, "writer_id")
        wanted_sids = {validate_safe_id(s, "session_id") for s in session_ids} if session_ids is not None else None

        entries_to_pack: list[Path] = []
        if self.writers_dir.is_dir():
            for wdir in sorted(self.writers_dir.iterdir(), key=lambda p: p.name):
                if not wdir.is_dir():
                    continue
                if writer_id is not None and wdir.name != writer_id:
                    continue
                writer_added = False
                sessions_parent = wdir / "sessions"
                if sessions_parent.is_dir():
                    for sdir in sorted(sessions_parent.iterdir(), key=lambda p: p.name):
                        if not sdir.is_dir():
                            continue
                        if wanted_sids is not None and sdir.name not in wanted_sids:
                            continue
                        # Verify integrity on load before packing
                        self.load_session(wdir.name, sdir.name)
                        entries_to_pack.append(sdir / "session.npz")
                        entries_to_pack.append(sdir / "manifest.json")
                        writer_added = True
                if writer_added or (writer_id is not None and wanted_sids is None):
                    cpath = wdir / "consent.json"
                    if cpath.is_file():
                        ConsentRecord.from_dict(json.loads(cpath.read_text(encoding="utf-8")))
                        entries_to_pack.insert(0, cpath)

        if not entries_to_pack:
            raise ValueError("No matching dataset sessions or consent records found to export")

        out_path = Path(output_zip)
        if out_path.suffix.lower() != ".zip":
            raise ValueError("Archive export path must end with .zip")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = out_path.with_name(f".{uuid4().hex}.zip.tmp")

        file_records: list[dict[str, Any]] = []
        seen_rel: set[str] = set()
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for abs_file in entries_to_pack:
                    assert_allowed_dataset_path(abs_file)
                    rel = abs_file.relative_to(self.root).as_posix()
                    if rel in seen_rel:
                        continue
                    seen_rel.add(rel)
                    raw = abs_file.read_bytes()
                    file_records.append({
                        "path": rel,
                        "sha256": _sha256_bytes(raw),
                        "size": len(raw),
                        "file_type": abs_file.suffix.lstrip(".").lower(),
                    })
                    zf.writestr(rel, raw)

                archive_manifest = {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "format": ARCHIVE_FORMAT_ID,
                    "created_at": float(time.time()),
                    "config_hash": self.config.config_hash(),
                    "files": sorted(file_records, key=lambda r: r["path"]),
                }
                zf.writestr(
                    ARCHIVE_MANIFEST_NAME,
                    json.dumps(archive_manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                )
            tmp_zip.replace(out_path)
            return out_path
        finally:
            tmp_zip.unlink(missing_ok=True)

    def import_archive(self, zip_path: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
        """Validate schema, checksums, sizes, file types, and traversal before committing."""
        zpath = Path(zip_path)
        if not zpath.is_file():
            raise FileNotFoundError(f"Archive not found: {zpath}")

        max_files = self.config.max_import_files
        max_bytes = self.config.max_import_bytes

        with zipfile.ZipFile(zpath, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_files:
                raise ValueError(f"Archive has too many entries ({len(infos)} > {max_files})")
            declared_total = sum(max(0, i.file_size) for i in infos)
            if declared_total > max_bytes:
                raise ValueError(f"Archive uncompressed size exceeds limit ({declared_total} > {max_bytes})")

            members: dict[str, zipfile.ZipInfo] = {}
            for info in infos:
                mode = info.external_attr >> 16
                if mode and ((mode & 0o170000) == 0o120000):
                    raise ValueError(f"Archive contains symlink: {info.filename!r}")
                if info.is_dir():
                    _safe_rel_zip_path(info.filename.rstrip("/"))
                    continue
                pure = _safe_rel_zip_path(info.filename)
                rel = pure.as_posix()
                if rel in members:
                    raise ValueError(f"Archive contains duplicate entry: {rel!r}")
                suffix = pure.suffix.lower()
                if suffix in FORBIDDEN_MEDIA_EXTENSIONS:
                    raise ValueError(f"Archive contains forbidden media file: {rel!r}")
                if suffix not in ALLOWED_DATASET_EXTENSIONS:
                    raise ValueError(f"Archive contains unsupported file type: {rel!r}")
                members[rel] = info

            if ARCHIVE_MANIFEST_NAME not in members:
                raise ValueError(f"Archive missing required {ARCHIVE_MANIFEST_NAME}")

            def _read_bounded(rel_name: str, remaining_budget: list[int]) -> bytes:
                info = members[rel_name]
                cap = min(max_bytes, remaining_budget[0] + 1)
                chunks: list[bytes] = []
                total = 0
                with zf.open(info, "r") as src:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > cap or (info.file_size > 0 and total > info.file_size):
                            raise ValueError(f"Archive entry exceeds size limit / zip bomb detected: {rel_name!r}")
                        chunks.append(chunk)
                remaining_budget[0] -= total
                if remaining_budget[0] < 0:
                    raise ValueError(f"Archive total extracted bytes exceed {max_bytes}")
                return b"".join(chunks)

            budget = [max_bytes]
            manifest_bytes = _read_bounded(ARCHIVE_MANIFEST_NAME, budget)
            manifest_doc = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest_doc, dict):
                raise ValueError("archive_manifest.json must be a JSON object")
            assert_valid_schema_version(manifest_doc, "archive manifest")
            if manifest_doc.get("format") != ARCHIVE_FORMAT_ID:
                raise ValueError(f"Unexpected archive format: {manifest_doc.get('format')!r}")

            listed_files = manifest_doc.get("files")
            if not isinstance(listed_files, list) or not listed_files:
                raise ValueError("archive_manifest.json 'files' must be a non-empty list")

            listed_map: dict[str, dict[str, Any]] = {}
            for item in listed_files:
                if not isinstance(item, dict) or "path" not in item:
                    raise ValueError("Malformed file entry in archive_manifest.json")
                rel = _safe_rel_zip_path(str(item["path"])).as_posix()
                if rel in listed_map:
                    raise ValueError(f"Duplicate file listed in archive_manifest.json: {rel}")
                listed_map[rel] = item

            payload_members = set(members.keys()) - {ARCHIVE_MANIFEST_NAME}
            if set(listed_map.keys()) != payload_members:
                missing = sorted(set(listed_map.keys()) - payload_members)
                extra = sorted(payload_members - set(listed_map.keys()))
                raise ValueError(f"Archive manifest mismatch (missing={missing}, unlisted={extra})")

            # Read and verify SHA-256 + byte size of every file BEFORE parsing/extracting
            raw_files: dict[str, bytes] = {}
            for rel, meta in listed_map.items():
                raw = _read_bounded(rel, budget)
                exp_size = int(meta.get("size", -1))
                exp_sha = str(meta.get("sha256", ""))
                if len(raw) != exp_size:
                    raise ValueError(f"Size mismatch for {rel}: expected {exp_size}, got {len(raw)}")
                actual_sha = _sha256_bytes(raw)
                if actual_sha != exp_sha:
                    raise ValueError(f"Checksum mismatch for {rel}: expected {exp_sha}, got {actual_sha}")
                raw_files[rel] = raw

        # Validate structure, schema_version, NPZ contents (no pickle!), consents & sessions in memory
        parsed_consents: dict[str, ConsentRecord] = {}
        session_buckets: dict[tuple[str, str], dict[str, Any]] = {}
        for rel, raw in raw_files.items():
            parts = PurePosixPath(rel).parts
            if len(parts) == 3 and parts[0] == "writers" and parts[2] == "consent.json":
                wid = validate_safe_id(parts[1], "writer_id")
                crec = ConsentRecord.from_dict(json.loads(raw.decode("utf-8")))
                if crec.writer_id != wid:
                    raise ValueError(f"Consent path writer_id mismatch: {wid} vs {crec.writer_id}")
                parsed_consents[wid] = crec
            elif len(parts) == 5 and parts[0] == "writers" and parts[2] == "sessions" and parts[4] in ("manifest.json", "session.npz"):
                wid = validate_safe_id(parts[1], "writer_id")
                sid = validate_safe_id(parts[3], "session_id")
                bucket = session_buckets.setdefault((wid, sid), {})
                bucket[parts[4]] = raw
            else:
                raise ValueError(f"Unexpected archive layout path: {rel}")

        validated_sessions: list[DatasetSession] = []
        for (wid, sid), parts in session_buckets.items():
            if "manifest.json" not in parts or "session.npz" not in parts:
                raise ValueError(f"Incomplete session bundle in archive for {wid}/{sid}")
            man = json.loads(parts["manifest.json"].decode("utf-8"))
            assert_valid_schema_version(man, f"session manifest {wid}/{sid}")
            if man.get("writer_id") != wid or man.get("session_id") != sid:
                raise ValueError(f"Session path ID mismatch: path={wid}/{sid}, manifest={man.get('writer_id')}/{man.get('session_id')}")
            npz_bytes = parts["session.npz"]
            if man.get("npz_sha256") != _sha256_bytes(npz_bytes) or int(man.get("npz_size", -1)) != len(npz_bytes):
                raise ValueError(f"Internal manifest/NPZ checksum mismatch for {wid}/{sid}")
            with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as loaded:
                arrays = {k: loaded[k] for k in loaded.files}
            sess = DatasetSession.from_parts(man, arrays)
            # Ensure active consent either exists in archive or already in target storage
            if wid in parsed_consents:
                if not parsed_consents[wid].is_active():
                    raise ConsentRequiredError(f"Imported writer {wid} consent is not active")
            elif not self.has_active_consent(wid):
                raise ConsentRequiredError(f"Archive missing consent record for writer {wid}")
            validated_sessions.append(sess)

        # Conflict check before any write
        if not overwrite:
            for sess in validated_sessions:
                target_dir = self._session_dir(sess.metadata.writer_id, sess.metadata.session_id)
                if target_dir.exists():
                    raise FileExistsError(
                        f"Session {sess.metadata.writer_id}/{sess.metadata.session_id} already exists in dataset"
                    )

        # Stage & commit atomically
        for wid, crec in parsed_consents.items():
            _atomic_write_json(self.consent_path(wid), crec.to_dict())

        imported_ids: list[str] = []
        for sess in validated_sessions:
            self.save_session(sess)
            imported_ids.append(sess.metadata.session_id)

        self._rebuild_root_metadata()
        return {
            "imported_writers": sorted({c for c in parsed_consents} | {s.metadata.writer_id for s in validated_sessions}),
            "imported_sessions": imported_ids,
            "files_verified": len(raw_files),
        }
