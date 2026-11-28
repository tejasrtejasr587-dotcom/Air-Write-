"""Versioned personal profile storage with migration from my_setup.json.

Responsibility F. Persists PersonalProfile as JSON with schema versioning,
migrates legacy calibration setups, and keeps previous working settings for
rollback. Camera/video is never stored by default.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from core.personalization import PersonalProfile, PROFILE_SCHEMA_VERSION


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_ROOT = PROJECT_ROOT / "profiles" / "airwrite"
PROFILE_FILENAME = "personal-profile.json"
_PROFILE_ID = re.compile(r"[0-9a-f]{32}\Z")


def _write_json(path: Path, payload: dict) -> None:
    """Replace a JSON file atomically, with a distinct temporary per writer."""
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ProfileLibrary:
    """Named, isolated profiles shared by the native and browser interfaces.

    Names are display text only; randomly generated IDs are directory names.
    Constructing a library never creates files or imports another user's data.
    Each profile has its own metadata so creating a profile in one interface
    cannot overwrite the other interface's profile list. Selection is stored
    atomically and is re-read on access to reflect the other interface's choice.
    """

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).resolve() if root is not None else PROFILE_ROOT
        self.selection_path = self.root / "library.json"

    @staticmethod
    def _name(name: str) -> str:
        if not isinstance(name, str):
            raise ValueError("Enter a profile name")
        name = name.strip()
        if not name or len(name) > 80 or any(ord(char) < 32 for char in name):
            raise ValueError("Profile names must contain 1 to 80 printable characters")
        return name

    def _path(self, profile_id: str) -> Path:
        if not isinstance(profile_id, str) or not _PROFILE_ID.fullmatch(profile_id):
            raise ValueError("Unknown profile")
        path = self.root / profile_id
        if path.resolve().parent != self.root:
            raise ValueError("Profile folder must remain inside the profile library")
        return path

    def _entry(self, profile_id: str) -> dict:
        folder = self._path(profile_id)
        metadata = folder / "metadata.json"
        if not metadata.is_file():
            raise ValueError("Unknown profile")
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("schema_version") not in (1, 2, 3)
                    or data.get("id") != profile_id):
                raise ValueError("Invalid profile metadata")
            return {"id": profile_id, "name": self._name(data.get("name")), "schema_version": data.get("schema_version", 1)}
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read profile {profile_id}: {exc}") from exc

    def list_profiles(self) -> list[dict]:
        if not self.root.exists():
            return []
        entries = [self._entry(path.name) for path in self.root.iterdir()
                   if _PROFILE_ID.fullmatch(path.name) and path.is_dir()
                   and (path / "metadata.json").exists()]
        return sorted(entries, key=lambda entry: (entry["name"].casefold(), entry["id"]))

    def create(self, name: str, **kwargs) -> dict:
        """Create and select a blank profile; never inherit guest calibration."""
        name = self._name(name)
        if any(entry["name"].casefold() == name.casefold() for entry in self.list_profiles()):
            raise ValueError("A profile with that name already exists")
        
        pen_trigger = kwargs.get("pen_trigger", kwargs.get("trigger_mode", "space"))
        preferred_pen_finger = kwargs.get("preferred_pen_finger", "index")
        pinch_pair = tuple(kwargs.get("pinch_pair", ("thumb", "index")))
        if pen_trigger == "pinch" and preferred_pen_finger in pinch_pair:
            raise ValueError("Pinch trigger conflicts with pen finger (thumb or index)")

        profile_id = uuid4().hex
        folder = self._path(profile_id)
        folder.mkdir(parents=True, exist_ok=False)
        profile = PersonalProfile(name=name, **kwargs)
        ProfileStorage(folder / PROFILE_FILENAME).save(profile)
        _write_json(folder / "metadata.json", {
            "schema_version": PROFILE_SCHEMA_VERSION, "id": profile_id, "name": name,
            "created_at": time.time(), "updated_at": time.time(),
        })
        return self.select(profile_id)

    def rename(self, profile_id: str, new_name: str) -> dict:
        new_name = self._name(new_name)
        if any(entry["name"].casefold() == new_name.casefold() and entry["id"] != profile_id for entry in self.list_profiles()):
            raise ValueError("A profile with that name already exists")
        folder = self._path(profile_id)
        storage = ProfileStorage(folder / PROFILE_FILENAME)
        storage.backup()
        profile = storage.load()
        profile = replace(profile, name=new_name, updated_at=time.time())
        storage.save(profile)
        meta_path = folder / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["name"] = new_name
        meta["updated_at"] = time.time()
        _write_json(meta_path, meta)
        return self._entry(profile_id)

    def delete(self, profile_id: str) -> bool:
        folder = self._path(profile_id)
        if not folder.exists():
            return False
        import shutil
        shutil.rmtree(folder)
        if self.selection_path.exists():
            try:
                data = json.loads(self.selection_path.read_text(encoding="utf-8"))
                if data.get("active_id") == profile_id:
                    self.selection_path.unlink(missing_ok=True)
            except Exception:
                pass
        return True

    def export_profile(self, profile_id: str, output_path: str | Path | None = None) -> Path:
        folder = self._path(profile_id)
        if not folder.is_dir():
            raise ValueError("Unknown profile")
        import zipfile
        if output_path is None:
            output_path = folder.parent / f"{profile_id}.zip"
        else:
            output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in folder.rglob("*"):
                if file_path.is_file():
                    # Rule: only export .json files (profiles, metadata, calibrations)
                    if file_path.suffix.lower() != ".json":
                        continue
                    arcname = file_path.relative_to(folder)
                    zf.write(file_path, arcname)
        return output_path

    def import_profile(self, zip_path: str | Path) -> dict:
        zip_path = Path(zip_path)
        if not zip_path.is_file():
            raise ValueError("Import file not found")
        import zipfile
        
        # Hardened zip inspection before any extraction or disk write
        with zipfile.ZipFile(zip_path, "r") as zf:
            infolist = zf.infolist()
            if len(infolist) > 100:
                raise ValueError("Zip contains too many entries (max 100)")
            total_uncompressed = sum(m.file_size for m in infolist)
            if total_uncompressed > 50 * 1024 * 1024:
                raise ValueError("Zip uncompressed size exceeds 50 MB limit")
            
            for member in infolist:
                # 1. Path traversal check (.. or absolute)
                fn = member.filename
                if ".." in fn or fn.startswith("/") or fn.startswith("\\") or Path(fn).is_absolute():
                    raise ValueError(f"Zip contains invalid or path-traversal entry: {fn}")
                # 2. Symlink check
                mode = member.external_attr >> 16
                if mode and ((mode & 0o170000) == 0o120000):
                    raise ValueError(f"Zip contains symlink: {fn}")
                # 3. Only JSON files allowed (ignore directories)
                if not member.is_dir():
                    if not fn.lower().endswith(".json"):
                        raise ValueError(f"Zip contains non-JSON file: {fn}")

            # 4. Schema validation before extracting or writing to disk
            names = [m.filename for m in infolist]
            if PROFILE_FILENAME not in names:
                raise ValueError("Zip archive missing personal-profile.json")
            try:
                prof_bytes = zf.read(PROFILE_FILENAME)
                prof_data = json.loads(prof_bytes.decode("utf-8"))
                validated_prof = PersonalProfile.from_dict(prof_data)
            except Exception as exc:
                raise ValueError(f"Invalid profile schema in zip: {exc}") from exc

            if "metadata.json" in names:
                try:
                    meta_bytes = zf.read("metadata.json")
                    meta_data = json.loads(meta_bytes.decode("utf-8"))
                    if not isinstance(meta_data, dict):
                        raise ValueError("metadata.json must be a JSON object")
                except Exception as exc:
                    raise ValueError(f"Invalid metadata in zip: {exc}") from exc

            # 5. Extract safely to freshly generated profile_id directory
            new_id = uuid4().hex
            folder = self._path(new_id)
            folder.mkdir(parents=True, exist_ok=False)
            try:
                for member in infolist:
                    if not member.is_dir():
                        zf.extract(member, folder)
                
                prof_path = folder / PROFILE_FILENAME
                name = validated_prof.name
                meta_path = folder / "metadata.json"
                meta = {
                    "schema_version": PROFILE_SCHEMA_VERSION,
                    "id": new_id,
                    "name": name,
                    "imported_at": time.time(),
                }
                _write_json(meta_path, meta)
                existing_names = {p["name"].casefold() for p in self.list_profiles() if p["id"] != new_id}
                if name.casefold() in existing_names:
                    name = f"{name} (Imported)"
                    meta["name"] = name
                    _write_json(meta_path, meta)
                validated_prof = replace(validated_prof, name=name, schema_version=PROFILE_SCHEMA_VERSION, updated_at=time.time())
                ProfileStorage(prof_path).save(validated_prof)
                return self.select(new_id)
            except Exception:
                import shutil
                shutil.rmtree(folder, ignore_errors=True)
                raise

    def select(self, profile_id: str) -> dict:
        entry = self._entry(profile_id)
        _write_json(self.selection_path, {"schema_version": 1, "active_id": entry["id"]})
        return entry

    @property
    def active(self) -> dict | None:
        if not self.selection_path.exists():
            return None
        try:
            data = json.loads(self.selection_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") not in (1, 2, 3):
                raise ValueError("Unsupported profile library format")
            return self._entry(data.get("active_id"))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read selected profile: {exc}") from exc

    def folder(self, profile_id: str) -> Path:
        self._entry(profile_id)
        return self._path(profile_id)


class ProfileStorage:
    """Loads, saves, and migrates personal profiles."""

    DEFAULT_PATH = PROJECT_ROOT / "airwrite-personal-profile.json"
    LEGACY_SETUP = PROJECT_ROOT / "my_setup.json"
    LEGACY_CONFIG = PROJECT_ROOT / "airwrite-config.json"

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else self.DEFAULT_PATH
        # Only the original guest profile may inherit original guest settings.
        # Missing or damaged named profiles must not read another user's files.
        self._allow_legacy = path is None

    def backup(self) -> Path | None:
        if self.path.exists():
            bak_path = self.path.with_name(self.path.name + ".bak")
            bak_path.write_bytes(self.path.read_bytes())
            return bak_path
        return None

    def rollback(self) -> bool:
        bak_path = self.path.with_name(self.path.name + ".bak")
        if bak_path.exists():
            self.path.write_bytes(bak_path.read_bytes())
            return True
        return False

    def delete_all_samples(self) -> int:
        recordings_dir = self.path.parent / "recordings"
        deleted = 0
        if recordings_dir.exists():
            for f in recordings_dir.glob("*.json"):
                f.unlink()
                deleted += 1
        prof = self.load()
        prof = replace(prof, keep_samples=False, training_trial_ids=(), validation_trial_ids=(), updated_at=time.time())
        self.save(prof)
        return deleted

    def load(self) -> PersonalProfile:
        """Load the selected profile, migrating legacy formats. Returns default if none."""
        if self.path.exists():
            try:
                profile = PersonalProfile.load(self.path)
                profile._validate()
                return profile
            except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
                # Corrupt profile: keep previous working settings, do not silently overwrite.
                migrated = self._migrate_legacy()
                if migrated is not None:
                    return migrated
                raise ValueError(f"Profile load failed: {exc}") from exc
        migrated = self._migrate_legacy()
        if migrated is not None:
            return migrated
        return PersonalProfile(name="default", created_at=time.time(), updated_at=time.time())

    def save(self, profile: PersonalProfile) -> None:
        """Atomically save a versioned profile with backup."""
        self.backup()
        profile = replace(profile, updated_at=time.time(), schema_version=PROFILE_SCHEMA_VERSION)
        if profile.created_at == 0.0:
            profile = replace(profile, created_at=profile.updated_at)
        profile._validate()
        _write_json(self.path, profile.to_dict())

    def _migrate_legacy(self) -> PersonalProfile | None:
        """Migrate my_setup.json or airwrite-config.json into a PersonalProfile."""
        if not self._allow_legacy:
            return None
        setup_path = self.LEGACY_SETUP if self.LEGACY_SETUP.exists() else self.LEGACY_CONFIG
        if not setup_path.exists():
            return None
        try:
            data = json.loads(setup_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            raise ValueError("Legacy setup must contain a JSON object")
        reach_box = tuple(float(v) for v in data.get("reach_box", (0.15, 0.15, 0.85, 0.85)))
        from core.personalization import MovementSummary
        ns = MovementSummary(
            stationary_rms_px=float(data.get("rms_jitter", 0.0)),
            sample_count=int(data.get("sample_count", 0)),
        )
        profile = PersonalProfile(
            schema_version=PROFILE_SCHEMA_VERSION,
            name=str(data.get("name", "migrated")),
            hand="Right",
            index_only=True,
            reach_box=reach_box,
            min_cutoff=float(data.get("min_cutoff", 1.0)),
            beta=float(data.get("beta", 0.02)),
            d_cutoff=float(data.get("d_cutoff", 1.0)),
            trigger_mode=str(data.get("trigger_mode", "space")),
            canvas_width=int(data.get("canvas_width", 960)),
            canvas_height=int(data.get("canvas_height", 640)),
            noise_summary=ns,
        )
        profile._validate()
        return profile

    def _recording_path(self, trial_id: str, directory: str | Path | None) -> Path:
        if not isinstance(trial_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", trial_id):
            raise ValueError("Invalid recording ID")
        folder = Path(directory) if directory is not None else self.path.parent / "recordings"
        return folder / f"{trial_id}.json"

    def export_recording(self, trial_id: str, samples: list[dict],
                         directory: str | Path | None = None) -> Path:
        """Export a practice recording as JSON (explicit user action). Camera
        video/images are never saved by default."""
        path = self._recording_path(trial_id, directory)
        payload = {"trial_id": trial_id, "samples": samples, "exported_at": time.time()}
        _write_json(path, payload)
        return path

    def delete_recording(self, trial_id: str, directory: str | Path | None = None) -> bool:
        path = self._recording_path(trial_id, directory)
        if path.exists():
            path.unlink()
            return True
        return False
