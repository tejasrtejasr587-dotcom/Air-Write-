"""Tests for Step 7A: Profile Management & Access Gate (HTTP 423 enforcement).

Verifies:
1. NO_PROFILE gate state locks endpoints (HTTP 423 with state, missing_steps, reason).
2. NEEDS_SHORT_CAL gate state locks endpoints (HTTP 423).
3. Passed short calibration unlocks READY state (HTTP 200).
4. Camera/mode fingerprint mismatch marks STALE and locks back to NEEDS_SHORT_CAL (HTTP 423).
5. Profile CRUD: create, rename, delete.
6. Profile backup and rollback.
7. Profile export to .zip and import from .zip (local only, no images/video).
8. Assisted mode tagging and precision restriction.
9. Delete-all samples purges recordings and disables keep_samples.
"""
from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest

from airwrite.config import Config
from airwrite.web import WebRuntime, make_server
from core.personalization import PersonalProfile
from core.profile_storage import ProfileLibrary, ProfileStorage, PROFILE_FILENAME


@pytest.fixture
def empty_lib(tmp_path):
    return ProfileLibrary(tmp_path / "profiles")


def test_gate_state_no_profile_blocks_endpoints(empty_lib):
    """When no profile exists, gate is NO_PROFILE and drawing endpoints return HTTP 423."""
    runtime = WebRuntime(Config(), profile_library=empty_lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Check /api/state reflects NO_PROFILE
        with urlopen(f"{base_url}/api/state", timeout=3) as res:
            data = json.load(res)
            assert data["gate"]["state"] == "NO_PROFILE"
            assert "create_profile" in data["gate"]["missing_steps"]

        # GET /api/ink.png must return HTTP 423 Locked
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base_url}/api/ink.png", timeout=3)
        assert exc_info.value.code == 423
        body = json.loads(exc_info.value.read().decode())
        assert body["state"] == "NO_PROFILE"
        assert "create_profile" in body["missing_steps"]

        # POST /api/command with action="start" must return HTTP 423
        cmd = json.dumps({"action": "start", "client": "test_client"}).encode()
        req = Request(f"{base_url}/api/command", data=cmd,
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req, timeout=3)
        assert exc_info.value.code == 423
        body = json.loads(exc_info.value.read().decode())
        assert body["state"] == "NO_PROFILE"

        # POST /api/command with action="profile_create" must NOT be blocked (HTTP 200)
        create_cmd = json.dumps({"action": "profile_create", "client": "test_client", "name": "Alice"}).encode()
        create_req = Request(f"{base_url}/api/command", data=create_cmd,
                             headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with urlopen(create_req, timeout=3) as res:
            assert json.load(res)["ok"]
        assert runtime.profile is not None
        assert runtime.profile["name"] == "Alice"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_gate_state_needs_short_cal_blocks_endpoints(empty_lib):
    """When a profile exists without calibration, gate is NEEDS_SHORT_CAL and endpoints return HTTP 423."""
    entry = empty_lib.create("Bob")
    runtime = WebRuntime(Config(), profile_library=empty_lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base_url}/api/state", timeout=3) as res:
            data = json.load(res)
            assert data["gate"]["state"] == "NEEDS_SHORT_CAL"
            assert "S0" in data["gate"]["missing_steps"]

        # GET /api/ink.png returns 423
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base_url}/api/ink.png", timeout=3)
        assert exc_info.value.code == 423
        body = json.loads(exc_info.value.read().decode())
        assert body["state"] == "NEEDS_SHORT_CAL"
        assert body["missing_steps"] == ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]

        # POST /api/command action="save" returns 423
        cmd = json.dumps({"action": "save", "client": "test_client"}).encode()
        req = Request(f"{base_url}/api/command", data=cmd,
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req, timeout=3)
        assert exc_info.value.code == 423
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_short_cal_unlocks_ready(empty_lib):
    """When short calibration is passed and fingerprint matches, gate is READY and endpoints succeed."""
    entry = empty_lib.create("Carol")
    folder = empty_lib.folder(entry["id"])
    prof = ProfileStorage(folder / PROFILE_FILENAME).load()
    prof = replace(prof, short_calibration={
        "passed": True,
        "timestamp": time.time(),
        "steps_completed": ["S0", "S1", "S2", "S3", "S4", "S5", "S6"],
        "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "fps": 30.0, "mode": "HAND"}
    })
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)

    runtime = WebRuntime(Config(), profile_library=empty_lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base_url}/api/state", timeout=3) as res:
            data = json.load(res)
            assert data["gate"]["state"] == "READY"
            assert data["gate"]["missing_steps"] == []

        # GET /api/ink.png succeeds (200 OK)
        with urlopen(f"{base_url}/api/ink.png", timeout=3) as res:
            assert res.status == 200
            assert res.read().startswith(b"\x89PNG")

        # POST /api/command with action="clear" succeeds (200 OK)
        cmd = json.dumps({"action": "clear", "client": "test_client"}).encode()
        req = Request(f"{base_url}/api/command", data=cmd,
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with urlopen(req, timeout=3) as res:
            assert res.status == 200
            assert json.load(res)["ok"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_fingerprint_mismatch_marks_stale_and_locks(empty_lib):
    """Changing camera or resolution creates a fingerprint mismatch, marking calibration STALE and locking."""
    entry = empty_lib.create("Dave")
    folder = empty_lib.folder(entry["id"])
    prof = ProfileStorage(folder / PROFILE_FILENAME).load()
    prof = replace(prof, short_calibration={
        "passed": True,
        "timestamp": time.time(),
        "steps_completed": ["S0", "S1", "S2", "S3", "S4", "S5", "S6"],
        "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "mode": "HAND"}
    })
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)

    # Runtime with camera width changed to 1280 (mismatch!)
    runtime = WebRuntime(Config(camera_width=1280), profile_library=empty_lib)
    gate = runtime.gate_info
    assert gate["state"] == "NEEDS_SHORT_CAL"
    assert gate["stale"] is True
    assert "recalibration_fingerprint_mismatch" in gate["missing_steps"]

    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base_url}/api/ink.png", timeout=3)
        assert exc_info.value.code == 423
        body = json.loads(exc_info.value.read().decode())
        assert body["stale"] is True
        assert "recalibration_fingerprint_mismatch" in body["missing_steps"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_profile_crud_rename_delete(empty_lib):
    """Test creating, renaming, and deleting profiles, including pinch conflict check."""
    # Pinch conflict: pen_finger="index" with pen_trigger="pinch"
    with pytest.raises(ValueError, match="Pinch trigger conflicts"):
        empty_lib.create("ConflictUser", pen_trigger="pinch", preferred_pen_finger="index")

    # Valid creation
    entry = empty_lib.create("OriginalName", handedness="Left", writing_language="en",
                             preferred_pen_finger="middle", pen_trigger="pinch")
    assert entry["name"] == "OriginalName"
    pid = entry["id"]

    # Rename
    renamed = empty_lib.rename(pid, "NewName")
    assert renamed["name"] == "NewName"
    prof = ProfileStorage(empty_lib.folder(pid) / PROFILE_FILENAME).load()
    assert prof.name == "NewName"

    # Duplicate name check
    with pytest.raises(ValueError, match="already exists"):
        empty_lib.create("NewName")

    # Delete
    assert empty_lib.delete(pid) is True
    assert not (empty_lib.root / pid).exists()
    assert len(empty_lib.list_profiles()) == 0


def test_profile_backup_and_rollback(empty_lib):
    """Saving profile creates a backup (.bak) and rollback restores exact previous contents."""
    entry = empty_lib.create("RollbackUser")
    folder = empty_lib.folder(entry["id"])
    storage = ProfileStorage(folder / PROFILE_FILENAME)

    prof1 = storage.load()
    initial_cutoff = prof1.min_cutoff

    # Change a setting and save
    prof2 = replace(prof1, min_cutoff=2.5)
    storage.save(prof2)

    bak_file = folder / f"{PROFILE_FILENAME}.bak"
    assert bak_file.is_file()

    # Verify current is updated
    assert storage.load().min_cutoff == 2.5

    # Rollback
    assert storage.rollback() is True
    assert storage.load().min_cutoff == initial_cutoff


def test_profile_export_and_import_zip(empty_lib, tmp_path):
    """Exporting a profile creates a zip with JSON data, strictly excluding image/video files; importing succeeds."""
    entry = empty_lib.create("ExportUser")
    folder = empty_lib.folder(entry["id"])
    
    # Intentionally add a dummy image and text file
    (folder / "dummy.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (folder / "notes.txt").write_text("personal notes", encoding="utf-8")

    zip_path = empty_lib.export_profile(entry["id"], tmp_path / "exported.zip")
    assert zip_path.is_file()

    import zipfile
    with zipfile.ZipFile(zip_path, "r") as zf:
        namelist = zf.namelist()
        assert "metadata.json" in namelist
        assert PROFILE_FILENAME in namelist
        # Verify rule: NEVER export frames or images
        assert not any(name.endswith(".png") or name.endswith(".jpg") for name in namelist)

    # Import into a separate library
    other_lib = ProfileLibrary(tmp_path / "other_library")
    imported_entry = other_lib.import_profile(zip_path)
    assert imported_entry["id"] != entry["id"]  # Unique stable ID
    assert "ExportUser" in imported_entry["name"]
    imported_prof = ProfileStorage(other_lib.folder(imported_entry["id"]) / PROFILE_FILENAME).load()
    assert imported_prof.name == imported_entry["name"]


def test_assisted_mode_tagging_and_restrictions(empty_lib):
    """Assisted mode tags profile as ASSISTED and never unlocks FULL_CAL_DONE."""
    entry = empty_lib.create("AssistedUser")
    folder = empty_lib.folder(entry["id"])
    prof = ProfileStorage(folder / PROFILE_FILENAME).load()
    
    # Short cal passed under assisted mode
    prof = replace(prof, is_assisted=True, short_calibration={
        "passed": True,
        "timestamp": time.time(),
        "assisted": True,
        "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "mode": "HAND"}
    })
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)

    runtime = WebRuntime(Config(), profile_library=empty_lib)
    gate = runtime.gate_info
    assert gate["state"] == "READY"
    assert gate["assisted"] is True

    # Even if full_calibration reports passed, assisted profile cannot unlock FULL_CAL_DONE
    prof = replace(prof, full_calibration={"passed": True, "timestamp": time.time()})
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)
    runtime = WebRuntime(Config(), profile_library=empty_lib)
    gate = runtime.gate_info
    assert gate["state"] == "READY"
    assert gate["state"] != "FULL_CAL_DONE"


def test_delete_all_samples_purges_recordings(empty_lib):
    """delete_all_samples removes all saved recordings and sets keep_samples to False."""
    entry = empty_lib.create("SampleUser")
    folder = empty_lib.folder(entry["id"])
    recordings_dir = folder / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    (recordings_dir / "trial1.json").write_text("{}", encoding="utf-8")
    (recordings_dir / "trial2.json").write_text("{}", encoding="utf-8")

    storage = ProfileStorage(folder / PROFILE_FILENAME)
    prof = replace(storage.load(), keep_samples=True)
    storage.save(prof)

    deleted = storage.delete_all_samples()
    assert deleted == 2
    assert len(list(recordings_dir.glob("*.json"))) == 0
    assert storage.load().keep_samples is False
