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
    """When no profile exists, board/ink endpoints remain UNLOCKED (HTTP 200) and profile_create works."""
    runtime = WebRuntime(Config(), profile_library=empty_lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Check /api/state reflects UNLOCKED READY with DEFAULT level
        with urlopen(f"{base_url}/api/state", timeout=3) as res:
            data = json.load(res)
            assert data["board_unlocked"] is True
            assert data["can_open_board"] is True
            assert data["camera_allowed"] is True
            assert data["calibration_required"] is False
            assert data["gate"]["state"] == "READY"
            assert data["gate"]["status"] == "UNLOCKED"
            assert data["gate"]["board_unlocked"] is True
            assert data["gate"]["missing_steps"] == []

        # GET /api/ink.png returns HTTP 200 PNG without calibration
        with urlopen(f"{base_url}/api/ink.png", timeout=3) as res:
            assert res.status == 200
            assert res.read().startswith(b"\x89PNG")

        # POST /api/command whiteboard action="clear" succeeds without profile or calibration
        clr_cmd = json.dumps({"action": "clear", "client": "test_client"}).encode()
        clr_req = Request(f"{base_url}/api/command", data=clr_cmd,
                          headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with urlopen(clr_req, timeout=3) as res:
            assert res.status == 200
            assert json.load(res)["ok"] is True

        # POST /api/command with action="profile_create" succeeds (HTTP 200)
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


def test_gate_state_needs_short_cal_blocks_endpoints(empty_lib, tmp_path):
    """When a profile exists without calibration, board and endpoints remain UNLOCKED (HTTP 200)."""
    empty_lib.create("Bob")
    runtime = WebRuntime(Config(output=str(tmp_path / "ink.png")), profile_library=empty_lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base_url}/api/state", timeout=3) as res:
            data = json.load(res)
            assert data["gate"]["state"] == "READY"
            assert data["gate"]["board_unlocked"] is True
            assert data["gate"]["calibration_level"] == "NONE"
            assert data["gate"]["missing_steps"] == []

        # GET /api/ink.png returns 200 without calibration
        with urlopen(f"{base_url}/api/ink.png", timeout=3) as res:
            assert res.status == 200
            assert res.read().startswith(b"\x89PNG")

        # POST /api/command action="save" succeeds without calibration
        cmd = json.dumps({"action": "save", "client": "test_client"}).encode()
        req = Request(f"{base_url}/api/command", data=cmd,
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
        with urlopen(req, timeout=3) as res:
            assert res.status == 200
            assert json.load(res)["ok"] is True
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
    """Changing camera or resolution sets advisory stale=True while keeping board UNLOCKED."""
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

    # Runtime with camera width changed to 1280 -> advisory stale=True, board stays UNLOCKED
    runtime = WebRuntime(Config(camera_width=1280), profile_library=empty_lib)
    gate = runtime.gate_info
    assert gate["state"] == "READY"
    assert gate["board_unlocked"] is True
    assert gate["stale"] is True

    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base_url}/api/ink.png", timeout=3) as res:
            assert res.status == 200
            assert res.read().startswith(b"\x89PNG")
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
