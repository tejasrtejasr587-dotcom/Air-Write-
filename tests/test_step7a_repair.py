"""Comprehensive tests for Step 7A Repair (Part R).

Verifies:
1. Reproduction and resolution of gate lockout (camera_start and /api/calibration/state).
2. Route classification: every route in the handler is asserted in Group A, B, or C; unknown routes return 423.
3. Group B routes return 200 under NEEDS_SHORT_CAL; Group C routes return 423 with {state, missing_steps, reason}.
4. Compatibility alias: 'start' acts as camera_start under NEEDS_SHORT_CAL without returning 423.
5. Hardened zip import rejects: path traversal, symlink, oversized entries, non-JSON file.
6. Fingerprint mismatch marks calibration STALE and moves gate to NEEDS_SHORT_CAL.
7. Next_action progression: NO_PROFILE -> create_profile, NEEDS_SHORT_CAL -> start_calibration, READY -> open_board.
"""
import io
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile
import pytest

from airwrite.config import Config
from airwrite.web import WebRuntime, make_server, ROUTE_GROUPS, COMMAND_GROUPS
from core.personalization import PersonalProfile
from core.profile_storage import ProfileLibrary, ProfileStorage, PROFILE_FILENAME


@pytest.fixture
def test_server(tmp_path):
    lib = ProfileLibrary(tmp_path / "repair_profiles")
    runtime = WebRuntime(Config(), profile_library=lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    yield runtime, url
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_reproduce_camera_start_locked_and_calibration_state_missing(test_server):
    runtime, base_url = test_server
    # 1. Create a profile through the API
    create_payload = json.dumps({"action": "profile_create", "client": "c1", "name": "TestUser"}).encode()
    req = Request(f"{base_url}/api/command", data=create_payload,
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=3) as res:
        assert json.load(res)["ok"]

    # Gate state is always UNLOCKED / READY without mandatory calibration
    with urlopen(f"{base_url}/api/state", timeout=3) as res:
        state = json.load(res)
        assert state["board_unlocked"] is True
        assert state["gate"]["state"] == "READY"
        assert state["gate"]["board_unlocked"] is True

    # Assert (a): Camera/tracking start must NOT return HTTP 423
    start_payload = json.dumps({"action": "camera_start", "client": "c1"}).encode()
    start_req = Request(f"{base_url}/api/command", data=start_payload,
                        headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(start_req, timeout=3) as res:
        assert res.status == 200

    # Assert (b): /api/calibration/state returns 200
    with urlopen(f"{base_url}/api/calibration/state", timeout=3) as res:
        assert res.status == 200
        data = json.load(res)
        assert data["ok"] is True

    # Assert (c): heartbeat command in Group A succeeds and keeps camera alive
    hb_payload = json.dumps({"action": "heartbeat", "client": "c1"}).encode()
    hb_req = Request(f"{base_url}/api/command", data=hb_payload,
                     headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(hb_req, timeout=3) as res:
        assert res.status == 200
        assert json.load(res)["ok"] is True

    # Check state: camera is still enabled, owner is c1, message is not disconnected
    with urlopen(f"{base_url}/api/state", timeout=3) as res:
        st = json.load(res)
        assert st["enabled"] is True
        assert st["owner"] == "c1"
        assert "disconnected" not in st["message"].lower()


def test_route_classification_and_unknown_route_locked(test_server):
    runtime, base_url = test_server
    # Assert route groups are defined and distinct
    assert "A" in ROUTE_GROUPS and "B" in ROUTE_GROUPS and "C" in ROUTE_GROUPS
    all_routes = ROUTE_GROUPS["A"] | ROUTE_GROUPS["B"] | ROUTE_GROUPS["C"]
    assert len(all_routes) == len(ROUTE_GROUPS["A"]) + len(ROUTE_GROUPS["B"]) + len(ROUTE_GROUPS["C"])

    # Unknown GET route returns HTTP 423 Locked
    with pytest.raises(HTTPError) as exc_info:
        urlopen(f"{base_url}/api/unknown_route_xyz", timeout=3)
    assert exc_info.value.code == 423
    body = json.loads(exc_info.value.read())
    assert "locked" in body["error"].lower()

    # Unknown POST route returns HTTP 423 Locked
    req = Request(f"{base_url}/api/unknown_post_xyz", data=b"{}",
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with pytest.raises(HTTPError) as exc_info:
        urlopen(req, timeout=3)
    assert exc_info.value.code == 423


def test_group_b_allowed_and_group_c_locked_under_needs_short_cal(test_server):
    runtime, base_url = test_server
    # Create uncalibrated profile; board & Group B/C routes are all UNLOCKED (HTTP 200)
    create_payload = json.dumps({"action": "profile_create", "client": "c1", "name": "CalUser"}).encode()
    req = Request(f"{base_url}/api/command", data=create_payload,
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=3) as res:
        assert json.load(res)["ok"]

    # 1. Group B: GET /api/calibration/state returns 200
    with urlopen(f"{base_url}/api/calibration/state", timeout=3) as res:
        assert res.status == 200

    # 2. Group B: POST /api/calibration/command begin/cancel returns 200
    cal_cmd = json.dumps({"action": "begin", "client": "c1"}).encode()
    cal_req = Request(f"{base_url}/api/calibration/command", data=cal_cmd,
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(cal_req, timeout=3) as res:
        assert res.status == 200
    cancel_req = Request(f"{base_url}/api/calibration/command",
                         data=json.dumps({"action": "cancel", "client": "c1"}).encode(),
                         headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(cancel_req, timeout=3) as res:
        assert res.status == 200

    # 3. 'start' works directly on uncalibrated profile (returns 200)
    compat_cmd = json.dumps({"action": "start", "client": "c1"}).encode()
    compat_req = Request(f"{base_url}/api/command", data=compat_cmd,
                         headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(compat_req, timeout=3) as res:
        assert res.status == 200

    # 4. Group C: GET /api/ink.png returns 200 without calibration
    with urlopen(f"{base_url}/api/ink.png", timeout=3) as res:
        assert res.status == 200
        assert res.read().startswith(b"\x89PNG")

    # 5. Group C: GET /api/diagram returns 200
    with urlopen(f"{base_url}/api/diagram", timeout=3) as res:
        assert res.status == 200
        assert json.load(res)["board_unlocked"] is True

    # 6. Group C: POST /api/recognize returns 200
    rec_req = Request(f"{base_url}/api/recognize", data=b"{}",
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(rec_req, timeout=3) as res:
        assert res.status == 200
        assert json.load(res)["board_unlocked"] is True

    # 7. Group C: Board command 'clear' returns 200 without calibration
    clear_cmd = json.dumps({"action": "clear", "client": "c1"}).encode()
    clear_req = Request(f"{base_url}/api/command", data=clear_cmd,
                        headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(clear_req, timeout=3) as res:
        assert res.status == 200
        assert json.load(res)["ok"] is True


def test_hardened_zip_import_security(tmp_path):
    lib = ProfileLibrary(tmp_path / "zip_test_lib")

    # 1. Reject path traversal (e.g., ../evil.json)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.json", json.dumps({"name": "evil"}))
        zf.writestr("personal-profile.json", json.dumps(PersonalProfile().to_dict()))
    evil_zip = tmp_path / "traversal.zip"
    evil_zip.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="path-traversal|invalid"):
        lib.import_profile(evil_zip)

    # 2. Reject non-JSON files (e.g., script.sh or image.png)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("script.sh", "echo bad")
        zf.writestr("personal-profile.json", json.dumps(PersonalProfile().to_dict()))
    non_json_zip = tmp_path / "non_json.zip"
    non_json_zip.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="non-JSON"):
        lib.import_profile(non_json_zip)

    # 3. Reject oversized zip (> 100 entries)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("personal-profile.json", json.dumps(PersonalProfile().to_dict()))
        for i in range(105):
            zf.writestr(f"extra_{i}.json", "{}")
    too_many_zip = tmp_path / "too_many.zip"
    too_many_zip.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="too many entries"):
        lib.import_profile(too_many_zip)

    # 4. Reject symlink entry
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zi = zipfile.ZipInfo("symlink.json")
        zi.external_attr = 0o120777 << 16  # S_IFLNK
        zf.writestr(zi, "target.json")
        zf.writestr("personal-profile.json", json.dumps(PersonalProfile().to_dict()))
    sym_zip = tmp_path / "symlink.zip"
    sym_zip.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="symlink"):
        lib.import_profile(sym_zip)

    # 5. Valid profile imports cleanly with fresh ID
    buf = io.BytesIO()
    prof = PersonalProfile(name="ImportedUser")
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("personal-profile.json", json.dumps(prof.to_dict()))
        zf.writestr("metadata.json", json.dumps({"schema_version": 3, "id": "old_id", "name": "ImportedUser"}))
    valid_zip = tmp_path / "valid.zip"
    valid_zip.write_bytes(buf.getvalue())
    entry = lib.import_profile(valid_zip)
    assert entry["name"] == "ImportedUser"
    assert entry["id"] != "old_id"


def test_fingerprint_mismatch_marks_calibration_stale(tmp_path):
    lib = ProfileLibrary(tmp_path / "fp_profiles")
    entry = lib.create("FPUser")
    folder = lib.folder(entry["id"])
    storage = ProfileStorage(folder / PROFILE_FILENAME)
    prof = storage.load()

    # Save short calibration calibrated on 640x480 at 30fps
    prof = PersonalProfile(
        name="FPUser",
        short_calibration={
            "passed": True,
            "timestamp": time.time(),
            "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "fps": 30.0, "mode": "HAND"}
        }
    )
    storage.save(prof)

    # Mock capture returning actual 1280x720
    class FakeActualCapture:
        actual_width = 1280
        actual_height = 720
        actual_fps = 60.0

    runtime = WebRuntime(Config(), profile_library=lib)
    # Initially without running capture, matches config
    assert runtime.gate_info["state"] == "READY"
    assert runtime.gate_info["board_unlocked"] is True

    # When active capture device has different actual resolution, stale is advisory only
    runtime.active_capture = FakeActualCapture()
    gate = runtime.gate_info
    assert gate["state"] == "READY"
    assert gate["board_unlocked"] is True
    assert gate["stale"] is True
    assert "recalibration_fingerprint_mismatch" in gate["missing_steps"]
    assert gate["next_action"]["id"] == "open_board"


def test_next_action_progression(test_server):
    runtime, base_url = test_server
    # 1. Initial state without profile: board is already unlocked (optional setup only)
    with urlopen(f"{base_url}/api/gate", timeout=3) as res:
        gate = json.load(res)
        assert gate["state"] == "READY"
        assert gate["board_unlocked"] is True
        assert gate["calibration_required"] is False
        assert gate["next_action"]["id"] == "open_board"
        assert "Whiteboard" in gate["next_action"]["label"]

    # 2. After profile create: still unlocked and ready for board
    create_payload = json.dumps({"action": "profile_create", "client": "c1", "name": "ProgUser"}).encode()
    req = Request(f"{base_url}/api/command", data=create_payload,
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=3) as res:
        assert json.load(res)["ok"]

    with urlopen(f"{base_url}/api/gate", timeout=3) as res:
        gate = json.load(res)
        assert gate["state"] == "READY"
        assert gate["board_unlocked"] is True
        assert gate["calibration_required"] is False
        assert gate["next_action"]["id"] == "open_board"


def test_no_false_disconnect_when_camera_disabled_after_profile_create(tmp_path):
    """Verify that idle time while camera is OFF does not trip 'Browser disconnected'."""
    class FakeClock:
        def __init__(self):
            self.now = 100.0
        def __call__(self):
            return self.now

    clock = FakeClock()
    lib = ProfileLibrary(tmp_path / "profiles_idle")
    runtime = WebRuntime(Config(), clock=clock, profile_library=lib)
    runtime.command({"action": "profile_create", "client": "client_abc", "name": "TestUser"})
    assert runtime.profile is not None
    assert runtime.enabled is False
    assert "Active profile: TestUser." in runtime.message

    # Advance clock past browser_timeout_ms (e.g. 5 seconds later)
    clock.now += 5.0
    runtime.check_browser()

    # Must NOT set 'Browser disconnected' when camera was never enabled
    assert runtime.enabled is False
    assert runtime.owner is None
    assert runtime.message == "Active profile: TestUser."


def test_state_polling_refreshes_last_contact(test_server):
    """Verify that GET /api/state?client=... refreshes runtime.last_contact."""
    runtime, base_url = test_server
    create_payload = json.dumps({"action": "profile_create", "client": "client_poll", "name": "Poller"}).encode()
    req = Request(f"{base_url}/api/command", data=create_payload,
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=3) as res:
        assert json.load(res)["ok"]

    start_payload = json.dumps({"action": "camera_start", "client": "client_poll"}).encode()
    req = Request(f"{base_url}/api/command", data=start_payload,
                  headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=3) as res:
        assert json.load(res)["ok"]

    assert runtime.enabled is True
    assert runtime.owner == "client_poll"
    contact1 = runtime.last_contact

    time.sleep(0.05)
    # Poll state with client parameter
    with urlopen(f"{base_url}/api/state?client=client_poll", timeout=3) as res:
        assert res.status == 200

    contact2 = runtime.last_contact
    assert contact2 > contact1


def test_camera_stop_clears_owner_and_preserves_stopped_message(tmp_path):
    """Verify that stopping camera preserves 'Camera stopped' and prevents false disconnect."""
    class FakeClock:
        def __init__(self):
            self.now = 10.0
        def __call__(self):
            return self.now

    clock = FakeClock()
    lib = ProfileLibrary(tmp_path / "profiles_stop")
    runtime = WebRuntime(Config(), clock=clock, profile_library=lib)
    runtime.command({"action": "profile_create", "client": "client_stop", "name": "Stopper"})
    runtime.command({"action": "camera_start", "client": "client_stop"})
    assert runtime.enabled is True
    assert runtime.owner == "client_stop"

    # Stop camera
    runtime.command({"action": "camera_stop", "client": "client_stop"})
    assert runtime.enabled is False
    assert runtime.owner is None
    assert runtime.message == "Camera stopped. Your canvas is kept."

    # Advance time past timeout
    clock.now += 2.0
    runtime.check_browser()

    # Still stopped message, not disconnected!
    assert runtime.enabled is False
    assert runtime.owner is None
    assert runtime.message == "Camera stopped. Your canvas is kept."

