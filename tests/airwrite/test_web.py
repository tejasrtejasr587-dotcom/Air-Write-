import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import cv2
import numpy as np
import pytest

from airwrite.config import Config
from airwrite.pen_controller import State
from airwrite.tracker import TrackResult, Reason
from airwrite.web import WebRuntime, make_server


@pytest.fixture(autouse=True)
def private_profile_library(tmp_path, monkeypatch):
    # Never read or write profiles in the developer's actual Airwrite library.
    monkeypatch.setattr("core.profile_storage.PROFILE_ROOT", tmp_path / "profiles")


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def send(runtime, action, client="one", **extra):
    runtime.command(dict(action=action, client=client, **extra))


def test_web_disconnect_ends_stroke_and_requires_fresh_trigger():
    clock = Clock()
    runtime = WebRuntime(Config(trigger_mode="space"), clock=clock)
    send(runtime, "start")
    session = runtime.session
    session.update(TrackResult(True, Reason.OK, (0.3, 0.4), 0.2, 1, 0), False)
    session.update(TrackResult(True, Reason.OK, (0.3, 0.4), 0.2, 1, 0.033), True)
    assert session.pen.state == State.WRITING
    clock.now = 0.751
    runtime.check_browser()
    assert not runtime.enabled and not runtime.space_held
    assert session.pen.state == State.PAUSED and session.canvas.active is None
    send(runtime, "start")
    session.update(TrackResult(True, Reason.OK, (0.7, 0.4), 0.2, 1, 1), True)
    assert session.pen.state == State.HOVER


def test_web_single_controller_and_heartbeat():
    clock = Clock()
    runtime = WebRuntime(Config(), clock=clock)
    send(runtime, "start")
    with pytest.raises(PermissionError):
        send(runtime, "space", client="two", held=True)
    clock.now = 0.6
    send(runtime, "heartbeat")
    clock.now = 1
    runtime.check_browser()
    assert runtime.enabled
    clock.now = 1.5
    send(runtime, "start", client="two")
    assert runtime.owner == "two"


def test_local_profiles_keep_attempts_settings_and_exports_separate():
    from pathlib import Path
    clock = Clock()
    runtime = WebRuntime(Config(), clock=clock)
    send(runtime, "profile_create", name="Writer A")
    first = runtime.profile.copy()
    directory = Path(first["folder"])
    send(runtime, "settings", beta=0.04)
    send(runtime, "start")
    runtime.camera_ready = True
    send(runtime, "practice_start")
    with pytest.raises(ValueError, match="stop the camera"):
        send(runtime, "profile_create", name="Writer B")
    runtime._observe_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 1, 1))
    send(runtime, "space", held=True)
    runtime._observe_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 1, 1.03))
    send(runtime, "space", held=False)
    # An unfinished, observed trial survives exiting and re-entering.
    send(runtime, "practice_exit")
    send(runtime, "practice_start")
    assert runtime.snapshot()["practice"]["can_save"]
    send(runtime, "practice_save")
    assert runtime.practice.saved_count == 1
    record, = (directory / "recordings").glob("*.json")
    observed = json.loads(record.read_text(encoding="utf-8"))
    assert observed["landmark"] == 8 and observed["target"]["id"] == "symbols:dot"
    assert any(sample["writing"] and sample["raw_xy"] == [0.5, 0.5] for sample in observed["samples"])
    send(runtime, "practice_exit")
    send(runtime, "stop")
    send(runtime, "save")
    assert len(list((directory / "exports").glob("*.png"))) == 1

    send(runtime, "profile_create", name="Writer B")
    second_directory = Path(runtime.profile["folder"])
    assert second_directory != directory
    assert runtime.practice.saved_count == 0 and runtime.config.beta != 0.04
    assert not list((second_directory / "recordings").glob("*.json"))
    with pytest.raises(ValueError, match="active profile changed"):
        send(runtime, "save", profile_id=first["id"])
    send(runtime, "profile_select", id=first["id"])
    reopened = WebRuntime(Config(), clock=clock)
    assert reopened.profile == first and reopened.practice.saved_count == 1
    assert Path(reopened.config.setup_file).parent == directory
    assert reopened.config.beta == 0.04
    send(reopened, "start")
    reopened.camera_ready = True
    send(reopened, "practice_start")
    assert reopened.snapshot()["practice"]["finished"]
    send(reopened, "practice_next")
    assert reopened.snapshot()["practice"]["index"] == 1


def test_web_calibration_and_png(tmp_path):
    config = Config(setup_file=str(tmp_path / "my_setup.json"), output=str(tmp_path / "ink.png"))
    runtime = WebRuntime(config)
    send(runtime, "profile_create", name="CalInkUser")
    runtime.calibration_command({"action": "begin", "client": "one"})
    runtime.calibration.on_camera_opened()
    runtime.calibration.on_first_frame()
    for n in range(61):
        runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.5, n / 30))
    for n in range(20):
        runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.2 if n % 2 else 0.7, 0.1 if n % 3 else 0.8), 0.2, 0.5, (61 + n) / 30))
    runtime.calibration_command({"action": "next", "client": "one"})
    runtime.calibration_command({"action": "apply", "client": "one"})
    assert runtime.config.reach_box == pytest.approx((0.2, 0.1, 0.7, 0.8))
    assert runtime.gate_info["state"] == "READY"
    assert runtime.gate_info["calibration_level"] == "BASIC"
    assert runtime.session.pen.require_fresh_trigger
    runtime.session.canvas.start()
    runtime.session.canvas.append((40, 40))
    send(runtime, "save")
    image = cv2.imdecode(np.frombuffer(runtime.png(), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (640, 960, 3) and np.all(image[40, 40] < 255)
    assert len(list((tmp_path / "profiles").rglob("ink-*.png"))) == 1


def test_preview_cache_and_bitmap_free_poll(monkeypatch):
    runtime = WebRuntime(Config(), clock=Clock())
    runtime.enabled = runtime.camera_ready = True
    runtime.frame = np.zeros((480,640,3),np.uint8)
    def unexpected(*args): raise AssertionError('unexpected bitmap encoding')
    with monkeypatch.context() as m:
        m.setattr(cv2,'imencode',unexpected)
        assert runtime.snapshot()['preview']['status'] == 'READY'
    jpeg = runtime.preview_jpeg()
    assert jpeg.startswith(b'\xff\xd8')
    with monkeypatch.context() as m:
        m.setattr(cv2,'imencode',unexpected)
        assert runtime.preview_jpeg() is jpeg
    runtime.enabled = False
    assert runtime.preview_jpeg() is None


def test_settings_end_active_stroke_and_validate():
    runtime = WebRuntime(Config())
    runtime.session.canvas.start()
    runtime.session.canvas.append((100, 100))
    send(runtime, "settings", trigger_mode="space", pen_finger="ring", mirror=True)
    assert runtime.config.trigger_mode == "space" and runtime.config.pen_finger == "ring"
    assert runtime.session.pen.require_fresh_trigger
    with pytest.raises(ValueError):
        send(runtime, "settings", pen_finger="invalid")
    assert runtime.config.pen_finger == "ring"


@pytest.fixture
def http_server(tmp_path):
    from core.profile_storage import ProfileLibrary, ProfileStorage, PROFILE_FILENAME
    from dataclasses import replace
    import time
    lib = ProfileLibrary(tmp_path / "web_test_profiles")
    entry = lib.create("WebTestUser")
    folder = lib.folder(entry["id"])
    prof = ProfileStorage(folder / PROFILE_FILENAME).load()
    prof = replace(prof, short_calibration={
        "passed": True,
        "timestamp": time.time(),
        "steps_completed": ["S0", "S1", "S2", "S3", "S4", "S5", "S6"],
        "fingerprint": {"camera_id": 0, "width": 640, "height": 480, "fps": 30.0, "mode": "HAND"}
    })
    ProfileStorage(folder / PROFILE_FILENAME).save(prof)
    runtime = WebRuntime(Config(), profile_library=lib)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield runtime, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_http_page_state_commands_and_image(http_server):
    runtime, url = http_server
    with urlopen(url, timeout=3) as response:
        assert b"Start camera" in response.read()
        assert response.headers["X-Frame-Options"] == "DENY"
    with urlopen(url + "/api/state", timeout=3) as response:
        state = json.load(response)
    assert state["state"] == "PAUSED" and state["preview"]["status"] == "OFF"
    assert state['ink'] == [] and 'canvas' not in state
    with urlopen(url + '/api/state?revision=' + state['ink_revision'], timeout=3) as response:
        assert json.load(response)['ink'] is None
    request = Request(url + "/api/command", data=json.dumps(dict(action="settings", client="one", trigger_mode="space")).encode(),
                      headers={"X-Airwrite": "1", "Content-Type": "application/json"})
    with urlopen(request, timeout=3) as response:
        assert json.load(response)["ok"]
    assert runtime.config.trigger_mode == "space"
    with urlopen(url + "/api/ink.png", timeout=3) as response:
        assert response.read().startswith(b"\x89PNG")


def test_http_rejects_cross_origin_and_untrusted_host(http_server):
    runtime, url = http_server
    for headers in ({}, {"X-Airwrite": "1", "Origin": "https://example.com"},
                    {"X-Airwrite": "1", "Host": "example.com"}):
        request = Request(url + "/api/command", data=b'{"action":"start","client":"one"}', headers=headers)
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=3)
        assert error.value.code == 403
    assert not runtime.enabled


def test_camera_failure_is_reported_without_breaking_server():
    seen = threading.Event()
    def failed_detector(_config):
        seen.set()
        raise RuntimeError("Test device unavailable")
    runtime = WebRuntime(Config(), detector_factory=failed_detector)
    send(runtime, "start")
    runtime.start()
    assert seen.wait(timeout=2)
    runtime.close()
    assert not runtime.enabled and runtime.session.pen.state == State.PAUSED
    assert "Test device unavailable" in runtime.snapshot()["error"]
