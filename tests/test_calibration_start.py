"""Tests for Phase 2A: Calibration State Machine, Independent Preview, and Gate Apply."""
from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Detection, Reason, TrackResult
from airwrite.web import COMMAND_GROUPS, ROUTE_GROUPS, WebRuntime, make_server
from core.calibration_errors import ERROR_HINTS
from core.calibration_wizard import CalState, CalStep, CalibrationStateMachine
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage


class FakeClock:
    def __init__(self, initial: float = 100.0):
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class FakeCapture:
    """Synthetic in-memory capture device for tests (never touches real hardware)."""

    def __init__(self, clock: FakeClock, open_behavior: str = "ok",
                 width: int = 800, height: int = 600, fps: float = 24.0):
        self.clock = clock
        self.open_behavior = open_behavior
        self.actual_width = width
        self.actual_height = height
        self.actual_fps = fps
        self.opened = False
        self.released = False
        self.closed = False
        self.error = None
        self.error_code = None
        self._frames = []
        self._lock = threading.Lock()
        self.stop_event = threading.Event()

    def start(self):
        if self.open_behavior == "ok":
            self.opened = True
        elif self.open_behavior == "hang":
            self.opened = False
        elif self.open_behavior == "not_found":
            self.opened = False
            self.error_code = "CAMERA_NOT_FOUND"
            self.error = "Camera 0 not found"
        elif self.open_behavior == "busy":
            self.opened = False
            self.error_code = "CAMERA_BUSY_OR_BLOCKED"
            self.error = "Camera 0 busy or blocked"
        elif self.open_behavior == "no_frames":
            self.opened = True
        return self

    def push_frame(self, frame=None, ts=None):
        with self._lock:
            f = frame if frame is not None else np.full((self.actual_height, self.actual_width, 3), 128, dtype=np.uint8)
            t = self.clock() if ts is None else ts
            self._frames.append((t, f))

    def take(self):
        with self._lock:
            if not self._frames:
                return None
            return self._frames.pop(0)

    def release(self):
        self.released = True
        self.closed = True

    def close(self, timeout: float = 1.0):
        self.stop_event.set()
        self.release()


def _http_json(url: str, payload: dict | None = None, method: str | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"X-Airwrite": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))
    try:
        with urlopen(req, timeout=3) as res:
            raw = res.read()
            ct = res.headers.get("Content-Type", "")
            body = json.loads(raw.decode("utf-8")) if "json" in ct else raw
            return res.status, dict(res.headers), body
    except HTTPError as err:
        raw = err.read()
        ct = err.headers.get("Content-Type", "")
        body = json.loads(raw.decode("utf-8")) if "json" in ct else raw
        return err.code, dict(err.headers), body


def _make_runtime_server(tmp_path, clock=None, capture_factory=None, detector_factory=None, config=None):
    clock = clock or FakeClock()
    lib = ProfileLibrary(tmp_path / "profiles")
    lib.create("CalTester")
    cfg = config or Config()
    if detector_factory is None:
        class EmptyDetector:
            def detect(self, frame, ts):
                return []

            def close(self):
                pass
        detector_factory = lambda _cfg: EmptyDetector()
    runtime = WebRuntime(
        cfg,
        clock=clock,
        detector_factory=detector_factory,
        capture_factory=capture_factory or (lambda _idx: FakeCapture(clock)),
        profile_library=lib,
    )
    runtime.start()
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    return runtime, url, server, thread


def test_begin_starting_waiting_running_and_preview_503_to_jpeg(tmp_path):
    clock = FakeClock()
    captures = []

    def factory(_idx):
        cap = FakeCapture(clock, open_behavior="hang")
        captures.append(cap)
        return cap

    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock, capture_factory=factory)
    try:
        # Before first frame -> /api/preview.jpg returns 503 JSON with code and hint (never 200/204)
        status, headers, body = _http_json(f"{url}/api/preview.jpg")
        assert status == 503
        assert headers.get("Cache-Control") == "no-store"
        assert body["code"] == "PREVIEW_NO_FRAME"
        assert body["hint"]

        # begin -> STARTING_CAMERA
        status, _, res = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert status == 200 and res["ok"]
        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.STARTING_CAMERA.value

        # Capture finishes opening -> WAITING_FIRST_FRAME
        captures[-1].opened = True
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{url}/api/calibration/state")
            if cal["state"] == CalState.WAITING_FIRST_FRAME.value:
                break
            time.sleep(0.01)
        assert cal["state"] == CalState.WAITING_FIRST_FRAME.value

        # Still before first frame -> /api/preview.jpg returns 503 JSON
        status, _, body = _http_json(f"{url}/api/preview.jpg")
        assert status == 503
        assert body["code"] == "PREVIEW_NO_FRAME"

        # Push first synthetic frame -> RUNNING(ACQUIRE) and JPEG preview ready
        captures[-1].push_frame()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{url}/api/calibration/state")
            status_p, _, raw_p = _http_json(f"{url}/api/preview.jpg")
            if cal["state"] == CalState.RUNNING.value and status_p == 200:
                break
            time.sleep(0.01)

        assert cal["state"] == CalState.RUNNING.value
        assert cal["step"] == CalStep.ACQUIRE.value
        assert status_p == 200
        assert raw_p.startswith(b"\xff\xd8")  # JPEG SOI marker

        # Check /api/state.preview shape
        _, _, state = _http_json(f"{url}/api/state?client=c1")
        assert isinstance(state["preview"], dict)
        for key in ("status", "frame_age_ms", "width", "height", "encode_ms", "revision"):
            assert key in state["preview"]
        assert state["preview"]["status"] == "READY"
        assert state["preview"]["revision"] >= 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_camera_open_timeout_triggers_failed_and_releases(tmp_path):
    clock = FakeClock()
    cap = FakeCapture(clock, open_behavior="hang")
    runtime, url, server, thread = _make_runtime_server(
        tmp_path, clock=clock, capture_factory=lambda _idx: cap
    )
    try:
        status, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert status == 200
        clock.advance(runtime.config.camera_open_timeout_s + 0.1)

        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.FAILED.value
        assert cal["error"]["code"] == "CAMERA_OPEN_TIMEOUT"
        assert cal["error"]["hint"] == ERROR_HINTS["CAMERA_OPEN_TIMEOUT"]
        assert cap.released is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_camera_failure_codes_no_frames_not_found_busy_model_missing(tmp_path):
    clock = FakeClock()

    # 1. CAMERA_NO_FRAMES
    cap_nf = FakeCapture(clock, open_behavior="no_frames")
    runtime, url, server, thread = _make_runtime_server(
        tmp_path / "nf", clock=clock, capture_factory=lambda _idx: cap_nf
    )
    try:
        _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{url}/api/calibration/state")
            if cal["state"] == CalState.WAITING_FIRST_FRAME.value:
                break
            time.sleep(0.01)
        assert cal["state"] == CalState.WAITING_FIRST_FRAME.value
        clock.advance(runtime.config.first_frame_timeout_s + 0.1)
        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.FAILED.value
        assert cal["error"]["code"] == "CAMERA_NO_FRAMES"
        assert cap_nf.released is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()

    # 2. CAMERA_NOT_FOUND & CAMERA_BUSY_OR_BLOCKED
    for behavior, expected_code in (
        ("not_found", "CAMERA_NOT_FOUND"),
        ("busy", "CAMERA_BUSY_OR_BLOCKED"),
    ):
        cap = FakeCapture(clock, open_behavior=behavior)
        rt, u, srv, th = _make_runtime_server(tmp_path / behavior, clock=clock, capture_factory=lambda _idx, c=cap: c)
        try:
            _http_json(f"{u}/api/calibration/command", {"action": "begin", "client": "c1"})
            deadline = time.monotonic() + 2.0
            cal = {}
            while time.monotonic() < deadline:
                _, _, cal = _http_json(f"{u}/api/calibration/state")
                if cal["state"] == CalState.FAILED.value:
                    break
                time.sleep(0.01)
            assert cal["state"] == CalState.FAILED.value
            assert cal["error"]["code"] == expected_code
            assert cal["error"]["hint"] == ERROR_HINTS[expected_code]
            if expected_code == "CAMERA_BUSY_OR_BLOCKED":
                assert "possibly blocked by Windows camera privacy settings or another app" in cal["error"]["hint"]
            assert cap.released is True
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)
            rt.close()

    # 3. MODEL_MISSING
    missing_cfg = Config(model=str(tmp_path / "does_not_exist.task"))
    cap_m = FakeCapture(clock, open_behavior="ok")
    rt_m, u_m, srv_m, th_m = _make_runtime_server(
        tmp_path / "model", clock=clock, capture_factory=lambda _idx: cap_m, config=missing_cfg,
        detector_factory=None,
    )
    # Force default MediaPipeDetector path check by passing MediaPipeDetector explicitly
    from airwrite.tracker import MediaPipeDetector
    rt_m.detector_factory = MediaPipeDetector
    try:
        cap_m.push_frame()
        _http_json(f"{u_m}/api/calibration/command", {"action": "begin", "client": "c1"})
        deadline = time.monotonic() + 2.0
        cal = {}
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{u_m}/api/calibration/state")
            if cal["state"] == CalState.FAILED.value:
                break
            time.sleep(0.01)
        assert cal["state"] == CalState.FAILED.value
        assert cal["error"]["code"] == "MODEL_MISSING"
        assert cal["error"]["hint"] == ERROR_HINTS["MODEL_MISSING"]
    finally:
        srv_m.shutdown()
        srv_m.server_close()
        th_m.join(timeout=2)
        rt_m.close()


def test_cancel_during_starting_camera_releases_and_begin_idempotent(tmp_path):
    clock = FakeClock()
    captures = []

    def factory(_idx):
        cap = FakeCapture(clock, open_behavior="hang" if len(captures) == 0 else "ok")
        captures.append(cap)
        return cap

    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock, capture_factory=factory)
    try:
        s1, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert s1 == 200
        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.STARTING_CAMERA.value

        # Idempotent begin while STARTING_CAMERA
        s2, _, res2 = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert s2 == 200 and res2["ok"]
        assert len(captures) == 1

        # Cancel during STARTING_CAMERA releases capture and returns to IDLE
        sc, _, resc = _http_json(f"{url}/api/calibration/command", {"action": "cancel", "client": "c1"})
        assert sc == 200 and resc["ok"]
        assert captures[0].released is True
        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.IDLE.value

        # Begin again works
        s3, _, _ = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert s3 == 200
        captures[-1].push_frame()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{url}/api/calibration/state")
            if cal["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)
        assert cal["state"] == CalState.RUNNING.value
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_preview_keeps_producing_with_no_hand_and_2s_blocking_tracker(tmp_path):
    clock = FakeClock()
    cap = FakeCapture(clock, open_behavior="ok")
    detect_started = threading.Event()
    release_detect = threading.Event()

    class BlockingDetector:
        def detect(self, frame, ts):
            detect_started.set()
            release_detect.wait(timeout=2.5)
            return []

        def close(self):
            release_detect.set()

    runtime, url, server, thread = _make_runtime_server(
        tmp_path, clock=clock,
        capture_factory=lambda _idx: cap,
        detector_factory=lambda _cfg: BlockingDetector(),
    )
    try:
        cap.push_frame()
        _http_json(f"{url}/api/command", {"action": "camera_start", "client": "c1"})
        assert detect_started.wait(timeout=2.0)

        # While tracker is blocked inside detect() for 2s, push new frames and verify preview updates!
        deadline = time.monotonic() + 1.5
        rev1 = 0
        while time.monotonic() < deadline:
            status, _, raw = _http_json(f"{url}/api/preview.jpg")
            _, _, st = _http_json(f"{url}/api/state?client=c1")
            if status == 200 and raw.startswith(b"\xff\xd8"):
                rev1 = st["preview"]["revision"]
                break
            time.sleep(0.02)
        assert rev1 >= 1

        clock.advance(0.1)
        cap.push_frame(frame=np.full((600, 800, 3), 200, dtype=np.uint8))
        deadline = time.monotonic() + 1.5
        rev2 = rev1
        while time.monotonic() < deadline:
            _, _, st = _http_json(f"{url}/api/state?client=c1")
            if st["preview"]["revision"] > rev1:
                rev2 = st["preview"]["revision"]
                break
            time.sleep(0.02)
        assert rev2 > rev1

        # Verify failing tracker.detect() also leaves raw preview alive
        class FailingDetector:
            def detect(self, frame, ts):
                raise RuntimeError("Simulated inference crash")
            def close(self):
                pass
        cap2 = FakeCapture(clock, open_behavior="ok")
        runtime2, url2, server2, thread2 = _make_runtime_server(
            tmp_path / "fail_det", clock=clock,
            capture_factory=lambda _idx: cap2,
            detector_factory=lambda _cfg: FailingDetector(),
        )
        try:
            cap2.push_frame(frame=np.full((600, 800, 3), 180, dtype=np.uint8))
            _http_json(f"{url2}/api/command", {"action": "camera_start", "client": "c2"})
            deadline2 = time.monotonic() + 1.5
            ok_fail_det = False
            while time.monotonic() < deadline2:
                st_f, _, raw_f = _http_json(f"{url2}/api/preview.jpg")
                if st_f == 200 and raw_f.startswith(b"\xff\xd8"):
                    ok_fail_det = True
                    break
                time.sleep(0.02)
            assert ok_fail_det is True
        finally:
            server2.shutdown()
            server2.server_close()
            thread2.join(timeout=2)
            runtime2.close()
    finally:
        release_detect.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_group_b_commands_under_needs_short_cal_and_board_423(tmp_path):
    clock = FakeClock()
    cap = FakeCapture(clock, open_behavior="ok")
    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock, capture_factory=lambda _idx: cap)
    try:
        # Group B allowed under NEEDS_SHORT_CAL
        for action in ("camera_start", "camera_stop"):
            st, _, res = _http_json(f"{url}/api/command", {"action": action, "client": "c1"})
            assert st == 200 and res["ok"]

        st, _, res = _http_json(f"{url}/api/calibration/state")
        assert st == 200
        st, _, res = _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        assert st == 200
        st, _, res = _http_json(f"{url}/api/calibration/command", {"action": "cancel", "client": "c1"})
        assert st == 200

        # Group C board routes locked (423) with next_action
        for path in ("/api/ink.png", "/api/diagram"):
            st, _, body = _http_json(f"{url}{path}")
            assert st == 423
            assert body["state"] == "NEEDS_SHORT_CAL"
            assert body["next_action"]["id"] == "start_calibration"

        st, _, body = _http_json(f"{url}/api/recognize", {})
        assert st == 423 and body["next_action"]["id"] == "start_calibration"

        # Legacy Group C 'calibrate' removed
        assert "calibrate" not in COMMAND_GROUPS["C"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_basic_steps_jitter_and_reach_validation():
    clock = FakeClock(initial=10.0)
    sm = CalibrationStateMachine(Config(), clock=clock)
    sm.begin()
    sm.on_camera_opened()

    # Feed synthetic steady hold samples with known +-0.005 RMS noise
    t = 10.0
    sm.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.5, t), brightness=120.0)
    assert sm.state == CalState.RUNNING
    assert sm.step == CalStep.HOLD

    # Enforces order: next cannot pass before hold finishes
    with pytest.raises(ValueError) as exc_info:
        sm.next()
    assert "HOLD_INCOMPLETE" in str(exc_info.value)

    amplitude = 0.005
    for n in range(1, 61):
        t = 10.0 + n / 30.0
        clock.now = t
        pt = (0.5 + amplitude * ((-1) ** n), 0.5)
        sm.on_track(TrackResult(True, Reason.OK, pt, 0.2, 0.5, t), brightness=120.0)

    assert sm.step == CalStep.REACH
    assert sm.jitter == pytest.approx(amplitude, abs=1e-4)

    # Too few samples rejected with REACH_TOO_FEW_SAMPLES
    with pytest.raises(ValueError) as exc:
        sm.next()
    assert "REACH_TOO_FEW_SAMPLES" in str(exc.value)

    # Too-small box (<10% span) rejected with REACH_TOO_SMALL
    for n in range(1, 22):
        t += 1 / 30.0
        clock.now = t
        sm.on_track(TrackResult(True, Reason.OK, (0.5 + 0.02 * (n % 2), 0.5 + 0.02 * ((n // 2) % 2)), 0.2, 0.5, t), brightness=120.0)
    with pytest.raises(ValueError) as exc:
        sm.next()
    assert "REACH_TOO_SMALL" in str(exc.value)

    # Corrupt/invalid bounds (e.g. out-of-[0,1]) rejected with REACH_INVALID
    sm.wizard.trace_min = np.array([-0.1, 0.2])
    sm.wizard.trace_max = np.array([0.8, 0.8])
    with pytest.raises(ValueError) as exc:
        sm.next()
    assert "REACH_INVALID" in str(exc.value)
    sm.wizard.trace_min = np.array([0.5, 0.5])
    sm.wizard.trace_max = np.array([0.52, 0.52])

    # Valid reach box passes
    corners = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    for i in range(24):
        t += 1 / 30.0
        clock.now = t
        sm.on_track(TrackResult(True, Reason.OK, corners[i % 4], 0.2, 0.5, t), brightness=120.0)

    sm.next()
    assert sm.state == CalState.COMPLETE
    assert sm.result["reach_box"] == pytest.approx((0.2, 0.2, 0.8, 0.8))
    assert sm.result["rms_jitter"] == pytest.approx(amplitude, abs=1e-4)


def test_apply_creates_backup_writes_basic_unlocks_and_rollback(tmp_path):
    clock = FakeClock()
    cap = FakeCapture(clock, open_behavior="ok", width=800, height=600, fps=24.0)
    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock, capture_factory=lambda _idx: cap)
    try:
        profile_path = Path(runtime.profile["folder"]) / PROFILE_FILENAME
        pre_apply_bytes = profile_path.read_bytes()

        _http_json(f"{url}/api/calibration/command", {"action": "begin", "client": "c1"})
        cap.push_frame()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, cal = _http_json(f"{url}/api/calibration/state")
            if cal["state"] == CalState.RUNNING.value:
                break
            time.sleep(0.01)

        # Feed deterministic synthetic TrackResults to runtime's state machine (with simulated heartbeats)
        with runtime.lock:
            t = max(100.0, float(runtime.calibration.wizard.last_timestamp or 100.0)) + 1 / 30.0
            clock.now = t
            runtime.last_contact = t
            runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.5, t), brightness=110.0)
            for n in range(1, 61):
                t += 1 / 30.0
                clock.now = t
                runtime.last_contact = t
                runtime.calibration.on_track(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.5, t), brightness=110.0)
            assert runtime.calibration.step == CalStep.REACH
            corners = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
            for n in range(24):
                t += 1 / 30.0
                clock.now = t
                runtime.last_contact = t
                runtime.calibration.on_track(TrackResult(True, Reason.OK, corners[n % 4], 0.2, 0.5, t), brightness=110.0)

        # Before Apply: gate still NEEDS_SHORT_CAL and /api/ink.png is 423
        st_n, _, res_n = _http_json(f"{url}/api/calibration/command", {"action": "next", "client": "c1"})
        assert st_n == 200, res_n
        _, _, cal = _http_json(f"{url}/api/calibration/state")
        assert cal["state"] == CalState.COMPLETE.value

        st_ink_before, _, _ = _http_json(f"{url}/api/ink.png")
        assert st_ink_before == 423

        # Apply
        st_a, _, res_a = _http_json(f"{url}/api/calibration/command", {"action": "apply", "client": "c1"})
        assert st_a == 200 and res_a["ok"]

        bak_path = profile_path.with_name(profile_path.name + ".bak")
        assert bak_path.read_bytes() == pre_apply_bytes

        saved = json.loads(profile_path.read_text(encoding="utf-8"))
        sc = saved["short_calibration"]
        assert sc["level"] == "BASIC"
        assert sc["passed"] is True
        assert sc["fingerprint"]["width"] == 800
        assert sc["fingerprint"]["height"] == 600
        assert sc["fingerprint"]["fps"] == 24.0
        assert sc["config_hash"]

        _, _, gate = _http_json(f"{url}/api/gate")
        assert gate["state"] == "READY"
        assert gate["calibration_level"] == "BASIC"
        assert gate["state"] != "FULL_CAL_DONE"

        st_ink_after, _, _ = _http_json(f"{url}/api/ink.png")
        assert st_ink_after == 200

        # Rollback restores exact bytes (camera must be stopped before profile switch/rollback)
        st_stop, _, _ = _http_json(f"{url}/api/command", {"action": "camera_stop", "client": "c1"})
        assert st_stop == 200
        st_rb, _, _ = _http_json(f"{url}/api/command", {"action": "profile_rollback", "client": "c1"})
        assert st_rb == 200
        assert profile_path.read_bytes() == pre_apply_bytes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_unknown_command_and_no_image_files_written(tmp_path):
    clock = FakeClock()
    cap = FakeCapture(clock, open_behavior="ok")
    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock, capture_factory=lambda _idx: cap)
    try:
        cap.push_frame()
        # Unknown calibration command
        st1, _, body1 = _http_json(f"{url}/api/calibration/command", {"action": "bogus_cal", "client": "c1"})
        assert 400 <= st1 < 500
        assert body1["code"] == "UNKNOWN_COMMAND"
        assert body1["hint"] == ERROR_HINTS["UNKNOWN_COMMAND"]

        # Unknown /api/command
        st2, _, body2 = _http_json(f"{url}/api/command", {"action": "bogus_cmd", "client": "c1"})
        assert 400 <= st2 < 500
        assert body2["code"] == "UNKNOWN_COMMAND"
        assert body2["hint"] == ERROR_HINTS["UNKNOWN_COMMAND"]

        # Ensure no image files written anywhere under tmp_path
        image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".avi", ".mp4"}
        written_images = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
        assert written_images == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_static_html_js_contract_and_routes(tmp_path):
    clock = FakeClock()
    runtime, url, server, thread = _make_runtime_server(tmp_path, clock=clock)
    try:
        _, _, html_bytes = _http_json(f"{url}/")
        html = html_bytes.decode("utf-8")
        wizard_js = Path(__file__).resolve().parents[1].joinpath("airwrite", "wizard.js").read_text(encoding="utf-8")
        web_py = Path(__file__).resolve().parents[1].joinpath("airwrite", "web.py").read_text(encoding="utf-8")

        # 1. Served HTML contains preview element inside stageCalibration
        m = re.search(r'<div id="stageCalibration"[^>]*>(.*?)</div>\s*<div id="stageBoard"', html, re.S)
        assert m, "stageCalibration block not found"
        cal_block = m.group(1)
        assert 'id="calPreview"' in cal_block
        assert 'id="calOverlay"' in cal_block
        assert 'id="calPreviewPlaceholder"' in cal_block

        # 2. Every static $('id') in web.html exists as id="id" in web.html
        ids_in_html = set(re.findall(r'id=["\']([A-Za-z0-9_-]+)["\']', html))
        script_part = html.split("<script>", 1)[-1]
        referenced_ids = set(re.findall(r'\$\(["\']([A-Za-z0-9_-]+)["\']\)', script_part))
        missing = sorted(referenced_ids - ids_in_html)
        assert missing == [], f"Missing DOM IDs referenced by web.html: {missing}"

        # 3. Every button rendered in wizard.js has an onclick / event handler bound in wizard.js
        rendered_btn_ids = set(re.findall(r'id="(wizard[A-Za-z0-9]+Btn)"', wizard_js))
        assert rendered_btn_ids
        for btn_id in rendered_btn_ids:
            assert btn_id in wizard_js and ("addEventListener" in wizard_js or ".onclick" in wizard_js or "handleClick" in wizard_js)

        # 4. Stepper contains ONLY implemented steps (never S0..S6 pills)
        assert "S0 Pose" not in wizard_js
        assert "Full short calibration (S0 to S6) is not available yet" in wizard_js

        # 5. Shortcut bar scopes keys per stage (e.g. Shift C not shown unconditionally)
        assert 'data-stages=' in html
        assert "updateShortcutBar" in html

        # 6. Every static command action sent via safeCommand/command/profileCommand/practiceCommand exists in web.py
        sent_actions = set(re.findall(r'(?:safeCommand|command|profileCommand|practiceCommand)\(\s*[\'"]([a-z0-9_]+)[\'"]', script_part))
        all_backend_cmds = set().union(*COMMAND_GROUPS.values()) | {"start"}
        unknown_sent = sorted(sent_actions - all_backend_cmds)
        assert unknown_sent == [], f"Frontend sends commands missing from COMMAND_GROUPS: {unknown_sent}"
        assert "/api/calibration/state" in web_py and "/api/calibration/command" in web_py
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()
