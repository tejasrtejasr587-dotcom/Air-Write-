"""Gate tests for smooth camera lifecycle, Collect Dataset Studio UI, and compact v2 codec."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Detection, Reason, TrackResult
from airwrite.web import WebRuntime, make_server
from core.camera_devices import CameraDevice
from core.camera_lifecycle import CameraState
from core.dataset import (
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    DatasetConfig,
    DatasetRecorder,
    DatasetStorage,
    EventType,
    FORBIDDEN_MEDIA_EXTENSIONS,
    RecorderPhase,
    TriggerType,
    build_session_plan,
    compute_landmark_velocity,
)
from core.profile_storage import ProfileLibrary


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


class SlowFakeCapture:
    """Test double simulating slow hardware open/close delays without real webcam."""

    instances: list["SlowFakeCapture"] = []
    open_sequence: list[int] = []
    release_sequence: list[int] = []

    def __init__(self, camera: int, *, open_delay: float = 0.30, close_delay: float = 0.30):
        self.camera = camera
        self.open_delay = open_delay
        self.close_delay = close_delay
        self.actual_width = 640
        self.actual_height = 480
        self.actual_fps = 30.0
        self.actual_backend = "CAP_MSMF"
        self.opened = False
        self.released = False
        self.error = None
        self.error_code = None
        self.stop_event = threading.Event()
        self._frames: list[tuple[float, np.ndarray]] = []
        self._lock = threading.Lock()
        self._id = len(SlowFakeCapture.instances) + 1
        SlowFakeCapture.instances.append(self)

    def start(self):
        if self.open_delay > 0:
            time.sleep(self.open_delay)
        self.opened = True
        SlowFakeCapture.open_sequence.append(self._id)
        f = np.full((480, 640, 3), 128, dtype=np.uint8)
        with self._lock:
            self._frames.append((time.monotonic(), f))
        return self

    def take(self):
        with self._lock:
            if self._frames:
                return self._frames.pop(0)
            return None

    def release(self):
        if not self.released:
            self.released = True
            SlowFakeCapture.release_sequence.append(self._id)

    def close(self, timeout: float = 1.0):
        self.stop_event.set()
        if self.close_delay > 0:
            time.sleep(self.close_delay)
        self.release()


def _http_json(url: str, *, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("X-Airwrite", "1")
    req = Request(url, data=data, method=method, headers=req_headers)
    try:
        with urlopen(req, timeout=5.0) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            parsed = json.loads(raw.decode("utf-8")) if "json" in ctype else raw
            return resp.status, parsed
    except HTTPError as err:
        raw = err.read()
        try:
            return err.code, json.loads(raw.decode("utf-8"))
        except Exception:
            return err.code, raw.decode("utf-8", errors="replace")


def _det(x: float, y: float, pinch: float = 0.70) -> Detection:
    lm = np.linspace(0.10, 0.35, 63, dtype=np.float32).reshape(21, 3) + np.array([float(x) * 0.3, float(y) * 0.3, 0.0], dtype=np.float32)
    lm[0] = [0.50, 0.65, 0.0]
    lm[9] = [0.50, 0.45, 0.0]
    lm[6] = [float(x), float(y) + 0.05, -0.01]
    lm[8] = [float(x), float(y), -0.02]
    lm[4] = [float(x) - float(pinch) * 0.20, float(y), -0.02]
    lm[12] = [0.52 + float(x) * 0.05, 0.25, 0.0]
    lm[16] = [0.56 + float(x) * 0.05, 0.28, 0.0]
    lm[20] = [0.60 + float(x) * 0.05, 0.33, 0.0]
    wl = lm * 0.2 - 0.1
    return Detection(landmarks=lm, confidence=0.97, handedness="Right", world_landmarks=wl)


def _feed_rec(rec: DatasetRecorder, clock: FakeClock, dt: float, x: float, y: float, *, valid: bool = True, space: bool = False):
    t = clock.advance(dt)
    det = _det(x, y) if valid else None
    tr = TrackResult(
        valid=valid,
        reason=Reason.OK if valid else Reason.NO_HAND,
        point_xy=(x, y) if valid else None,
        palm_scale=0.20 if valid else 0.0,
        pinch_ratio=0.70 if valid else math.inf,
        timestamp=t,
    )
    return rec.observe_frame(tr, det, space_held=space, frame_age_ms=3.5, measured_fps=1.0 / dt)


def test_async_camera_on_off_sub_50ms_and_rapid_toggle_safety(tmp_path):
    SlowFakeCapture.instances.clear()
    SlowFakeCapture.open_sequence.clear()
    SlowFakeCapture.release_sequence.clear()

    enum_calls = 0

    def fake_enumerator():
        nonlocal enum_calls
        enum_calls += 1
        return [
            CameraDevice(
                index=0,
                device_id="usb:cam0",
                instance_key="inst0",
                name="Synthetic Cam",
                is_virtual=False,
                kind="hardware",
            )
        ]

    det_inits = 0
    det_resets = 0

    class WarmDetector:
        def __init__(self, _cfg):
            nonlocal det_inits
            det_inits += 1

        def detect(self, _frame, _ts):
            return [_det(0.5, 0.5)]

        def reset_gate(self):
            nonlocal det_resets
            det_resets += 1

        def close(self):
            return None

    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(auto_select_camera=True, dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        capture_factory=lambda idx: SlowFakeCapture(idx, open_delay=0.30, close_delay=0.30),
        detector_factory=WarmDetector,
        profile_library=lib,
        camera_enumerator=fake_enumerator,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    runtime.start()
    try:
        # Cached camera skips redundant enumeration on start
        calls_before_start = enum_calls
        t0 = time.perf_counter()
        st_on, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "c1"})
        on_ms = (time.perf_counter() - t0) * 1000.0
        assert st_on == 200
        assert on_ms < 50.0, f"Camera ON blocked HTTP for {on_ms:.2f} ms"
        assert enum_calls == calls_before_start
        assert runtime.camera_lifecycle.snapshot()["enumeration_skipped_count"] >= 1

        # Wait for background open to reach LIVE
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if runtime.snapshot()["camera"]["lifecycle_state"] == CameraState.LIVE.value:
                break
            time.sleep(0.02)
        assert runtime.snapshot()["camera"]["lifecycle_state"] == CameraState.LIVE.value
        assert det_inits == 1

        # Camera OFF returns < 50ms despite 300ms close delay
        t1 = time.perf_counter()
        st_off, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "c1"})
        off_ms = (time.perf_counter() - t1) * 1000.0
        assert st_off == 200
        assert off_ms < 50.0, f"Camera OFF blocked HTTP for {off_ms:.2f} ms"

        # Rapid ON -> OFF -> ON must NOT deadlock or skip releasing prior handle
        t2 = time.perf_counter()
        _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "c1"})
        _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "c1"})
        _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "c1"})
        burst_ms = (time.perf_counter() - t2) * 1000.0
        assert burst_ms < 150.0

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if runtime.snapshot()["camera"]["lifecycle_state"] == CameraState.LIVE.value and SlowFakeCapture.instances[-1].opened:
                break
            time.sleep(0.02)
        assert runtime.snapshot()["camera"]["lifecycle_state"] == CameraState.LIVE.value

        # Warm detector reused without reinstantiation across OFF -> ON toggles
        assert det_inits == 1
        assert det_resets >= 2

        # Explicit refresh enumerates once on user request
        _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "c1"})
        runtime.camera_lifecycle.wait_pending_releases(2.0)
        enum_before_ref = enum_calls
        st_ref, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "camera_refresh", "client": "c1"})
        assert st_ref == 200
        assert enum_calls == enum_before_ref + 1
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)
        runtime.close()


def test_top_level_collect_routes_unlocked_zero_cal_with_consent_and_camera_gates(tmp_path):
    clock = FakeClock(200.0)
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("StudioTester")

    runtime = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds")),
        clock=clock,
        wall_clock=clock,
        capture_factory=lambda idx: SlowFakeCapture(idx, open_delay=0.0, close_delay=0.0),
        detector_factory=lambda _cfg: type("D", (), {"detect": lambda *a: [_det(0.5, 0.5)], "close": lambda *a: None})(),
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    runtime.provider_available_cached = (True, "mock")

    # Verify provider.available() and disk list_sessions() are not called on poll
    orig_list = runtime.dataset_storage.list_sessions
    list_calls = 0

    def counting_list(*a, **kw):
        nonlocal list_calls
        list_calls += 1
        return orig_list(*a, **kw)

    runtime.dataset_storage.list_sessions = counting_list

    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    runtime.start()
    try:
        st_html, html_bytes = _http_json(f"{base}/")
        assert st_html == 200
        html = html_bytes.decode("utf-8")
        assert 'id="topCollectBtn"' in html
        assert 'id="stepCollectBtn"' in html
        assert 'id="stageCollect"' in html

        st_js, js_bytes = _http_json(f"{base}/collect_studio_ui.js")
        assert st_js == 200 and b"Repeat One Target" in js_bytes

        # Warm list_sessions once via state poll; subsequent polls hit memory cache only
        _http_json(f"{base}/api/state?client=c1&preview_visible=0")
        cached_at_1 = list_calls
        for _ in range(5):
            _http_json(f"{base}/api/state?client=c1&preview_visible=0")
        assert list_calls == cached_at_1
        assert runtime.preview_requested is False

        # Blocked without consent (even with zero calibration requirement)
        st_nc, err_nc = _http_json(
            f"{base}/api/command",
            method="POST",
            body={"action": "collect_start", "client": "c1", "protocol_id": "PILOT"},
        )
        assert st_nc == 403 and err_nc["code"] == "CONSENT_REQUIRED"

        # Accept consent right away (zero calibration done)
        st_ca, _ = _http_json(
            f"{base}/api/command",
            method="POST",
            body={"action": "dataset_consent_accept", "client": "c1", "accepted": True},
        )
        assert st_ca == 200

        # Blocked while camera OFF
        st_off, err_off = _http_json(
            f"{base}/api/command",
            method="POST",
            body={"action": "collect_start", "client": "c1", "protocol_id": "PILOT"},
        )
        assert st_off == 400 and err_off["code"] == "CAMERA_NOT_LIVE"

        # Start camera -> wait live -> collect_start immediately unlocked without calibration!
        _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not runtime.snapshot()["camera_ready"]:
            time.sleep(0.01)
        assert runtime.snapshot()["camera_ready"] is True

        st_cs, _ = _http_json(
            f"{base}/api/command",
            method="POST",
            body={
                "action": "collect_start",
                "client": "c1",
                "protocol_id": "PILOT",
                "stay_on_target": True,
                "custom_targets": ["a", "hello", "7"],
            },
        )
        assert st_cs == 200
        epoch_before = runtime.epoch

        # Target switches & studio options inside Collect must NEVER tear down/reopen camera epoch
        st_nt, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "collect_next_target", "client": "c1"})
        assert st_nt == 200
        assert runtime.snapshot()["collect"]["prompt"]["target_text"] == "hello"
        assert runtime.epoch == epoch_before
        st_opt, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "collect_studio_options", "client": "c1", "guide_mode": "baseline"})
        assert st_opt == 200
        assert runtime.epoch == epoch_before

        # Stop camera, exit, and verify per-writer delete + zero media files
        _http_json(f"{base}/api/command", method="POST", body={"action": "collect_exit", "client": "c1"})
        _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "c1"})
        wid = runtime.snapshot()["dataset"]["writer_id"]
        st_del, _ = _http_json(f"{base}/api/command", method="POST", body={"action": "dataset_delete_my_data", "client": "c1"})
        assert st_del == 200
        assert not (tmp_path / "ds" / "writers" / wid).exists()

        media = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS]
        assert media == []
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2)
        runtime.close()


def test_compact_v2_codec_preroll_gating_velocity_and_crash_resume(tmp_path):
    ds_root = tmp_path / "ds_v2"
    storage = DatasetStorage(ds_root)
    storage.save_consent("w_v2", accepted=True, timestamp=100.0)
    clock = FakeClock(50.0)
    dcfg = DatasetConfig(
        trigger=TriggerType.HOLD_SPACE.value,
        pre_roll_s=0.5,
        idle_timeout_s=0.25,
        block_length_s=120.0,
    )
    plan = build_session_plan("PILOT", seed=7, config=dcfg)
    rec = DatasetRecorder(
        storage,
        writer_id="w_v2",
        session_id="s_v2_studio",
        plan=plan,
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        stay_on_target=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    rec.set_custom_target("a", reps=5, stay_on_target=True)

    # 120 idle frames (~4s at 30 Hz) waiting in PROMPT_READY: should stay in RAM ring, not bloat disk
    for i in range(120):
        _feed_rec(rec, clock, 1.0 / 30.0, 0.30 + 0.001 * i, 0.45, valid=True, space=False)
    assert rec.state()["total_frames"] == 0
    assert rec.state()["idle_frames_dropped"] > 0

    # Record 5 repetitions of target 'a' cleanly
    for rep in range(5):
        for j in range(12):
            _feed_rec(rec, clock, 1.0 / 30.0, 0.35 + 0.02 * j, 0.50 + 0.005 * rep, valid=True, space=True)
        for _ in range(10):
            _feed_rec(rec, clock, 1.0 / 30.0, 0.59, 0.50, valid=True, space=False)
    rec.flush()

    st = rec.state()
    assert st["schema_version"] == DATASET_SCHEMA_VERSION == 2
    assert st["saved_samples"] == 5
    assert st["counts_by_target"]["a"] == 5
    assert all(s.target_text == "a" for s in rec._samples)

    # Load back v2 session and verify compact size + quantization bound + NaN/velocity masking
    loaded_v2 = storage.load_session("w_v2", "s_v2_studio")
    assert loaded_v2.metadata.schema_version == 2
    assert loaded_v2.num_frames < 220  # 120 idle frames + rest gaps were gated out, while pre-roll preserved!
    npz_path = ds_root / "writers" / "w_v2" / "sessions" / "s_v2_studio" / "session.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        assert "v2_landmarks_bp" in z.files
        assert "v2_dt_us" in z.files
        assert "v2_header" in z.files
    v2_bytes = npz_path.stat().st_size

    # Compare against uncompressed v1 float32/float64 array serialization of the same frames
    from dataclasses import replace as dc_replace
    v1_clone = dc_replace(loaded_v2, metadata=dc_replace(loaded_v2.metadata, schema_version=1))
    v1_path = tmp_path / "compare_v1.npz"
    np.savez_compressed(v1_path, **v1_clone.to_npz_dict())
    assert v2_bytes < v1_path.stat().st_size

    # Verify max coord error against source floats on codec round-trip <= 5.1e-5
    src_meta = dc_replace(loaded_v2.metadata, schema_version=2)
    synth_src = rec.build_session_snapshot()
    max_err = float(np.nanmax(np.abs(loaded_v2.landmarks_raw - synth_src.landmarks_raw)))
    assert max_err <= 5.1e-5

    # Verify compute_landmark_velocity strictly 0.0 across invalid frames & segment breaks
    lm_v = loaded_v2.landmarks_raw.copy()
    valid_v = loaded_v2.tracking_valid.copy()
    valid_v[5] = False
    lm_v[5] = np.nan
    segs = np.zeros(len(lm_v), dtype=np.int32)
    segs[20:] = 1
    vel = compute_landmark_velocity(lm_v, loaded_v2.t, valid_v, segment_ids=segs)
    assert np.all(vel[0] == 0.0)
    assert np.all(vel[5] == 0.0)
    assert np.all(vel[6] == 0.0)   # transition out of invalid frame must be 0.0
    assert np.all(vel[20] == 0.0)  # transition across segment break must be 0.0
    assert np.isfinite(vel).all()

    # Checksum verifies tampered v2 NPZ
    orig_b = bytearray(npz_path.read_bytes())
    orig_b[-4] ^= 0x55
    npz_path.write_bytes(bytes(orig_b))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        storage.load_session("w_v2", "s_v2_studio")
    storage.save_session(synth_src)

    # Crash-safe resume recovers all 5 samples cleanly
    rec.close()
    resumed = DatasetRecorder.resume(storage, "w_v2", "s_v2_studio", clock=clock, wall_clock=clock, async_save=False)
    assert len(resumed._samples) == 5
    resumed.next_target()
    resumed.close()


def test_tracking_never_blocks_on_slow_disk_writer_with_bounded_queue(tmp_path):
    storage = DatasetStorage(tmp_path / "ds_slow")
    storage.save_consent("w_slow", accepted=True, timestamp=100.0)

    orig_save = storage.save_session
    save_calls = 0

    def slow_save(sess):
        nonlocal save_calls
        time.sleep(0.12)
        save_calls += 1
        return orig_save(sess)

    storage.save_session = slow_save

    clock = FakeClock(10.0)
    dcfg = DatasetConfig(idle_timeout_s=0.10, pre_roll_s=0.10)
    rec = DatasetRecorder(
        storage,
        writer_id="w_slow",
        session_id="s_slow_01",
        plan=build_session_plan("PILOT", seed=9, config=dcfg),
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        stay_on_target=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=True,
    )
    # Trigger multiple rapid sample saves to overflow maxsize=4 queue if uncoalesced
    for burst in range(8):
        for j in range(4):
            _feed_rec(rec, clock, 1.0 / 30.0, 0.35 + 0.03 * j, 0.50, valid=True, space=True)
        for _ in range(5):
            st = _feed_rec(rec, clock, 1.0 / 30.0, 0.45, 0.50, valid=True, space=False)
        assert st["writer_queue_depth"] <= 4
    assert rec.max_observe_ms < 25.0  # Never waited on 120ms slow disk writes!
    rec.flush()
    assert rec.save_generation >= 1
    assert len(storage.load_session("w_slow", "s_slow_01").samples) == 8
    rec.close()


def test_v2_codec_long_session_and_wide_coords_roundtrip(tmp_path):
    from core.dataset.codec import extract_npz_summary
    from core.dataset.schema import CameraFingerprint, ConsentMetadata, DatasetSession, DatasetSessionMetadata, PenStateQuality

    storage = DatasetStorage(tmp_path / "ds_long")
    consent = storage.save_consent("w_long", accepted=True, timestamp=90.0)
    lm = np.zeros((3, 21, 3), dtype=np.float32)
    lm[0, 0] = [4.0, -4.0, 0.25]
    lm[1, 8] = [0.5, 0.5, -0.1]
    lm[2, 8] = [0.6, 0.7, 0.0]
    sess = DatasetSession(
        metadata=DatasetSessionMetadata(
            schema_version=2,
            session_id="s_long_01",
            writer_id="w_long",
            protocol_id="PILOT",
            created_at=100.0,
            hand="Right",
            mirror_state=True,
            trigger_type="HOLD_SPACE",
            pen_state_quality=PenStateQuality.EXACT.value,
            camera_fingerprint=CameraFingerprint(
                device_name="SynthCam",
                actual_width=640,
                actual_height=480,
                actual_fps=30.0,
            ),
            software_version="test",
            config_hash="0" * 64,
            consent=ConsentMetadata(version=consent.consent_version, timestamp=consent.timestamp, writer_id="w_long"),
            data_origin=DataOrigin.SYNTHETIC.value,
            has_world_landmarks=True,
        ),
        t=np.array([100.0, 5000.0, 15100.0], dtype=np.float64),
        frame_age_ms=np.zeros(3, dtype=np.float32),
        measured_fps=np.full(3, 30.0, dtype=np.float32),
        seconds_since_rest=np.zeros(3, dtype=np.float32),
        landmarks_raw=lm,
        world_landmarks=lm * 1.5,
        handedness=np.array(["Right", "Right", "Right"], dtype="U8"),
        confidence=np.ones(3, dtype=np.float32),
        tracking_valid=np.ones(3, dtype=bool),
        invalid_reason=np.array([Reason.OK.value, Reason.OK.value, Reason.OK.value], dtype="U20"),
        trigger_signal=np.zeros(3, dtype=np.float32),
        pen_state=np.array(["TRANSIT", "INK", "TRANSIT"], dtype="U8"),
    )
    sess_dir = storage.save_session(sess)
    with np.load(sess_dir / "session.npz", allow_pickle=False) as npz:
        n_f, n_v, dur_s = extract_npz_summary(npz)
        assert n_f == 3 and n_v == 3
        assert dur_s == pytest.approx(15000.0, abs=1e-3)

    loaded = storage.load_session("w_long", "s_long_01")
    assert loaded.t.tolist() == pytest.approx([100.0, 5000.0, 15100.0], abs=1e-6)
    assert loaded.landmarks_raw[0, 0].tolist() == pytest.approx([4.0, -4.0, 0.25], abs=1e-3)


def test_resume_preserves_custom_target_queue_and_label_revision_metadata(tmp_path):
    storage = DatasetStorage(tmp_path / "ds_custom_resume")
    storage.save_consent("w_cust", accepted=True, timestamp=10.0)
    clock = FakeClock(50.0)
    dcfg = DatasetConfig(idle_timeout_s=0.10, pre_roll_s=0.10)
    rec = DatasetRecorder(
        storage,
        writer_id="w_cust",
        session_id="s_cust_01",
        plan=build_session_plan("PILOT", seed=1, config=dcfg),
        config=dcfg,
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        data_origin=DataOrigin.SYNTHETIC.value,
        async_save=False,
    )
    rec.set_custom_targets(["alpha", "beta", "gamma"], reps=3, guide_mode="baseline", replace_queue=True)
    for j in range(4):
        _feed_rec(rec, clock, 1.0 / 30.0, 0.35 + 0.02 * j, 0.50, valid=True, space=True)
    for _ in range(5):
        _feed_rec(rec, clock, 1.0 / 30.0, 0.45, 0.50, valid=True, space=False)

    assert len(rec._samples) == 1
    first_smp_id = rec._samples[0].sample_id
    rec.close()

    rev = storage.revise_sample_label("w_cust", "s_cust_01", first_smp_id, action="CORRECT", timestamp=120.0)
    assert rev.guide_mode == "baseline"
    assert rev.condition_tags

    resumed = DatasetRecorder.resume(storage, "w_cust", "s_cust_01", clock=clock, wall_clock=clock, async_save=False)
    assert [p.target_text for p in resumed._prompts] == ["alpha", "beta", "gamma"]
    resumed.close()


def test_camera_start_detector_failure_stops_without_retry_loop(tmp_path):
    calls = 0

    def failing_detector(_cfg):
        nonlocal calls
        calls += 1
        raise RuntimeError("detector boom")

    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        capture_factory=lambda idx: SlowFakeCapture(idx, open_delay=0.0, close_delay=0.0),
        detector_factory=failing_detector,
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    runtime.start()
    try:
        runtime.command({"action": "camera_start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and runtime.enabled:
            time.sleep(0.01)
        time.sleep(0.05)
        assert runtime.enabled is False
        assert calls == 1
        assert runtime.error is not None and "detector boom" in runtime.error
    finally:
        runtime.close()


def test_collect_trigger_sync_and_mid_session_trigger_lock(tmp_path):
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("WriterA")
    lib.select(entry["id"])

    class OkDet:
        def __init__(self, _cfg):
            pass

        def detect(self, _f, _t):
            return [_det(0.5, 0.5)]

        def close(self):
            return None

    cfg = Config(dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        capture_factory=lambda idx: SlowFakeCapture(idx, open_delay=0.0, close_delay=0.0),
        detector_factory=OkDet,
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    runtime.start()
    try:
        runtime.command({"action": "dataset_consent_accept", "client": "c1", "accepted": True})
        runtime.command({"action": "start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not runtime.snapshot()["camera_ready"]:
            time.sleep(0.01)
        assert runtime.snapshot()["camera_ready"] is True

        runtime.command({"action": "collect_start", "client": "c1", "protocol_id": "PILOT", "trigger": "PINCH"})
        snap = runtime.snapshot()
        assert snap["studio"]["dataset_trigger"] == "PINCH"
        assert snap["collect"]["trigger_type"] == "PINCH"

        with pytest.raises(ValueError, match="Finish & Exit Collect Data"):
            runtime.command({"action": "studio_settings", "client": "c1", "trigger_mode": "HOLD_SPACE"})

        runtime.command({"action": "collect_exit", "client": "c1"})
        assert runtime.snapshot()["studio"]["dataset_trigger"] == "HOLD_SPACE"
    finally:
        runtime.close()


def test_recognition_scheduler_close_fallback_without_cancel_futures():
    from core.dual_view import RecognitionScheduler, WindowsInkProvider

    class LegacyExecutor:
        def __init__(self):
            self.calls = []

        def shutdown(self, wait=True, **kwargs):
            self.calls.append((wait, kwargs))
            if "cancel_futures" in kwargs:
                raise TypeError("unexpected keyword argument 'cancel_futures'")

    sched = RecognitionScheduler(WindowsInkProvider())
    sched.executor.shutdown(wait=False)
    legacy = LegacyExecutor()
    sched.executor = legacy
    sched.close()
    assert legacy.calls == [(False, {"cancel_futures": True}), (False, {})]


def test_compact_v2_size_reduction_and_zero_velocity_or_media_files(tmp_path):
    from core.dataset import (
        FORBIDDEN_MEDIA_EXTENSIONS,
        DatasetConfig,
        DatasetRecorder,
        DatasetStorage,
        TriggerType,
        build_session_plan,
    )

    cfg = DatasetConfig(anchor_hold_seconds=0.1, idle_timeout_s=0.12, trigger=TriggerType.HOLD_SPACE.value)
    storage = DatasetStorage(tmp_path / "ds", config=cfg)
    clock = FakeClock(50.0)
    storage.save_consent("w_comp", accepted=True, consent_version=cfg.consent_version, timestamp=clock())
    plan = build_session_plan("LOWERCASE_AZ", seed=0, session_index=0, config=cfg)
    rec = DatasetRecorder(
        storage,
        writer_id="w_comp",
        session_id="s_comp_01",
        plan=plan,
        config=cfg,
        hand="Right",
        clock=clock,
        wall_clock=clock,
        skip_anchor=True,
        async_save=False,
    )
    for k in range(3):
        for i in range(35):
            t = clock.advance(1.0 / 30.0)
            cx = 0.25 + (i / 35.0) * 0.4
            cy = 0.40 + 0.08 * math.sin(i * 0.25)
            rec.observe_frame(
                TrackResult(True, Reason.OK, (cx, cy), 0.20, math.inf, t, cap_xy=(cx, cy), cap_conf=0.88),
                _det(cx, cy),
                space_held=True,
                raw_2d_xy=(cx * 960.0, cy * 640.0),
                display_2d_xy=(cx * 960.0, cy * 640.0),
            )
        rec.observe_frame(TrackResult(True, Reason.OK, (0.65, 0.40), 0.20, math.inf, clock.advance(0.03)), None, space_held=False)
        rec.observe_frame(TrackResult(True, Reason.OK, (0.65, 0.40), 0.20, math.inf, clock.advance(0.20)), None, space_held=False)
    rec.close()

    sess = storage.load_session("w_comp", "s_comp_01")
    npz_path = Path(storage._session_dir("w_comp", "s_comp_01")) / "session.npz"
    v1_path = tmp_path / "legacy_v1.npz"
    np.savez_compressed(
        v1_path,
        landmarks_raw=sess.landmarks_raw,
        t=sess.t,
        tracking_valid=sess.tracking_valid,
        confidence=sess.confidence,
        pen_state=sess.pen_state,
    )
    assert npz_path.stat().st_size < v1_path.stat().st_size

    with np.load(npz_path) as zf:
        keys = set(zf.files)
    assert not any("vel" in k.lower() for k in keys)

    media_files = [
        p for p in (tmp_path / "ds").rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS
    ]
    assert media_files == []


def test_canvas_studio_css_theme_next_word_suggestions_and_feel_presets(tmp_path):
    from airwrite.web import make_server

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("StudioCssUser")
    lib.select(entry["id"])
    runtime = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        capture_factory=lambda _i: None,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    runtime.start()
    try:
        st_css, css_bytes = _http_json(f"{base}/studio_theme.css")
        css = css_bytes.decode("utf-8")
        assert st_css == 200
        assert "[data-theme=\"dark\"]" in css
        assert "tabular-nums" in css
        assert "backdrop-filter" not in css.lower()

        st_html, html_bytes = _http_json(f"{base}/")
        html = html_bytes.decode("utf-8")
        assert st_html == 200
        for req_id in (
            'id="studioDrawer"',
            'id="pipCameraCard"',
            'id="pipCollapseBtn"',
            'id="themeToggleBtn"',
            'id="sentenceRibbon"',
            'id="nextWordSuggestions"',
            'id="feelSteadyBtn"',
            'id="collectHealthHand"',
            'id="mirror"',
        ):
            assert req_id in html
        assert "transform: scaleX(-1)" not in html

        # Snapshot exposes up to 3 next-word suggestions; insert_suggested_word creates undoable word
        snap0 = runtime.snapshot()
        sugs = snap0["next_word_suggestions"]
        assert isinstance(sugs, list) and len(sugs) == 3

        st_ins, res_ins = _http_json(
            f"{base}/api/command",
            method="POST",
            body={"action": "insert_suggested_word", "client": "c1", "text": "hello"},
        )
        assert st_ins == 200
        snap1 = runtime.snapshot()
        assert snap1["strokes"] > 0
        assert any(rec.get("text") == "hello" for rec in snap1["recognition_states"].values())
        assert "world" in snap1["next_word_suggestions"]

        # Single Undo reverts entire inserted suggested word cleanly
        _http_json(f"{base}/api/command", method="POST", body={"action": "undo", "client": "c1"})
        assert runtime.snapshot()["strokes"] == 0

        # Feel preset tuning adjusts One-Euro parameters without resetting mirror
        st_feel, res_feel = _http_json(
            f"{base}/api/command",
            method="POST",
            body={"action": "studio_settings", "client": "c1", "min_cutoff": 0.55, "beta": 0.04, "d_cutoff": 1.0},
        )
        assert st_feel == 200
        assert abs(res_feel["studio"]["min_cutoff"] - 0.55) < 1e-6
        assert abs(res_feel["studio"]["beta"] - 0.04) < 1e-6
        assert res_feel["studio"]["mirror_state"] is True
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_async_nonblocking_capture_exceeding_browser_timeout_reaches_live_without_keepalive(tmp_path):
    """Exact probe1 repro guard: fast cap.start() + >750ms hardware init must NOT drop to OFF."""
    SlowFakeCapture.instances.clear()

    class NonBlockingAsyncCapture(SlowFakeCapture):
        def start(self):
            def _bg():
                time.sleep(self.open_delay)
                if not self.stop_event.is_set():
                    self.opened = True
                    f = np.full((480, 640, 3), 128, dtype=np.uint8)
                    with self._lock:
                        self._frames.append((time.monotonic(), f))
            threading.Thread(target=_bg, daemon=True).start()
            return self

    class WarmDetector:
        def __init__(self, _cfg):
            pass

        def detect(self, _frame, _ts):
            return [_det(0.5, 0.5)]

        def reset_gate(self):
            return None

        def close(self):
            return None

    def fake_enumerator():
        return [
            CameraDevice(
                index=0,
                device_id="usb:hp",
                instance_key="inst0",
                name="HP TrueVision HD Camera",
                is_virtual=False,
                kind="hardware",
            )
        ]

    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(
        camera=0,
        browser_timeout_ms=750.0,
        camera_open_timeout_s=5.0,
        first_frame_timeout_s=5.0,
        dataset_data_root=str(tmp_path / "ds"),
    )
    runtime = WebRuntime(
        cfg,
        capture_factory=lambda idx: NonBlockingAsyncCapture(idx, open_delay=1.05, close_delay=0.05),
        detector_factory=WarmDetector,
        profile_library=lib,
        camera_enumerator=fake_enumerator,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    runtime.start()
    try:
        st, res = _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "probe1"})
        assert st == 200 and res.get("ok") is True

        deadline = time.monotonic() + 5.0
        live_snap = None
        while time.monotonic() < deadline:
            # Poll /api/state WITHOUT ?client=probe1 (exact repro condition)
            st_poll, snap = _http_json(f"{base}/api/state")
            assert st_poll == 200
            lc = snap["camera"]["lifecycle"]
            if snap.get("camera_ready") and lc.get("state") == CameraState.LIVE.value:
                live_snap = snap
                break
            # Must never silently collapse back to OFF during startup grace
            assert snap.get("enabled") is True, f"Dropped unexpectedly during startup: {snap}"
            time.sleep(0.1)

        assert live_snap is not None, f"Timed out waiting for LIVE: {runtime.snapshot()}"
        assert live_snap.get("error") is None
        _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "probe1"})
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_camera_opener_exception_surfaces_error_and_preserves_error_lifecycle_state(tmp_path):
    class WarmDetector:
        def __init__(self, _cfg):
            pass

        def detect(self, _frame, _ts):
            return []

        def close(self):
            return None

    def failing_capture(_idx):
        raise RuntimeError("Synthetic MSMF device init failure")

    def fake_enumerator():
        return [
            CameraDevice(
                index=0,
                device_id="usb:hp",
                instance_key="inst0",
                name="HP TrueVision HD Camera",
                is_virtual=False,
                kind="hardware",
            )
        ]

    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(camera=0, camera_backend="CAP_DSHOW", dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        capture_factory=failing_capture,
        detector_factory=WarmDetector,
        profile_library=lib,
        camera_enumerator=fake_enumerator,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    runtime.start()
    try:
        st, res = _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "c1"})
        assert st == 200 and res.get("ok") is True

        deadline = time.monotonic() + 3.0
        err_snap = None
        while time.monotonic() < deadline:
            _, snap = _http_json(f"{base}/api/state?client=c1")
            if not snap["enabled"] and snap.get("error"):
                err_snap = snap
                break
            time.sleep(0.05)

        assert err_snap is not None, f"Opener exception was not surfaced: {runtime.snapshot()}"
        assert err_snap["error"]
        assert err_snap["camera"]["lifecycle"]["state"] == CameraState.ERROR.value
        assert err_snap["camera"]["lifecycle"]["error"] is not None
        # Ensure async reaper does not overwrite ERROR -> OFF
        time.sleep(0.15)
        assert runtime.camera_lifecycle.snapshot()["state"] == CameraState.ERROR.value
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_latest_frame_capture_skips_matching_sets_and_falls_back_msmf_to_dshow(monkeypatch):
    import sys
    import cv2
    from airwrite.tracker import LatestFrameCapture

    opened_calls: list[tuple[int, int]] = []
    set_calls: list[tuple[int, int, float]] = []

    class FakeCV2Cap:
        def __init__(self, index: int, backend_flag: int):
            self.index = index
            self.backend_flag = backend_flag
            self._open = True
            self._reads = 0
            self._props = {
                cv2.CAP_PROP_FPS: 30.0,
                cv2.CAP_PROP_FRAME_WIDTH: 640.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
            }

        def isOpened(self):
            return self._open

        def get(self, prop_id):
            return self._props.get(prop_id, -1.0)

        def set(self, prop_id, val):
            set_calls.append((self.backend_flag, prop_id, float(val)))
            return True

        def read(self):
            self._reads += 1
            if self.backend_flag == cv2.CAP_MSMF:
                # MSMF opens but produces zero frames
                return False, None
            return True, np.full((480, 640, 3), 200, dtype=np.uint8)

        def release(self):
            self._open = False

    def fake_vc(idx, flag=cv2.CAP_ANY):
        opened_calls.append((idx, flag))
        return FakeCV2Cap(idx, flag)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cv2, "VideoCapture", fake_vc)

    cap = LatestFrameCapture(0, fps=30.0, backend="CAP_MSMF", width=640, height=480).start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not cap.opened and cap.error is None:
            time.sleep(0.01)
        assert cap.opened is True
        assert cap.error is None
        assert cap.actual_backend == "CAP_DSHOW"
        assert (0, cv2.CAP_MSMF) in opened_calls and (0, cv2.CAP_DSHOW) in opened_calls
        # Matching FPS/W/H must skip redundant .set() calls; only BUFFERSIZE is set.
        set_props = {prop for _bf, prop, _val in set_calls}
        assert cv2.CAP_PROP_FPS not in set_props
        assert cv2.CAP_PROP_FRAME_WIDTH not in set_props
        assert cv2.CAP_PROP_FRAME_HEIGHT not in set_props
        pkt = cap.take()
        assert pkt is not None and pkt[1].shape == (480, 640, 3)
    finally:
        cap.close(timeout=1.0)


def test_runtime_recovers_from_msmf_capture_error_via_dshow_fallback(tmp_path, monkeypatch):
    import sys
    import cv2
    from airwrite.tracker import LatestFrameCapture

    backends_attempted: list[int] = []

    class FakeDShowCap:
        def isOpened(self):
            return True

        def get(self, prop_id):
            return {cv2.CAP_PROP_FPS: 30.0, cv2.CAP_PROP_FRAME_WIDTH: 640.0, cv2.CAP_PROP_FRAME_HEIGHT: 480.0}.get(prop_id, -1.0)

        def set(self, _prop_id, _val):
            return True

        def read(self):
            return True, np.full((480, 640, 3), 180, dtype=np.uint8)

        def release(self):
            return None

    def fake_vc(idx, flag=cv2.CAP_ANY):
        backends_attempted.append(flag)
        if flag == cv2.CAP_MSMF:
            raise RuntimeError("Transient MSMF backend crash")
        return FakeDShowCap()

    class WarmDetector:
        def __init__(self, _cfg):
            pass

        def detect(self, _frame, _ts):
            return [_det(0.5, 0.5)]

        def reset_gate(self):
            return None

        def close(self):
            return None

    def fake_enumerator():
        return [
            CameraDevice(
                index=0,
                device_id="usb:hp",
                instance_key="inst0",
                name="HP TrueVision HD Camera",
                is_virtual=False,
                kind="hardware",
            )
        ]

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cv2, "VideoCapture", fake_vc)

    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(camera=0, camera_backend="CAP_MSMF", dataset_data_root=str(tmp_path / "ds"))
    runtime = WebRuntime(
        cfg,
        capture_factory=LatestFrameCapture,
        detector_factory=WarmDetector,
        profile_library=lib,
        camera_enumerator=fake_enumerator,
        dataset_root=tmp_path / "ds",
    )
    server = make_server(runtime, 0)
    base = f"http://127.0.0.1:{server.server_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    runtime.start()
    try:
        st, res = _http_json(f"{base}/api/command", method="POST", body={"action": "start", "client": "probe1"})
        assert st == 200 and res.get("ok") is True

        deadline = time.monotonic() + 5.0
        live_snap = None
        while time.monotonic() < deadline:
            _, snap = _http_json(f"{base}/api/state?client=probe1")
            if snap.get("camera_ready") and snap["camera"]["lifecycle"]["state"] == CameraState.LIVE.value:
                live_snap = snap
                break
            time.sleep(0.05)

        assert live_snap is not None, f"Runtime did not recover via CAP_DSHOW: {runtime.snapshot()}"
        assert live_snap.get("error") is None
        assert cv2.CAP_MSMF in backends_attempted and cv2.CAP_DSHOW in backends_attempted
        _http_json(f"{base}/api/command", method="POST", body={"action": "stop", "client": "probe1"})
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_collect_instant_start_resume_and_skip_anchor(tmp_path):
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("InstantUser")
    lib.select(entry["id"])

    class InstantDet:
        def detect(self, _frame, _ts):
            return []

        def close(self):
            return None

    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        capture_factory=lambda idx: SlowFakeCapture(idx, open_delay=0.01, close_delay=0.01),
        detector_factory=lambda _c: InstantDet(),
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    rt.start()
    try:
        rt.command({"action": "dataset_consent_accept", "client": "c1", "accepted": True})
        rt.command({"action": "start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not rt.snapshot()["camera_ready"]:
            time.sleep(0.01)
        assert rt.snapshot()["camera_ready"] is True

        # 1) Default & explicit skip_anchor=True jump straight to PROMPT_READY (never ANCHOR_CORNERS)
        rt.command({
            "action": "collect_start",
            "client": "c1",
            "protocol_id": "PILOT",
            "custom_target": "a",
            "skip_anchor": True,
        })
        snap_instant = rt.snapshot()
        assert snap_instant["state"] != "PAUSED"
        assert snap_instant["collect"]["phase"] == RecorderPhase.PROMPT_READY.value
        assert snap_instant["collect"]["prompt"]["target_text"] == "a"
        rt.command({"action": "collect_exit", "client": "c1"})

        # 2) Explicit skip_anchor=False enters anchor; collect_skip_anchor advances directly to PROMPT_READY
        rt.command({
            "action": "collect_start",
            "client": "c1",
            "protocol_id": "PILOT",
            "custom_target": "b",
            "skip_anchor": False,
        })
        assert rt.snapshot()["collect"]["phase"] == RecorderPhase.ANCHOR_HOLD.value
        stuck_sid = rt.snapshot()["collect"]["session_id"]
        rt.command({"action": "collect_skip_anchor", "client": "c1"})
        assert rt.snapshot()["collect"]["phase"] == RecorderPhase.PROMPT_READY.value
        assert rt.snapshot()["collect"]["prompt"]["target_text"] == "b"
        rt.command({"action": "collect_exit", "client": "c1"})

        # 3) Create and close an anchor-stuck session, then resume -> must advance straight to PROMPT_READY
        storage = DatasetStorage(tmp_path / "ds")
        wid = rt.snapshot()["dataset"]["writer_id"]
        dcfg = DatasetConfig(trigger=TriggerType.HOLD_SPACE.value, anchor_hold_seconds=3.0)
        rec_stuck = DatasetRecorder(
            storage,
            writer_id=wid,
            session_id="s_anchor_stuck",
            plan=build_session_plan("PILOT", seed=0, config=dcfg),
            config=dcfg,
            skip_anchor=False,
            async_save=False,
        )
        # Simulate stopping while stuck on ANCHOR_CORNERS
        rec_stuck._phase = RecorderPhase.ANCHOR_CORNERS
        rec_stuck._anchor_corner_idx = 3
        rec_stuck.flush()
        rec_stuck.close()
        assert stuck_sid

        resumed_direct = DatasetRecorder.resume(storage, wid, "s_anchor_stuck", async_save=False)
        assert resumed_direct.state()["phase"] == RecorderPhase.PROMPT_READY.value
        resumed_direct.close()

        rt.command({"action": "collect_resume", "client": "c1", "session_id": "s_anchor_stuck"})
        snap_resumed = rt.snapshot()
        assert snap_resumed["state"] != "PAUSED"
        assert snap_resumed["collect"]["phase"] == RecorderPhase.PROMPT_READY.value
    finally:
        rt.close()


def test_toggle_space_syncs_collect_and_never_collapses_on_keyup(tmp_path):
    from core.dataset import RecorderPhase

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("ToggleUser")
    lib.select(entry["id"])

    tip_pos = {"x": 0.40}

    class MovingDet:
        def detect(self, _frame, _ts):
            x = tip_pos["x"]
            lm = np.zeros((21, 3), dtype=np.float32)
            lm[0] = [x, 0.64, 0.0]
            lm[5] = [x - 0.02, 0.50, 0.0]
            lm[9] = [x, 0.50, 0.0]
            lm[13] = [x + 0.03, 0.50, 0.0]
            lm[17] = [x + 0.06, 0.50, 0.0]
            lm[6] = [x, 0.41, -0.01]
            lm[7] = [x, 0.39, -0.01]
            lm[8] = [x, 0.37, -0.02]
            lm[4] = [x - 0.14, 0.54, 0.0]
            return [Detection(landmarks=lm, confidence=0.95, handedness="Right")]

        def reset_gate(self):
            return None

        def close(self):
            return None

    class StreamCap:
        def __init__(self, _idx):
            self.actual_width, self.actual_height, self.actual_fps = 320, 240, 30.0
            self.opened, self.released, self.error = True, False, None

        def start(self):
            return self

        def take(self):
            if self.released:
                return None
            time.sleep(0.015)
            return time.monotonic(), np.full((240, 320, 3), 120, dtype=np.uint8)

        def release(self):
            self.released = True

        def close(self, timeout=1.0):
            self.release()

    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space", recovery_frames=1),
        capture_factory=StreamCap,
        detector_factory=lambda _c: MovingDet(),
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    rt.start()
    try:
        rt.command({"action": "dataset_consent_accept", "client": "c1", "accepted": True})
        rt.command({"action": "start", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            s = rt.snapshot()
            if s["camera_ready"] and s["finger_detected"] and s["state"] == "HOVER":
                break
            time.sleep(0.01)
        assert rt.snapshot()["state"] == "HOVER"

        # Start Collect with TOGGLE_SPACE while runtime previously had HOLD_SPACE -> must sync BOTH
        rt.command({
            "action": "collect_start",
            "client": "c1",
            "protocol_id": "PILOT",
            "trigger": "TOGGLE_SPACE",
            "custom_target": "a",
            "skip_anchor": True,
        })
        snap0 = rt.snapshot()
        assert snap0["trigger"] == "toggle_space"
        assert snap0["collect"]["trigger_type"] == "TOGGLE_SPACE"
        assert snap0["collect"]["phase"] == RecorderPhase.PROMPT_READY.value

        # Keydown #1 toggles WRITING ON
        rt.command({"action": "space", "client": "c1", "held": True})
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and rt.snapshot()["state"] != "WRITING":
            time.sleep(0.01)
        assert rt.snapshot()["state"] == "WRITING"

        # Even if a keyup (held=False) arrives while moving, TOGGLE_SPACE MUST stay WRITING (no single-dot collapse)
        rt.command({"action": "space", "client": "c1", "held": False})
        for step in range(10):
            tip_pos["x"] = 0.42 + step * 0.025
            time.sleep(0.025)
        mid_snap = rt.snapshot()
        assert rt.worker.is_alive()
        assert mid_snap["state"] == "WRITING"
        assert mid_snap["active"] is not None and len(mid_snap["active"]) >= 6

        # Keydown #2 toggles WRITING OFF cleanly -> HOVER with a full multi-point stroke
        rt.command({"action": "space", "client": "c1", "held": True})
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and rt.snapshot()["state"] != "HOVER":
            time.sleep(0.01)
        after_snap = rt.snapshot()
        assert rt.worker.is_alive()
        assert after_snap["state"] == "HOVER"
        assert after_snap["strokes"] == 1 and after_snap["ink"] and len(after_snap["ink"][0]) >= 6
    finally:
        rt.close()


def test_inference_worker_survives_transient_observe_exception_and_recovers(tmp_path):
    """Ensure transient per-frame errors surface in /api/state without killing airwrite-inference."""
    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create("ResilienceUser", tracking_mode="ANYONE_HAND", trigger_mode="toggle_space")
    lib.select(entry["id"])

    class MovingDet:
        def detect(self, _frame, _ts):
            lm = np.zeros((21, 3), dtype=np.float32)
            lm[0] = [0.50, 0.64, 0.0]
            lm[5] = [0.48, 0.50, 0.0]
            lm[9] = [0.50, 0.50, 0.0]
            lm[13] = [0.53, 0.50, 0.0]
            lm[17] = [0.56, 0.50, 0.0]
            lm[6] = [0.50, 0.41, -0.01]
            lm[7] = [0.50, 0.39, -0.01]
            lm[8] = [0.50, 0.37, -0.02]
            lm[4] = [0.36, 0.54, 0.0]
            return [Detection(landmarks=lm, confidence=0.95, handedness="Right")]

        def reset_gate(self):
            return None

        def close(self):
            return None

    class StreamCap:
        def __init__(self, _idx):
            self.actual_width, self.actual_height, self.actual_fps = 320, 240, 30.0
            self.opened, self.released, self.error = True, False, None

        def start(self):
            return self

        def take(self):
            if self.released:
                return None
            time.sleep(0.015)
            return time.monotonic(), np.full((240, 320, 3), 120, dtype=np.uint8)

        def release(self):
            self.released = True

        def close(self, timeout=1.0):
            self.release()

    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="toggle_space", recovery_frames=1),
        capture_factory=StreamCap,
        detector_factory=lambda _c: MovingDet(),
        profile_library=lib,
        dataset_root=tmp_path / "ds",
    )
    orig_observe = rt._observe_track
    fail_once = {"remaining": 2, "caught_error": None}

    def flaky_observe(*args, **kwargs):
        if fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise RuntimeError("Simulated per-frame observation failure")
        return orig_observe(*args, **kwargs)

    rt._observe_track = flaky_observe
    assert rt._safe_map_reach_locked(None) is None
    assert rt._safe_map_reach_locked((float("nan"), 0.5)) is None
    rt.start()
    try:
        rt.command({"action": "start", "client": "c1"})
        saw_err = False
        recovered = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = rt.snapshot()
            if snap.get("tracker_error") and snap.get("error"):
                saw_err = True
                fail_once["caught_error"] = snap["error"]
            if (
                saw_err
                and snap["camera_ready"]
                and snap["hand_detected"]
                and snap["finger_detected"]
                and snap["reason"] == "OK"
                and snap.get("tracker_error") is None
                and snap.get("error") is None
            ):
                recovered = True
                break
            time.sleep(0.015)

        assert rt.worker.is_alive(), "airwrite-inference thread must stay alive after transient exception"
        assert saw_err, "Transient inference error should surface in /api/state"
        assert "Simulated per-frame observation failure" in str(fail_once["caught_error"])
        assert recovered, f"Pipeline should recover cleanly after transient error: {rt.snapshot()}"
    finally:
        rt.close()
