"""Tests for GET /api/calibration/data, reset_calibration_defaults, and #stageCalib UI."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

from airwrite.config import Config
from airwrite.web import WebRuntime, make_server
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSession,
    DatasetSessionMetadata,
    PenStateQuality,
)
from core.personalization import PersonalProfile
from core.profile_storage import PROFILE_FILENAME, ProfileLibrary, ProfileStorage
import numpy as np


def test_calibration_data_endpoint_defaults_saved_and_reset(tmp_path):
    ds_root = tmp_path / "ds"
    rt = WebRuntime(
        Config(),
        dataset_root=ds_root,
        profile_library=ProfileLibrary(tmp_path / "profiles"),
    )
    prof_dir = tmp_path / "prof_test"
    prof_dir.mkdir()
    prof_file = prof_dir / PROFILE_FILENAME
    ps = PersonalProfile(
        handedness="Right",
        dataset_writer_id="writer_caltest",
        reach_box=(0.21, 0.11, 0.84, 0.79),
        min_cutoff=1.12,
        beta=0.02,
        d_cutoff=0.9,
        short_calibration={"rms_jitter": 0.0055, "saved_at": 1700000000.0},
    )
    ProfileStorage(prof_file).save(ps)

    # Seed one dataset session in tmp_path so reset_calibration_defaults proves dataset untouched.
    rt.dataset_storage.save_consent("writer_caltest", accepted=True, timestamp=100.0)
    sess = DatasetSession(
        metadata=DatasetSessionMetadata(
            writer_id="writer_caltest",
            session_id="s_keep_me",
            protocol_id="PILOT",
            hand="Right",
            mirror_state=True,
            trigger_type="HOLD_SPACE",
            pen_state_quality=PenStateQuality.EXACT.value,
            camera_fingerprint=CameraFingerprint("FakeCam", 640, 480, 30.0),
            software_version="test",
            config_hash=rt.dataset_config.config_hash(),
            consent=ConsentMetadata(version="1.0", timestamp=100.0, writer_id="writer_caltest"),
            data_origin=DataOrigin.SYNTHETIC.value,
            created_at=100.0,
        ),
        t=np.array([0.0, 0.033], dtype=np.float64),
        frame_age_ms=np.array([5.0, 5.0], dtype=np.float32),
        measured_fps=np.array([30.0, 30.0], dtype=np.float32),
        seconds_since_rest=np.array([0.0, 0.033], dtype=np.float32),
        landmarks_raw=np.zeros((2, 21, 3), dtype=np.float32),
        handedness=np.array(["Right", "Right"], dtype="U8"),
        confidence=np.array([0.95, 0.95], dtype=np.float32),
        tracking_valid=np.array([True, True], dtype=np.bool_),
        invalid_reason=np.array(["OK", "OK"], dtype="U20"),
        trigger_signal=np.array([0.0, 1.0], dtype=np.float32),
        pen_state=np.array(["TRANSIT", "INK"], dtype="U8"),
    )
    rt.dataset_storage.save_session(sess)

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Fresh uncalibrated defaults.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/calibration/data") as resp:
            assert resp.status == 200
            d0 = json.loads(resp.read().decode("utf-8"))
        assert d0["calibration"]["using_defaults"] is True
        assert set(("profile", "calibration", "dataset_summary", "raw_profile_json")).issubset(d0.keys())

        # 2. Apply saved profile with calibration + verify matching reach_box, rms_jitter, dataset_summary.
        with rt.lock:
            rt.profile = {"id": "p1", "name": "TEJU", "folder": str(prof_dir)}
            rt.profile_settings = ps
            rt.config = ps.to_config()
            rt._dataset_cache_dirty = True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/calibration/data") as resp:
            assert resp.status == 200
            d1 = json.loads(resp.read().decode("utf-8"))
        assert d1["calibration"]["using_defaults"] is False
        assert d1["calibration"]["reach_box"] == [0.21, 0.11, 0.84, 0.79]
        assert d1["calibration"]["rms_jitter"] == 0.0055
        assert d1["profile"]["name"] == "TEJU"
        assert d1["dataset_summary"]["session_count"] == 1

        # 3. reset_calibration_defaults restores safe defaults while keeping board unlocked & dataset intact.
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/command",
            data=json.dumps({"action": "reset_calibration_defaults", "client": "c1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Airwrite": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["ok"] is True and res["board_unlocked"] is True
        d2 = res["calibration_data"]
        assert d2["calibration"]["using_defaults"] is True
        assert d2["calibration"]["reach_box"] == [0.15, 0.15, 0.85, 0.85]
        assert d2["dataset_summary"]["session_count"] == 1
        assert rt.gate_info["board_unlocked"] is True
    finally:
        server.shutdown()
        rt.close()


def test_web_html_contains_all_calibration_data_controls_inside_stage_calib():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    start = html.index('id="stageCalib"')
    end = html.index('id="stageBoard"')
    block = html[start:end]
    for el_id in (
        "calibOpenDataBtn",
        "calibGoCollectBtn",
        "calibGoQcBtn",
        "calibDataSummaryCard",
        "calibDataDrawer",
        "calibCopyJsonBtn",
        "calibExportJsonBtn",
        "calibResetDefaultsBtn",
        "calibRawJsonPre",
    ):
        assert f'id="{el_id}"' in block, f"Missing #{el_id} inside #stageCalib"
