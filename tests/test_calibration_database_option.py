"""Tests for GET /api/database/overview, #calibDatabasePanel DOM contract, and zero /api/state polling regression."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np

from airwrite.config import Config
from airwrite.web import WebRuntime, make_server
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    PenStateQuality,
)
from core.profile_storage import ProfileLibrary


def _seed_session(rt: WebRuntime, writer_id: str, session_id: str) -> None:
    rt.dataset_storage.save_consent(writer_id, accepted=True, timestamp=100.0)
    n = 6
    sess = DatasetSession(
        metadata=DatasetSessionMetadata(
            writer_id=writer_id,
            session_id=session_id,
            protocol_id="PILOT",
            hand="Right",
            mirror_state=True,
            trigger_type="HOLD_SPACE",
            pen_state_quality=PenStateQuality.EXACT.value,
            camera_fingerprint=CameraFingerprint("FakeCam", 640, 480, 30.0),
            software_version="test",
            config_hash=rt.dataset_config.config_hash(),
            consent=ConsentMetadata(version="1.0", timestamp=100.0, writer_id=writer_id),
            data_origin=DataOrigin.SYNTHETIC.value,
            created_at=100.0,
        ),
        samples=[
            DatasetSample(sample_id="s1", target_text="a", label_type="LETTER", confirmed=True, start_frame=0, end_frame=1, block_id=0, prompt_id="p1", visible_hand_pct=100.0, measured_fps=30.0),
            DatasetSample(sample_id="s2", target_text="b", label_type="LETTER", confirmed=True, start_frame=2, end_frame=3, block_id=0, prompt_id="p2", visible_hand_pct=96.0, measured_fps=29.0),
            DatasetSample(sample_id="s3", target_text="0", label_type="DIGIT", confirmed=True, start_frame=4, end_frame=5, block_id=0, prompt_id="p3", visible_hand_pct=98.0, measured_fps=28.5),
        ],
        t=np.linspace(0.0, 0.165, n, dtype=np.float64),
        frame_age_ms=np.full(n, 5.0, dtype=np.float32),
        measured_fps=np.full(n, 30.0, dtype=np.float32),
        seconds_since_rest=np.linspace(0.0, 0.165, n, dtype=np.float32),
        landmarks_raw=np.zeros((n, 21, 3), dtype=np.float32),
        handedness=np.array(["Right"] * n, dtype="U8"),
        confidence=np.full(n, 0.95, dtype=np.float32),
        tracking_valid=np.ones(n, dtype=np.bool_),
        invalid_reason=np.array(["OK"] * n, dtype="U20"),
        trigger_signal=np.ones(n, dtype=np.float32),
        pen_state=np.array(["INK"] * n, dtype="U8"),
    )
    rt.dataset_storage.save_session(sess)


def test_database_overview_empty_and_populated_and_zero_state_poll_scan(tmp_path):
    rt = WebRuntime(
        Config(),
        dataset_root=tmp_path / "ds",
        profile_library=ProfileLibrary(tmp_path / "profiles"),
    )
    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Empty dataset returns HTTP 200 with zero counts.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/database/overview") as resp:
            assert resp.status == 200
            d0 = json.loads(resp.read().decode("utf-8"))
        assert d0["summary"]["session_count"] == 0
        assert d0["summary"]["total_samples"] == 0
        assert d0["sessions"] == []

        # 2. Populated synthetic session ('a', 'b', '0').
        _seed_session(rt, "w_dbtest", "s_db1")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/database/overview") as resp:
            assert resp.status == 200
            d1 = json.loads(resp.read().decode("utf-8"))
        assert d1["summary"]["session_count"] == 1
        assert d1["summary"]["total_samples"] == 3
        assert d1["summary"]["disk_bytes"] > 0
        assert d1["coverage"]["lowercase_az"]["a"] >= 1
        assert d1["coverage"]["lowercase_az"]["b"] >= 1
        assert d1["coverage"]["digits_09"]["0"] >= 1

        # 3. Polling /api/state must NOT scan dataset_storage.list_sessions() repeatedly.
        calls = 0
        orig_list = rt.dataset_storage.list_sessions

        def _counting_list(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_list(*args, **kwargs)

        rt.dataset_storage.list_sessions = _counting_list
        for _ in range(4):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                assert resp.status == 200
                resp.read()
        assert calls == 0, f"Expected 0 list_sessions() calls during /api/state polls, got {calls}"
    finally:
        server.shutdown()
        rt.close()


def test_web_html_contains_database_controls_inside_stage_calib():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    start = html.index('id="stageCalib"')
    end = html.index('id="stageBoard"')
    block = html[start:end]
    for el_id in (
        "calibTabWizardBtn",
        "calibTabDatabaseBtn",
        "calibDatabasePanel",
        "calibDbCoverageGrid",
        "calibDbSessionSelect",
        "calibDbSampleSelect",
        "calibDbReplayCanvas",
        "calibDbRefreshBtn",
        "calibDbCollectBtn",
        "calibDbExportBtn",
        "calibDbDeleteWriterBtn",
    ):
        assert f'id="{el_id}"' in block, f"Missing #{el_id} inside #stageCalib"
