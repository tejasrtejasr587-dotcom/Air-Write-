"""Tests for GET /api/dataset/target_history, preview_strokes normalization, and #collectLetterHistoryPanel DOM."""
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


def _save_synth_session(rt: WebRuntime, writer_id: str, session_id: str, created_at: float, samples: list[DatasetSample]) -> None:
    rt.dataset_storage.save_consent(writer_id, accepted=True, timestamp=100.0)
    n = max(s.end_frame for s in samples) + 1
    lm = np.zeros((n, 21, 3), dtype=np.float32)
    for fi in range(n):
        lm[fi, 8, 0] = 0.25 + 0.45 * (fi / max(1, n - 1))
        lm[fi, 8, 1] = 0.35 + 0.15 * np.sin(fi * 0.7)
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
            created_at=created_at,
        ),
        samples=samples,
        t=np.linspace(0.0, n * 0.033, n, dtype=np.float64),
        frame_age_ms=np.full(n, 5.0, dtype=np.float32),
        measured_fps=np.full(n, 30.0, dtype=np.float32),
        seconds_since_rest=np.linspace(0.0, n * 0.033, n, dtype=np.float32),
        landmarks_raw=lm,
        handedness=np.array(["Right"] * n, dtype="U8"),
        confidence=np.full(n, 0.95, dtype=np.float32),
        tracking_valid=np.ones(n, dtype=np.bool_),
        invalid_reason=np.array(["OK"] * n, dtype="U20"),
        trigger_signal=np.ones(n, dtype=np.float32),
        pen_state=np.array(["INK"] * n, dtype="U8"),
    )
    rt.dataset_storage.save_session(sess)


def test_target_history_across_sessions_discarded_filter_empty_and_zero_poll_scan(tmp_path):
    rt = WebRuntime(
        Config(),
        dataset_root=tmp_path / "ds",
        profile_library=ProfileLibrary(tmp_path / "profiles"),
    )
    _save_synth_session(
        rt,
        "w_hist",
        "s_hist_1",
        created_at=100.0,
        samples=[
            DatasetSample(sample_id="a1", target_text="a", label_type="LETTER", confirmed=True, start_frame=0, end_frame=4, block_id=0, prompt_id="p1", visible_hand_pct=99.0, measured_fps=29.0, attempt_index=1),
            DatasetSample(sample_id="b1", target_text="b", label_type="LETTER", confirmed=True, start_frame=5, end_frame=9, block_id=0, prompt_id="p2", visible_hand_pct=98.0, measured_fps=28.0, attempt_index=1),
            DatasetSample(sample_id="adisc", target_text="a", label_type="LETTER", confirmed=False, start_frame=10, end_frame=13, block_id=0, prompt_id="p3", discarded=True, visible_hand_pct=90.0, measured_fps=20.0, attempt_index=2),
        ],
    )
    _save_synth_session(
        rt,
        "w_hist",
        "s_hist_2",
        created_at=200.0,
        samples=[
            DatasetSample(sample_id="a2", target_text="a", label_type="LETTER", confirmed=True, start_frame=0, end_frame=5, block_id=0, prompt_id="p1", visible_hand_pct=100.0, measured_fps=30.0, attempt_index=1),
        ],
    )

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. include_discarded=0 returns only non-discarded 'a' across 2 sessions, newest first.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dataset/target_history?target=a&include_discarded=0") as resp:
            assert resp.status == 200
            d = json.loads(resp.read().decode("utf-8"))
        assert d["ok"] is True
        assert d["total_count"] == 2
        assert d["session_count"] == 2
        assert d["discarded_count"] == 1
        assert [s["sample_id"] for s in d["samples"]] == ["a2", "a1"]
        for s in d["samples"]:
            assert s["preview_strokes"]
            for st in s["preview_strokes"]:
                for px, py in st:
                    assert 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0

        # 2. include_discarded=1 includes discarded 'a'.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dataset/target_history?target=a&include_discarded=1") as resp:
            assert resp.status == 200
            d_all = json.loads(resp.read().decode("utf-8"))
        assert d_all["total_count"] == 3
        assert any(s["status"] == "DISCARDED" for s in d_all["samples"])

        # 3. Unknown character returns HTTP 200 with empty list.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dataset/target_history?target=Z") as resp:
            assert resp.status == 200
            dz = json.loads(resp.read().decode("utf-8"))
        assert dz["total_count"] == 0 and dz["samples"] == []

        # 4. Polling /api/state must NOT trigger disk scans / list_sessions.
        calls = 0
        orig_list = rt.dataset_storage.list_sessions

        def _counting(*a, **kw):
            nonlocal calls
            calls += 1
            return orig_list(*a, **kw)

        rt.dataset_storage.list_sessions = _counting
        for _ in range(4):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                assert resp.status == 200
                resp.read()
        assert calls == 0
    finally:
        server.shutdown()
        rt.close()


def test_downsample_norm_strokes_accepts_dict_and_list_formats():
    dict_strokes = [
        {
            "raw_points": [[428.75, 141.08], [450.0, 160.0], [470.0, 145.0]],
            "display_points": [[428.75, 141.08], [449.5, 159.0], [469.5, 145.5]],
        }
    ]
    norm = WebRuntime._downsample_norm_strokes(dict_strokes)
    assert len(norm) == 1 and len(norm[0]) == 3
    for px, py in norm[0]:
        assert 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0

    # Mixed/malformed entries are safely ignored instead of raising ValueError.
    assert WebRuntime._downsample_norm_strokes(["raw_points", [{"x": 10.0, "y": 20.0}, {"x": 30.0, "y": 40.0}]]) == [
        [[0.1, 0.1], [0.9, 0.9]]
    ]


def test_web_html_contains_collect_letter_history_panel_inside_stage_collect():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    start = html.index('id="stageCollect"')
    end = html.index('id="stageTrain"')
    block = html[start:end]
    for el_id in (
        "collectLetterHistoryPanel",
        "collectLetterHistoryGrid",
        "collectHistoryShowDiscarded",
        "collectHistoryRefreshBtn",
        "collectHistoryReplayCanvas",
    ):
        assert f'id="{el_id}"' in block, f"Missing #{el_id} inside #stageCollect"
