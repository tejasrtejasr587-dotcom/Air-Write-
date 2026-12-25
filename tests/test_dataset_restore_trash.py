"""Tests for recoverable Trash Bin, soft-delete/merge-safe restore, and sample un-discard."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import numpy as np

from airwrite.config import Config
from airwrite.web import WebRuntime, make_server
from core.dataset.combined_model import collect_writer_training_features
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


def _post_cmd(port: int, payload: dict) -> tuple[int, dict]:
    body = {"client": "test-client", **payload}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/command",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Airwrite": "1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get_json(port: int, path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _save_session(rt: WebRuntime, writer_id: str, session_id: str, created_at: float, targets: list[str]) -> None:
    rt.dataset_storage.save_consent(writer_id, accepted=True, timestamp=100.0)
    n = len(targets) * 6 + 2
    lm = np.zeros((n, 21, 3), dtype=np.float32)
    samples: list[DatasetSample] = []
    for i, t in enumerate(targets):
        sf, ef = i * 6, (i + 1) * 6
        for fi in range(sf, ef):
            lm[fi, 0, :2] = (0.5, 0.85)
            lm[fi, 9, :2] = (0.5, 0.60)
            lm[fi, 8, :2] = (0.25 + 0.08 * (fi - sf), 0.35 + 0.05 * i)
        samples.append(
            DatasetSample(
                sample_id=f"{session_id}_s{i+1}",
                target_text=t,
                label_type="LETTER",
                confirmed=True,
                start_frame=sf,
                end_frame=ef,
                block_id=0,
                prompt_id=f"p{i+1}",
                visible_hand_pct=98.0,
                measured_fps=28.0,
                guide_mode="ghost",
                condition_tags={"lighting": "bright"},
                attempt_index=i + 1,
                finger="index",
                strokes_2d=[
                    {
                        "raw_points": [[float(lm[fi, 8, 0] * 640), float(lm[fi, 8, 1] * 480)] for fi in range(sf, ef)],
                        "display_points": [[float(lm[fi, 8, 0] * 640), float(lm[fi, 8, 1] * 480)] for fi in range(sf, ef)],
                    }
                ],
            )
        )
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
        measured_fps=np.full(n, 28.0, dtype=np.float32),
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


def test_sample_discard_restore_session_trash_writer_merge_and_purge(tmp_path):
    lib = ProfileLibrary(tmp_path / "profiles")
    entry = lib.create("TrashUser")
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(),
        dataset_root=tmp_path / "ds",
        profile_library=lib,
    )
    wid = rt._writer_id_locked()
    assert wid is not None
    assert rt.enabled is False  # camera OFF, uncalibrated

    _save_session(rt, wid, "s_one", created_at=100.0, targets=["a", "a", "b"])

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Sample discard -> trash lists 2 discarded -> restore 1 + target-wide restore
        st, bd = _post_cmd(
            port,
            {
                "action": "dataset_samples_bulk_discard",
                "writer_id": wid,
                "samples": [
                    {"session_id": "s_one", "sample_id": "s_one_s1"},
                    {"session_id": "s_one", "sample_id": "s_one_s2"},
                ],
            },
        )
        assert st == 200 and bd["discarded_count"] == 2

        st, tr = _get_json(port, "/api/dataset/trash")
        assert st == 200 and tr["discarded_count"] == 2 and tr["trashed_count"] == 0

        st, r1 = _post_cmd(
            port,
            {
                "action": "dataset_samples_restore",
                "writer_id": wid,
                "samples": [{"session_id": "s_one", "sample_id": "s_one_s1"}],
            },
        )
        assert st == 200 and r1["restored_count"] == 1

        st, r2 = _post_cmd(
            port,
            {"action": "dataset_samples_restore", "writer_id": wid, "target": "a"},
        )
        assert st == 200 and r2["restored_count"] == 1

        st, hist = _get_json(port, "/api/dataset/target_history?target=a&include_discarded=0")
        assert st == 200 and hist["total_count"] == 2
        reloaded = rt.dataset_storage.load_session(wid, "s_one")
        for smp in reloaded.samples[:2]:
            assert smp.discarded is False
            assert smp.guide_mode == "ghost"
            assert smp.condition_tags == {"lighting": "bright"}

        # 2. Soft-delete session -> excluded from list_sessions() & training -> restore cleanly
        st, ts = _post_cmd(
            port,
            {"action": "dataset_trash_session", "writer_id": wid, "session_id": "s_one"},
        )
        assert st == 200 and ts["ok"] is True and ts["kind"] == "session"
        assert rt.dataset_storage.list_sessions(writer_id=wid) == []
        feats_empty, _ = collect_writer_training_features(rt.dataset_storage, wid)
        assert feats_empty == []

        st, tr2 = _get_json(port, "/api/dataset/trash")
        assert st == 200 and tr2["trashed_count"] == 1
        sess_trash_id = tr2["trashed_items"][0]["trash_id"]

        st, rs = _post_cmd(port, {"action": "dataset_restore_trash", "trash_id": sess_trash_id})
        assert st == 200 and rs["ok"] is True and rs["restored_samples"] == 3
        assert len(rt.dataset_storage.list_sessions(writer_id=wid)) == 1
        assert rt.dataset_storage.load_session(wid, "s_one").num_frames > 0

        # 3. Whole-writer soft-delete via move_to_trash=True -> create brand-new s_two -> merge-safe restore
        st, tw = _post_cmd(port, {"action": "dataset_delete_my_data", "move_to_trash": True})
        assert st == 200 and tw["ok"] is True and tw["kind"] == "writer"
        assert rt.dataset_storage.list_sessions(writer_id=wid) == []

        _save_session(rt, wid, "s_two", created_at=200.0, targets=["c", "d"])
        st, tr3 = _get_json(port, "/api/dataset/trash")
        assert st == 200 and tr3["trashed_count"] == 1
        writer_trash_id = tr3["trashed_items"][0]["trash_id"]

        st, rw = _post_cmd(port, {"action": "dataset_restore_trash", "trash_id": writer_trash_id})
        assert st == 200 and rw["ok"] is True
        sids = {r["session_id"] for r in rt.dataset_storage.list_sessions(writer_id=wid)}
        assert sids == {"s_one", "s_two"}

        # 4. Trash a session and permanently purge _trash/
        st, ts2 = _post_cmd(
            port,
            {"action": "dataset_trash_session", "writer_id": wid, "session_id": "s_two"},
        )
        assert st == 200
        st, pg = _post_cmd(port, {"action": "dataset_purge_trash", "empty_all": True})
        assert st == 200 and pg["purged_count"] == 1
        st, tr4 = _get_json(port, "/api/dataset/trash")
        assert st == 200 and tr4["trashed_count"] == 0

        # 5. Default dataset_delete_my_data (without move_to_trash) still permanently deletes
        st, pd = _post_cmd(port, {"action": "dataset_delete_my_data"})
        assert st == 200 and pd["ok"] is True
        assert rt.dataset_storage.list_sessions(writer_id=wid) == []
        st, tr5 = _get_json(port, "/api/dataset/trash")
        assert st == 200 and tr5["trashed_count"] == 0
    finally:
        server.shutdown()
        rt.close()


def test_web_html_contains_trash_and_restore_ids():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    for el_id in (
        "collectRestoreTargetBtn",
        "collectOpenTrashBtn",
        "collectBulkRestoreBtn",
        "calibDbTrashBtn",
        "datasetTrashPanel",
        "calibDbTrashSessionBtn",
    ):
        assert f'id="{el_id}"' in html, f"Missing #{el_id}"
    # Confirm trash panel appears before inline <script> so event bindings attach immediately.
    assert html.index('id="datasetTrashPanel"') < html.index('<script src="/typography.js">')
