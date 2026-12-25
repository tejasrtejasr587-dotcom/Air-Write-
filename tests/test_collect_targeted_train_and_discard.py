"""Regression tests for Discard/Revise calibration-unlock, bulk discard, and targeted training."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import urllib.error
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


def _post_cmd(port: int, payload: dict) -> tuple[int, dict]:
    body = {"client": "test-client", **payload}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/command",
        data=data,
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


def _save_synth_session(
    rt: WebRuntime,
    writer_id: str,
    session_id: str,
    created_at: float,
    sample_specs: list[tuple[str, str, int, int, bool]],
) -> None:
    """Save a synthetic session with distinct trajectories per target letter."""
    rt.dataset_storage.save_consent(writer_id, accepted=True, timestamp=100.0)
    total_frames = max(ef for _, _, _, ef, _ in sample_specs) + 2
    lm = np.zeros((total_frames, 21, 3), dtype=np.float32)
    samples: list[DatasetSample] = []

    for idx, (sid, target, sf, ef, flagged) in enumerate(sample_specs):
        span = max(1, ef - sf - 1)
        for k, fi in enumerate(range(sf, ef)):
            u = k / span
            if target == "a":
                x = 0.5 + 0.14 * np.cos(2 * np.pi * u)
                y = 0.5 + 0.14 * np.sin(2 * np.pi * u)
            elif target == "b":
                x = 0.35 + (0.0 if u < 0.5 else 0.18 * np.sin(np.pi * (u - 0.5) * 2.0))
                y = 0.25 + 0.45 * u
            else:
                x = 0.2 + 0.55 * u
                y = 0.3 + 0.35 * (1.0 - u)
            lm[fi, 0, :2] = (0.5, 0.85)
            lm[fi, 9, :2] = (0.5, 0.60)
            lm[fi, 8, :2] = (float(x), float(y))

        samples.append(
            DatasetSample(
                sample_id=sid,
                target_text=target,
                label_type="LETTER",
                confirmed=True,
                start_frame=sf,
                end_frame=ef,
                block_id=0,
                prompt_id=f"p_{idx}",
                fps_flag=flagged,
                visible_hand_pct=96.0 if not flagged else 60.0,
                measured_fps=28.0 if not flagged else 10.0,
                attempt_index=idx + 1,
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
        t=np.linspace(0.0, total_frames * 0.033, total_frames, dtype=np.float64),
        frame_age_ms=np.full(total_frames, 5.0, dtype=np.float32),
        measured_fps=np.full(total_frames, 28.0, dtype=np.float32),
        seconds_since_rest=np.linspace(0.0, total_frames * 0.033, total_frames, dtype=np.float32),
        landmarks_raw=lm,
        handedness=np.array(["Right"] * total_frames, dtype="U8"),
        confidence=np.full(total_frames, 0.95, dtype=np.float32),
        tracking_valid=np.ones(total_frames, dtype=np.bool_),
        invalid_reason=np.array(["OK"] * total_frames, dtype="U20"),
        trigger_signal=np.ones(total_frames, dtype=np.float32),
        pen_state=np.array(["INK"] * total_frames, dtype="U8"),
    )
    rt.dataset_storage.save_session(sess)


def _wait_targeted_job(port: int, writer_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, body = _get_json(port, f"/api/training/targeted_status?writer_id={writer_id}")
        assert st == 200
        if body.get("status") != "RUNNING":
            return body
        time.sleep(0.05)
    raise AssertionError("Targeted training job timed out")


def test_revise_discard_bulk_discard_restore_and_targeted_train_unlocked(tmp_path):
    rt = WebRuntime(
        Config(),
        dataset_root=tmp_path / "ds",
        profile_library=ProfileLibrary(tmp_path / "profiles"),
    )
    wid = "w_tgt"
    # Fresh uncalibrated runtime, camera OFF.
    assert rt.enabled is False

    # Session 1: 3 'a', 3 'b', 2 'c'
    _save_synth_session(
        rt,
        wid,
        "s_tgt_1",
        created_at=100.0,
        sample_specs=[
            ("a1", "a", 0, 8, False),
            ("a2", "a", 8, 16, False),
            ("a3", "a", 16, 24, True),
            ("b1", "b", 24, 32, False),
            ("b2", "b", 32, 40, False),
            ("b3", "b", 40, 48, False),
            ("c1", "c", 48, 56, False),
            ("c2", "c", 56, 64, False),
        ],
    )
    # Session 2: 2 'a', 2 'b', 2 'c' (enables MULTI_SESSION validation)
    _save_synth_session(
        rt,
        wid,
        "s_tgt_2",
        created_at=200.0,
        sample_specs=[
            ("a4", "a", 0, 8, False),
            ("a5", "a", 8, 16, False),
            ("b4", "b", 16, 24, False),
            ("b5", "b", 24, 32, False),
            ("c3", "c", 32, 40, False),
            ("c4", "c", 40, 48, False),
        ],
    )

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Regression: shorthand {status: "discarded"} must succeed with HTTP 200 (never INVALID_STATE).
        st, body = _post_cmd(
            port,
            {
                "action": "dataset_sample_revise",
                "writer_id": wid,
                "session_id": "s_tgt_1",
                "sample_id": "a1",
                "status": "discarded",
            },
        )
        assert st == 200 and body["ok"] is True and body["discarded"] is True

        # Ensure strokes_2d & attempt_index survived revise_sample_label!
        reloaded_a1 = rt.dataset_storage.load_session(wid, "s_tgt_1").samples[0]
        assert reloaded_a1.discarded is True
        assert reloaded_a1.strokes_2d is not None and len(reloaded_a1.strokes_2d) == 1
        assert reloaded_a1.attempt_index == 1

        # 2. Targeted bulk discard on 2 more 'a' samples
        st, bulk = _post_cmd(
            port,
            {
                "action": "dataset_samples_bulk_discard",
                "writer_id": wid,
                "reason": "messy_test",
                "samples": [
                    {"session_id": "s_tgt_1", "sample_id": "a2"},
                    {"session_id": "s_tgt_1", "sample_id": "a3"},
                ],
            },
        )
        assert st == 200 and bulk["ok"] is True and bulk["discarded_count"] == 2 and bulk["errors"] == []

        # Set active writer for target_history checks via profile metadata shortcut
        rt.profile_settings = type("_PS", (), {"dataset_writer_id": wid})()
        st, hist_clean = _get_json(port, "/api/dataset/target_history?target=a&include_discarded=0")
        assert st == 200 and hist_clean["total_count"] == 2  # only a4, a5 left in s_tgt_2

        # Restore a2 non-destructively
        st, rest = _post_cmd(
            port,
            {
                "action": "dataset_sample_revise",
                "writer_id": wid,
                "session_id": "s_tgt_1",
                "sample_id": "a2",
                "revision_action": "RESTORE",
            },
        )
        assert st == 200 and rest["ok"] is True and rest["discarded"] is False
        st, hist_after = _get_json(port, "/api/dataset/target_history?target=a&include_discarded=0")
        assert st == 200 and hist_after["total_count"] == 3  # a2, a4, a5

        # 3. Targeted Train "a" (1-letter focus mode, camera OFF, uncalibrated)
        st, job1 = _post_cmd(
            port,
            {
                "action": "training_train_targeted",
                "writer_id": wid,
                "targets": ["a"],
                "include_flagged": False,
                "allow_single_session": True,
            },
        )
        assert st == 200 and job1["ok"] is True and job1["status"] == "RUNNING"
        done1 = _wait_targeted_job(port, wid)
        assert done1["status"] == "DONE"
        assert done1["split_mode"] == "MULTI_SESSION"
        assert done1["samples_discarded_excluded"] >= 2  # a1 and a3
        assert done1["focus_metrics"] is not None
        assert done1["focus_metrics"]["target"] == "a"
        assert done1["focus_metrics"]["sample_count"] == 3

        # 4. Targeted Train Selected ["a", "b"] (subset_only=True excludes 'c')
        st, job2 = _post_cmd(
            port,
            {
                "action": "training_train_targeted",
                "writer_id": wid,
                "targets": ["a", "b"],
                "subset_only": True,
                "include_flagged": False,
                "allow_single_session": True,
            },
        )
        assert st == 200 and job2["ok"] is True and job2["status"] == "RUNNING"
        done2 = _wait_targeted_job(port, wid)
        assert done2["status"] == "DONE"
        assert sorted(done2["targets_trained"]) == ["a", "b"]
        assert "c" not in done2["per_target_metrics"]

        # 5. Rollback restores previous version cleanly
        st, rb = _post_cmd(port, {"action": "training_rollback", "writer_id": wid})
        assert st == 200 and rb["ok"] is True

        # 6. Discard all remaining 'a' samples -> NOT_ENOUGH_DATA cleanly
        st, _ = _post_cmd(
            port,
            {
                "action": "dataset_samples_bulk_discard",
                "writer_id": wid,
                "samples": [
                    {"session_id": "s_tgt_1", "sample_id": "a2"},
                    {"session_id": "s_tgt_2", "sample_id": "a4"},
                    {"session_id": "s_tgt_2", "sample_id": "a5"},
                ],
            },
        )
        assert st == 200
        st, _ = _post_cmd(
            port,
            {"action": "training_train_targeted", "writer_id": wid, "targets": ["a"]},
        )
        assert st == 200
        done_ned = _wait_targeted_job(port, wid)
        assert done_ned["status"] == "NOT_ENOUGH_DATA"
        assert "Need at least 2 clean samples of 'a'" in done_ned["reason"]
    finally:
        server.shutdown()
        rt.close()


def test_web_html_contains_targeted_train_and_bulk_discard_ids():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    start = html.index('id="stageCollect"')
    end = html.index('id="stageTrain"')
    block = html[start:end]
    for el_id in (
        "collectTargetedTrainBar",
        "collectTrainCurrentBtn",
        "collectTrainSelectedBtn",
        "collectBulkDiscardBtn",
        "collectSelectFlaggedBtn",
        "collectTrainResultBox",
        "collectTrainRollbackBtn",
        "collectTrainIncludeFlagged",
    ):
        assert f'id="{el_id}"' in block, f"Missing #{el_id} inside #stageCollect"
