"""Gate tests for Step 10C: Quality Control, Replay Viewer, Label Revisions & Leak-Free Splits.

Uses synthetic landmark streams, FakeClock, mock recognizer providers, and tmp_path only.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Reason
from airwrite.web import WebRuntime, make_server
from core.dataset import (
    BlockMetadata,
    CalibrationAnchorSegment,
    CameraFingerprint,
    ConsentMetadata,
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    DatasetConfig,
    DatasetEvent,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    DatasetStorage,
    EventType,
    FINGER_LANDMARK_MAP,
    LabelType,
    PenStateLabel,
    PenStateQuality,
    SplitConfig,
    SplitLeakageError,
    TriggerType,
    audit_session_qc,
    build_replay_payload,
    compute_dataset_dashboard,
    create_split_manifest,
    effective_target_text,
    load_split_manifest,
    save_split_manifest,
    verify_split_no_leakage,
)
from core.dual_view import RecognitionResult, RecognitionStatus
from core.profile_storage import ProfileLibrary
from scripts import dataset_dashboard as dataset_dashboard_cli
from scripts import dataset_splits as dataset_splits_cli


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


def _hand_landmarks(
    index_xy: tuple[float, float],
    *,
    thumb_xy: tuple[float, float] | None = None,
    middle_xy: tuple[float, float] | None = None,
    ring_xy: tuple[float, float] | None = None,
    little_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    ix, iy = float(index_xy[0]), float(index_xy[1])
    lm[0] = [0.50, 0.70, 0.0]
    lm[9] = [0.50, 0.50, 0.0]
    lm[5] = [0.44, 0.52, 0.0]
    lm[6] = [ix, iy + 0.05, -0.01]
    lm[8] = [ix, iy, -0.02]
    lm[4] = [thumb_xy[0], thumb_xy[1], -0.02] if thumb_xy else [ix - 0.10, iy + 0.04, -0.02]
    lm[12] = [middle_xy[0], middle_xy[1], -0.01] if middle_xy else [ix + 0.06, iy - 0.02, -0.01]
    lm[16] = [ring_xy[0], ring_xy[1], 0.0] if ring_xy else [ix + 0.10, iy + 0.02, 0.0]
    lm[20] = [little_xy[0], little_xy[1], 0.0] if little_xy else [ix + 0.14, iy + 0.06, 0.0]
    return lm


def _build_custom_session(
    *,
    writer_id: str,
    session_id: str,
    sample_specs: list[dict],
    data_origin: str = DataOrigin.SYNTHETIC.value,
    distance_tag: str = "normal",
    lighting_tag: str = "bright",
    mirror_state: bool = True,
    trigger_type: str = TriggerType.HOLD_SPACE.value,
) -> DatasetSession:
    """Build a multi-sample DatasetSession from concise sample trajectory specs."""
    dcfg = DatasetConfig()
    acfg = Config(trigger_mode="space")

    t_list: list[float] = []
    age_list: list[float] = []
    fps_list: list[float] = []
    rest_list: list[float] = []
    lm_list: list[np.ndarray] = []
    valid_list: list[bool] = []
    reason_list: list[str] = []
    trig_list: list[float] = []
    pen_list: list[str] = []
    samples: list[DatasetSample] = []
    events: list[DatasetEvent] = []

    cur_t = 10.0
    frame_cursor = 0

    for spec in sample_specs:
        n = int(spec["n_frames"])
        fps = float(spec.get("fps", 30.0))
        dt = 1.0 / fps
        invalid_idx = set(spec.get("invalid_indices", ()))
        ink_range = spec.get("ink_range", (2, max(2, n - 2)))
        traj_fn = spec["traj_fn"]

        start_frame = frame_cursor
        for k in range(n):
            if frame_cursor > 0:
                cur_t += dt
            valid = k not in invalid_idx
            is_ink = (ink_range[0] <= k < ink_range[1])
            pts = traj_fn(k, n)
            if isinstance(pts, dict):
                lm = _hand_landmarks(
                    pts["index"],
                    thumb_xy=pts.get("thumb"),
                    middle_xy=pts.get("middle"),
                    ring_xy=pts.get("ring"),
                    little_xy=pts.get("little"),
                )
            else:
                lm = _hand_landmarks(pts)

            t_list.append(cur_t)
            age_list.append(8.0)
            fps_list.append(fps)
            rest_list.append(cur_t - 10.0)
            lm_list.append(lm if valid else np.full((21, 3), np.nan, dtype=np.float32))
            valid_list.append(valid)
            reason_list.append(Reason.OK.value if valid else Reason.NO_HAND.value)
            trig_list.append(1.0 if is_ink else 0.0)
            pen_list.append(PenStateLabel.INK.value if (valid and is_ink) else PenStateLabel.TRANSIT.value)
            frame_cursor += 1
        end_frame = frame_cursor

        valid_in_smp = sum(1 for v in valid_list[start_frame:end_frame] if v)
        vis_pct = 100.0 * valid_in_smp / max(1, end_frame - start_frame)
        samples.append(
            DatasetSample(
                sample_id=spec["sample_id"],
                target_text=spec["target_text"],
                label_type=spec.get("label_type", LabelType.LETTER.value),
                confirmed=bool(spec.get("confirmed", True)),
                start_frame=start_frame,
                end_frame=end_frame,
                block_id=int(spec.get("block_id", 0)),
                prompt_id=spec.get("prompt_id", f"P:{spec['sample_id']}"),
                fps_flag=bool(spec.get("fps_flag", False)),
                visibility_flag=bool(spec.get("visibility_flag", False)),
                discarded=bool(spec.get("discarded", False)),
                measured_fps=fps,
                visible_hand_pct=round(vis_pct, 2),
                data_origin=data_origin,
            )
        )
        events.append(
            DatasetEvent(
                t=t_list[start_frame],
                frame_idx=start_frame,
                event_type=EventType.PROMPT_START.value,
                block_id=int(spec.get("block_id", 0)),
                sample_id=spec["sample_id"],
            )
        )

    num_frames = frame_cursor
    meta = DatasetSessionMetadata(
        writer_id=writer_id,
        session_id=session_id,
        protocol_id="PILOT",
        hand="Right",
        mirror_state=mirror_state,
        trigger_type=trigger_type,
        pen_state_quality=PenStateQuality.EXACT.value,
        distance_tag=distance_tag,
        lighting_tag=lighting_tag,
        blocks=[
            BlockMetadata(
                block_id=0,
                speed_tag="normal",
                size_tag="normal",
                distance_tag=distance_tag,
                lighting_tag=lighting_tag,
                start_t=t_list[0],
                end_t=t_list[-1],
                start_frame=0,
                end_frame=num_frames,
            )
        ],
        camera_fingerprint=CameraFingerprint(
            device_name="Synthetic Test Camera",
            actual_width=640,
            actual_height=480,
            actual_fps=30.0,
            camera_id=0,
            device_id="synthetic:cam0",
            backend="SYNTHETIC",
        ),
        software_version="test-10c",
        config_hash=dcfg.config_hash(),
        consent=ConsentMetadata(version=dcfg.consent_version, timestamp=1000.0, writer_id=writer_id),
        calibration_anchor_id="anchor_0",
        data_origin=data_origin,
        filter_config=asdict(acfg),
        created_at=2000.0,
    )
    anchor = CalibrationAnchorSegment(
        anchor_id="anchor_0",
        start_frame=0,
        end_frame=1,
        hold_start_frame=0,
        hold_end_frame=1,
        corner_frames=[],
    )
    return DatasetSession(
        metadata=meta,
        t=np.asarray(t_list, dtype=np.float64),
        frame_age_ms=np.asarray(age_list, dtype=np.float32),
        measured_fps=np.asarray(fps_list, dtype=np.float32),
        seconds_since_rest=np.asarray(rest_list, dtype=np.float32),
        landmarks_raw=np.stack(lm_list, axis=0).astype(np.float32),
        world_landmarks=None,
        handedness=np.array(["Right" if v else "" for v in valid_list], dtype="U8"),
        confidence=np.array([0.95 if v else 0.0 for v in valid_list], dtype=np.float32),
        tracking_valid=np.asarray(valid_list, dtype=np.bool_),
        invalid_reason=np.asarray(reason_list, dtype="U20"),
        trigger_signal=np.asarray(trig_list, dtype=np.float32),
        pen_state=np.asarray(pen_list, dtype="U8"),
        events=events,
        samples=samples,
        calibration_anchor=anchor,
    )


def _baseline_letter_spec(sample_id: str, text: str, y_offset: float) -> dict:
    return {
        "sample_id": sample_id,
        "target_text": text,
        "label_type": LabelType.LETTER.value,
        "n_frames": 24,
        "fps": 30.0,
        "ink_range": (2, 22),
        "traj_fn": lambda k, n, yo=y_offset: (0.35 + 0.16 * (k / max(1, n - 1)), yo + 0.04 * math.sin(k * 0.3)),
    }


def _http_json(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-Airwrite": "1"} if body is not None else {}
    req = Request(url, data=data, method=method, headers=headers)
    try:
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Gate Test 1: Automatic QC flags fire on injected defects & preserve labels
# ---------------------------------------------------------------------------
def test_qc_flags_fire_on_injected_defects_and_never_overwrite_label():
    # Baseline normal samples (different y_offsets & distinct curves so not duplicates)
    norm0 = _baseline_letter_spec("smp_norm_0", "a", 0.30)
    norm1 = _baseline_letter_spec("smp_norm_1", "b", 0.42)
    norm2 = _baseline_letter_spec("smp_norm_2", "c", 0.54)
    norm3 = _baseline_letter_spec("smp_norm_3", "d", 0.66)

    # Defect 1: Tracking loss (8 consecutive invalid frames = 266.7ms >= 250ms, visible < 90%)
    defect_track = {
        "sample_id": "smp_track_loss",
        "target_text": "e",
        "label_type": LabelType.LETTER.value,
        "n_frames": 24,
        "fps": 30.0,
        "ink_range": (2, 22),
        "invalid_indices": set(range(8, 16)),
        "traj_fn": lambda k, n: (0.35 + 0.16 * (k / max(1, n - 1)), 0.45),
    }

    # Defect 2: Low FPS (10 Hz < min_fps_gate=15, with fps_flag=True)
    defect_fps = {
        "sample_id": "smp_low_fps",
        "target_text": "f",
        "label_type": LabelType.LETTER.value,
        "n_frames": 10,
        "fps": 10.0,
        "fps_flag": True,
        "ink_range": (1, 9),
        "traj_fn": lambda k, n: (0.35 + 0.16 * (k / max(1, n - 1)), 0.50),
    }

    # Defect 3: Too short stroke (only 2 INK frames, almost zero motion)
    defect_short = {
        "sample_id": "smp_too_short",
        "target_text": "g",
        "label_type": LabelType.LETTER.value,
        "n_frames": 8,
        "fps": 30.0,
        "ink_range": (3, 5),
        "traj_fn": lambda k, n: (0.50, 0.50),
    }

    # Defect 4: Too long stroke (780 frames at 30 Hz -> 25.97s > max_sample_duration_s=25.0s)
    defect_long = {
        "sample_id": "smp_too_long",
        "target_text": "h",
        "label_type": LabelType.LETTER.value,
        "n_frames": 780,
        "fps": 30.0,
        "ink_range": (2, 778),
        "traj_fn": lambda k, n: (0.40 + 0.15 * math.sin(k * 0.03), 0.50 + 0.08 * math.cos(k * 0.03)),
    }

    # Defect 5: Outlier size & speed (huge sweep (-0.3, -0.3) -> (1.6, 1.6) in 0.27s)
    defect_outlier = {
        "sample_id": "smp_outlier",
        "target_text": "k",
        "label_type": LabelType.LETTER.value,
        "n_frames": 10,
        "fps": 30.0,
        "ink_range": (1, 9),
        "traj_fn": lambda k, n: (-0.30 + 1.90 * (k / max(1, n - 1)), -0.30 + 1.90 * (k / max(1, n - 1))),
    }

    sess1 = _build_custom_session(
        writer_id="w_qc_01",
        session_id="s_qc_01",
        sample_specs=[
            norm0, norm1, norm2, norm3,
            defect_track, defect_fps, defect_short, defect_long, defect_outlier,
        ],
    )
    # Defect 6: Duplicate sample in session 2 starting with exact same initial state/frames as norm0
    sess2 = _build_custom_session(
        writer_id="w_qc_01",
        session_id="s_qc_02",
        sample_specs=[{**norm0, "sample_id": "smp_dup_of_norm0"}],
    )

    from core.dataset.qc import _sample_kinematics_summary
    from core.dataset.replay import config_from_session

    peers = []
    for s in (sess1, sess2):
        acfg = config_from_session(s)
        for smp in s.samples:
            summ = _sample_kinematics_summary(s, smp, acfg)
            summ["sample"] = smp
            summ["session_id"] = s.metadata.session_id
            summ["writer_id"] = s.metadata.writer_id
            peers.append(summ)

    # Without recognizer -> recognizer_status == "unavailable" and NO RECOGNIZER_TEXT_MISMATCH
    audits1 = audit_session_qc(sess1, recognizer=None)
    by_id1 = {r["sample_id"]: r for r in audits1}
    assert all(r["recognizer_status"] == "unavailable" for r in audits1)
    assert by_id1["smp_norm_0"]["flags"] == []
    assert by_id1["smp_norm_1"]["flags"] == []
    assert by_id1["smp_norm_2"]["flags"] == []
    assert by_id1["smp_norm_3"]["flags"] == []

    def codes(sid_map, smp_id):
        return {f["code"] for f in sid_map[smp_id]["flags"]}

    assert "TRACKING_LOSS" in codes(by_id1, "smp_track_loss")
    assert "LOW_FPS" in codes(by_id1, "smp_low_fps")
    assert "TOO_SHORT_STROKE" in codes(by_id1, "smp_too_short")
    assert "TOO_LONG_STROKE" in codes(by_id1, "smp_too_long")
    assert "OUTLIER_SPEED" in codes(by_id1, "smp_outlier")
    assert "OUTLIER_SIZE" in codes(by_id1, "smp_outlier")

    audits2 = audit_session_qc(sess2, recognizer=None, peer_summaries=peers)
    by_id2 = {r["sample_id"]: r for r in audits2}
    assert "DUPLICATE_SAMPLE" in codes(by_id2, "smp_dup_of_norm0")

    # With recognizer returning mismatch -> RECOGNIZER_TEXT_MISMATCH fires, NEVER mutates target_text
    audits_rec = audit_session_qc(sess1, recognizer=lambda _strokes: "zzz", peer_summaries=peers)
    rec_norm0 = next(r for r in audits_rec if r["sample_id"] == "smp_norm_0")
    assert "RECOGNIZER_TEXT_MISMATCH" in {f["code"] for f in rec_norm0["flags"]}
    assert sess1.samples[0].target_text == "a"
    assert effective_target_text(sess1.samples[0]) == "a"


# ---------------------------------------------------------------------------
# Gate Test 2: Replay viewer (selectable fingers + slider), non-destructive
# revisions & HTTP /api/dataset/dashboard, /api/dataset/replay, /api/command
# ---------------------------------------------------------------------------
def test_replay_viewer_fingers_non_destructive_revisions_and_http(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    wid = "w_rev_01"
    storage.save_consent(wid, accepted=True, timestamp=1000.0)

    def distinct_fingers_traj(k: int, n: int) -> dict[str, tuple[float, float]]:
        u = k / max(1, n - 1)
        return {
            "index": (0.40 + 0.20 * u, 0.45),
            "thumb": (0.20 + 0.05 * u, 0.65),
            "middle": (0.60 + 0.15 * u, 0.30),
            "ring": (0.70 + 0.10 * u, 0.35),
            "little": (0.80 + 0.08 * u, 0.40),
        }

    sess = _build_custom_session(
        writer_id=wid,
        session_id="s_rev_01",
        sample_specs=[
            {
                "sample_id": "smp_word",
                "target_text": "helllo",
                "label_type": LabelType.WORD.value,
                "n_frames": 20,
                "fps": 30.0,
                "ink_range": (2, 18),
                "traj_fn": distinct_fingers_traj,
            }
        ],
    )
    storage.save_session(sess)

    # Finger selection changes landmark index and trajectories in replay payload
    p_index = build_replay_payload(sess, "smp_word", finger="index")
    p_thumb = build_replay_payload(sess, "smp_word", finger="thumb")
    p_middle = build_replay_payload(sess, "smp_word", finger="middle")
    assert p_index["landmark_index"] == FINGER_LANDMARK_MAP["index"] == 8
    assert p_thumb["landmark_index"] == FINGER_LANDMARK_MAP["thumb"] == 4
    assert p_middle["landmark_index"] == FINGER_LANDMARK_MAP["middle"] == 12
    assert p_index["num_frames"] == 20
    assert [f["rel_idx"] for f in p_index["frames"]] == list(range(20))
    assert p_index["frames"][5]["raw_xy"] != p_thumb["frames"][5]["raw_xy"]
    assert p_thumb["frames"][5]["raw_xy"] != p_middle["frames"][5]["raw_xy"]

    # Non-destructive revisions keep original sample.target_text untouched
    u1 = storage.revise_sample_label(wid, "s_rev_01", "smp_word", action="WRONG_TEXT", corrected_text="hello", timestamp=2100.0)
    assert u1.target_text == "helllo"
    assert effective_target_text(u1) == "hello"

    boundaries = [
        {"char": "h", "frame_idx": 2, "rel_t": 0.0667},
        {"char": "e", "frame_idx": 6, "rel_t": 0.2},
    ]
    storage.revise_sample_label(wid, "s_rev_01", "smp_word", action="BOUNDARIES", letter_boundaries=boundaries, timestamp=2105.0)
    reloaded = storage.load_session(wid, "s_rev_01").samples[0]
    assert reloaded.target_text == "helllo"
    assert effective_target_text(reloaded) == "hello"
    assert reloaded.letter_boundaries == boundaries
    assert [r["action"] for r in reloaded.label_revisions] == ["WRONG_TEXT", "BOUNDARIES"]
    assert reloaded.label_revisions[0]["original_text"] == "helllo"
    assert reloaded.label_revisions[0]["new_text"] == "hello"

    # Verify HTTP endpoints via WebRuntime + make_server
    class _StubMismatchProvider:
        def available(self):
            return True, "mock ok"

        def recognize(self, _geom, _marks, language="en"):
            return RecognitionResult(status=RecognitionStatus.OK, candidates=(("other", 0.9),), provider="stub")

    clock = FakeClock(300.0)
    lib = ProfileLibrary(tmp_path / "profiles")
    runtime = WebRuntime(
        Config(auto_select_camera=False, trigger_mode="space"),
        clock=clock,
        wall_clock=lambda: 2200.0,
        profile_library=lib,
        dataset_root=root,
    )
    runtime.provider = _StubMismatchProvider()
    server = make_server(runtime, 0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        st, dash = _http_json(f"{base}/api/dataset/dashboard?recognize=1")
        assert st == 200 and dash["ok"] is True
        assert dash["totals"]["samples"] == 1
        assert dash["sample_qc"][0]["original_text"] == "helllo"
        assert dash["sample_qc"][0]["effective_text"] == "hello"
        assert "RECOGNIZER_TEXT_MISMATCH" in {f["code"] for f in dash["sample_qc"][0]["flags"]}

        st_r, rep = _http_json(
            f"{base}/api/dataset/replay?writer_id={wid}&session_id=s_rev_01&sample_id=smp_word&finger=thumb"
        )
        assert st_r == 200 and rep["ok"] is True and rep["finger"] == "thumb" and rep["landmark_index"] == 4

        st_missing, _ = _http_json(
            f"{base}/api/dataset/replay?writer_id={wid}&session_id=s_rev_01&sample_id=missing"
        )
        assert st_missing == 404

        st_bad_f, _ = _http_json(
            f"{base}/api/dataset/replay?writer_id={wid}&session_id=s_rev_01&sample_id=smp_word&finger=elbow"
        )
        assert st_bad_f == 400

        st_rev, res_rev = _http_json(
            f"{base}/api/command",
            method="POST",
            body={
                "action": "dataset_sample_revise",
                "client": "test-client",
                "writer_id": wid,
                "session_id": "s_rev_01",
                "sample_id": "smp_word",
                "revision_action": "",
            },
        )
        assert st_rev == 400 and res_rev["ok"] is False and "revision_action" in res_rev["error"]
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


# ---------------------------------------------------------------------------
# Gate Test 2b: Fix/Verify dataset_sample_revise command payload shape
# ---------------------------------------------------------------------------
def test_http_sample_revise_command_keeps_original_label_and_discards(tmp_path):
    """Ensure command action='dataset_sample_revise' accepts revision_action cleanly."""
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    wid = "w_cmd_01"
    storage.save_consent(wid, accepted=True, timestamp=1000.0)
    sess = _build_custom_session(
        writer_id=wid,
        session_id="s_cmd_01",
        sample_specs=[_baseline_letter_spec("smp_1", "a", 0.35)],
    )
    storage.save_session(sess)

    lib = ProfileLibrary(tmp_path / "profiles")
    runtime = WebRuntime(
        Config(auto_select_camera=False, trigger_mode="space"),
        clock=FakeClock(10.0),
        wall_clock=lambda: 2500.0,
        profile_library=lib,
        dataset_root=root,
    )
    server = make_server(runtime, 0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        st1, body1 = _http_json(
            f"{base}/api/command",
            method="POST",
            body={
                "action": "dataset_sample_revise",
                "client": "test-client",
                "writer_id": wid,
                "session_id": "s_cmd_01",
                "sample_id": "smp_1",
                "revision_action": "WRONG_TEXT",
                "corrected_text": "q",
            },
        )
        assert st1 == 200 and body1["ok"] is True

        st2, body2 = _http_json(
            f"{base}/api/command",
            method="POST",
            body={
                "action": "dataset_sample_revise",
                "client": "test-client",
                "writer_id": wid,
                "session_id": "s_cmd_01",
                "sample_id": "smp_1",
                "revision_action": "DISCARD",
            },
        )
        assert st2 == 200 and body2["ok"] is True

        final_smp = storage.load_session(wid, "s_cmd_01").samples[0]
        assert final_smp.target_text == "a"
        assert final_smp.discarded is True
        assert [r["action"] for r in final_smp.label_revisions] == ["WRONG_TEXT", "DISCARD"]
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


# ---------------------------------------------------------------------------
# Gate Test 3: Splits deterministic, leak-free & returns 'not enough data'
# ---------------------------------------------------------------------------
def test_splits_deterministic_leak_free_and_not_enough_data(tmp_path):
    root = tmp_path / "ds_splits"
    storage = DatasetStorage(root)

    # Writer 1 has only 2 REAL sessions (< min_personal_sessions=3) -> "not enough data"
    storage.save_consent("w_01", accepted=True, timestamp=1000.0)
    for i in range(2):
        storage.save_session(
            _build_custom_session(
                writer_id="w_01",
                session_id=f"s_0{i}",
                data_origin=DataOrigin.REAL.value,
                sample_specs=[
                    {**_baseline_letter_spec(f"l_{i}", "a", 0.35 + i * 0.05), "label_type": LabelType.WORD.value, "target_text": f"word{i}"}
                ],
            )
        )

    small_personal = create_split_manifest(root, mode="personal", seed=42, writer_id="w_01")
    assert small_personal["status"] == "not enough data"
    assert "splits" not in small_personal

    # Add 3 SYNTHETIC sessions for w_01: must NEVER enter default real personal split!
    for i in range(2, 5):
        storage.save_session(
            _build_custom_session(
                writer_id="w_01",
                session_id=f"s_syn_{i}",
                data_origin=DataOrigin.SYNTHETIC.value,
                sample_specs=[
                    {**_baseline_letter_spec(f"l_syn_{i}", "b", 0.40), "label_type": LabelType.WORD.value, "target_text": f"synword{i}"}
                ],
            )
        )
    still_small = create_split_manifest(root, mode="personal", seed=42, writer_id="w_01", allow_synthetic_for_test=False)
    assert still_small["status"] == "not enough data"

    # Add 3 more REAL sessions for w_01 (total 5 REAL sessions, disjoint words) -> deterministic split by SESSION
    for i in range(2, 5):
        storage.save_session(
            _build_custom_session(
                writer_id="w_01",
                session_id=f"s_0{i}",
                data_origin=DataOrigin.REAL.value,
                sample_specs=[
                    {**_baseline_letter_spec(f"l_{i}", "a", 0.35 + i * 0.03), "label_type": LabelType.WORD.value, "target_text": f"word{i}"}
                ],
            )
        )

    m1 = create_split_manifest(root, mode="personal", seed=77, writer_id="w_01")
    m2 = create_split_manifest(root, mode="personal", seed=77, writer_id="w_01")
    assert m1["status"] == "ok"
    m1_cmp = {**m1, "created_at": 0.0}
    m2_cmp = {**m2, "created_at": 0.0}
    assert m1_cmp == m2_cmp
    assert m1["leakage_check"]["ok"] is True

    # Personal split must have >=1 session in each of train/val/test and zero session/sample/word overlap
    tr_s = {s["session_id"] for s in m1["splits"]["train"]}
    va_s = {s["session_id"] for s in m1["splits"]["val"]}
    te_s = {s["session_id"] for s in m1["splits"]["test"]}
    assert tr_s and va_s and te_s
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    # Save & reload manifest round-trip
    out_path = root / "split_manifest.json"
    save_split_manifest(m1, out_path)
    loaded_m = load_split_manifest(out_path)
    assert loaded_m["schema_version"] == DATASET_SCHEMA_VERSION
    assert verify_split_no_leakage(loaded_m)["ok"] is True

    # Multi-writer with 1 writer -> "not enough data"
    small_mw = create_split_manifest(root, mode="multi_writer", seed=42)
    assert small_mw["status"] == "not enough data"
    assert "splits" not in small_mw

    # Add 3 more REAL writers (total 4 writers, disjoint words) -> split strictly by WRITER
    for w_idx in range(2, 5):
        wid_n = f"w_0{w_idx}"
        storage.save_consent(wid_n, accepted=True, timestamp=1000.0)
        storage.save_session(
            _build_custom_session(
                writer_id=wid_n,
                session_id=f"s_mw_{w_idx}",
                data_origin=DataOrigin.REAL.value,
                sample_specs=[
                    {**_baseline_letter_spec(f"lw_{w_idx}", "x", 0.45), "label_type": LabelType.WORD.value, "target_text": f"uniqueword{w_idx}"}
                ],
            )
        )

    mw1 = create_split_manifest(root, mode="multi_writer", seed=123)
    mw2 = create_split_manifest(root, mode="multi_writer", seed=123)
    assert mw1["status"] == "ok"
    assert {**mw1, "created_at": 0.0} == {**mw2, "created_at": 0.0}
    tr_w = {s["writer_id"] for s in mw1["splits"]["train"]}
    va_w = {s["writer_id"] for s in mw1["splits"]["val"]}
    te_w = {s["writer_id"] for s in mw1["splits"]["test"]}
    assert tr_w and va_w and te_w
    assert tr_w.isdisjoint(va_w) and tr_w.isdisjoint(te_w) and va_w.isdisjoint(te_w)

    # Leakage assertion guards against tampered writer/session/word/synthetic contamination
    bad_writer = json.loads(json.dumps(mw1))
    bad_writer["splits"]["val"][0]["writer_id"] = mw1["splits"]["train"][0]["writer_id"]
    with pytest.raises(SplitLeakageError):
        verify_split_no_leakage(bad_writer)

    bad_word = json.loads(json.dumps(mw1))
    shared_txt = bad_word["splits"]["train"][0]["samples"][0]["target_text"]
    bad_word["splits"]["test"][0]["samples"][0]["target_text"] = shared_txt
    with pytest.raises(SplitLeakageError):
        verify_split_no_leakage(bad_word)

    bad_syn = json.loads(json.dumps(mw1))
    bad_syn["splits"]["test"][0]["data_origin"] = DataOrigin.SYNTHETIC.value
    with pytest.raises(SplitLeakageError):
        verify_split_no_leakage(bad_syn)

    # CLI scripts/dataset_splits.py executes cleanly
    cli_out = root / "cli_splits.json"
    rc = dataset_splits_cli.main([
        "--data-root", str(root),
        "--mode", "multi_writer",
        "--seed", "9",
        "--out", str(cli_out),
    ])
    assert rc == 0
    assert load_split_manifest(cli_out)["status"] == "ok"


# ---------------------------------------------------------------------------
# Gate Test 4: Dashboard metrics & CLI match independent fixture computation
# ---------------------------------------------------------------------------
def test_dashboard_and_cli_match_independent_fixture(tmp_path, capsys):
    root = tmp_path / "ds_dash"
    storage = DatasetStorage(root)
    storage.save_consent("w_a", accepted=True, timestamp=1000.0)
    storage.save_consent("w_b", accepted=True, timestamp=1000.0)

    # Session A (REAL, 4 samples: 'a', 'b', 'the', discarded 'z')
    sess_a = _build_custom_session(
        writer_id="w_a",
        session_id="s_a",
        data_origin=DataOrigin.REAL.value,
        distance_tag="normal",
        lighting_tag="bright",
        sample_specs=[
            _baseline_letter_spec("sa_1", "a", 0.32),
            _baseline_letter_spec("sa_2", "b", 0.44),
            {
                "sample_id": "sa_3",
                "target_text": "the",
                "label_type": LabelType.WORD.value,
                "n_frames": 24,
                "fps": 30.0,
                "ink_range": (2, 22),
                "traj_fn": lambda k, n: (0.35 + 0.16 * (k / max(1, n - 1)), 0.56),
            },
            {**_baseline_letter_spec("sa_4", "z", 0.68), "discarded": True, "confirmed": False},
        ],
    )
    # Session B (SYNTHETIC, 2 samples: WORD 'and' [fps_flag], DIGIT '5' [visibility_flag])
    sess_b = _build_custom_session(
        writer_id="w_b",
        session_id="s_b",
        data_origin=DataOrigin.SYNTHETIC.value,
        distance_tag="far",
        lighting_tag="dim",
        sample_specs=[
            {
                "sample_id": "sb_1",
                "target_text": "and",
                "label_type": LabelType.WORD.value,
                "n_frames": 10,
                "fps": 10.0,
                "fps_flag": True,
                "ink_range": (1, 9),
                "traj_fn": lambda k, n: (0.40 + 0.12 * (k / max(1, n - 1)), 0.40),
            },
            {
                "sample_id": "sb_2",
                "target_text": "5",
                "label_type": LabelType.DIGIT.value,
                "n_frames": 20,
                "fps": 30.0,
                "visibility_flag": True,
                "invalid_indices": {5, 6, 7, 8, 9, 10, 11, 12},
                "ink_range": (2, 18),
                "traj_fn": lambda k, n: (0.45 + 0.10 * (k / max(1, n - 1)), 0.52),
            },
        ],
    )
    storage.save_session(sess_a)
    storage.save_session(sess_b)

    dash = compute_dataset_dashboard(data_root=root, include_synthetic=True)

    # Independent hand-computed fixture values
    assert dash["totals"] == {
        "writers": 2,
        "sessions": 2,
        "real_sessions": 1,
        "synthetic_sessions": 1,
        "samples": 6,
        "confirmed_samples": 5,
        "discarded_samples": 1,
        "frames": 96 + 30,
        "valid_frames": 96 + 22,
        "duration_s": dash["totals"]["duration_s"],
    }
    assert dash["counts_by_class"] == {"LETTER": 3, "WORD": 2, "DIGIT": 1}
    assert dash["counts_by_condition"]["distance_tag"] == {"normal": 4, "far": 2}
    assert dash["counts_by_condition"]["lighting_tag"] == {"bright": 4, "dim": 2}
    assert dash["counts_by_condition"]["data_origin"] == {"REAL": 4, "SYNTHETIC": 2}

    # Discarded sample 'z' must NOT count in active heatmap coverage
    hm = dash["coverage_heatmap"]
    assert hm["letters_isolated"]["a"] == 1
    assert hm["letters_isolated"]["b"] == 1
    assert hm["letters_isolated"]["z"] == 0
    assert hm["letters_in_text"]["t"] == 1
    assert hm["letters_in_text"]["h"] == 1
    assert hm["letters_in_text"]["e"] == 1
    assert hm["letters_in_text"]["a"] == 2  # 'a' + "and"
    assert hm["letters_in_text"]["n"] == 1
    assert hm["letters_in_text"]["d"] == 1
    assert hm["letters_in_text"]["z"] == 0
    assert hm["common_bigrams"]["th"] == 1
    assert hm["common_bigrams"]["he"] == 1
    assert hm["common_bigrams"]["an"] == 1
    assert hm["common_bigrams"]["nd"] == 1

    # Quality metrics check: 118/126 valid frames, 1/6 fps_flagged, 1/6 vis_flagged, 5/6 confirmed, 1/6 discarded
    dq = dash["data_quality"]
    assert dq["tracking_valid_pct"] == pytest.approx(round(100.0 * 118 / 126, 4))
    assert dq["fps_flagged_pct"] == pytest.approx(round(100.0 * 1 / 6, 4))
    assert dq["visibility_flagged_pct"] == pytest.approx(round(100.0 * 1 / 6, 4))
    assert dq["confirmed_pct"] == pytest.approx(round(100.0 * 5 / 6, 4))
    assert dq["discarded_pct"] == pytest.approx(round(100.0 * 1 / 6, 4))
    assert dq["flag_breakdown"]["LOW_FPS"] == 1
    assert dq["flag_breakdown"]["TRACKING_LOSS"] == 1

    # CLI scripts/dataset_dashboard.py --json matches compute_dataset_dashboard
    capsys.readouterr()
    rc = dataset_dashboard_cli.main(["--data-root", str(root), "--json"])
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["totals"] == dash["totals"]
    assert cli_json["coverage_heatmap"] == dash["coverage_heatmap"]
