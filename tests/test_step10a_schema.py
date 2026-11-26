"""Gate tests for Step 10A: Dataset Schema, Storage, Privacy, Replay Parity & Card.

Uses only synthetic landmark streams, fake clock, and tmp_path (no real camera).
Synthetic test records are explicitly tagged DataOrigin.SYNTHETIC.
"""
from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import pytest

from airwrite.config import Config
from airwrite.session import InkSession
from airwrite.tracker import Detection, HandTracker, Reason
from airwrite.vector_canvas import VectorCanvas
from airwrite.web import WebRuntime, make_server
from core.dataset import (
    BlockMetadata,
    CalibrationAnchorSegment,
    CameraFingerprint,
    ConsentMetadata,
    ConsentRequiredError,
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    DatasetConfig,
    DatasetEvent,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    DatasetStorage,
    EventType,
    FORBIDDEN_MEDIA_EXTENSIONS,
    LabelType,
    PenStateLabel,
    PenStateQuality,
    SchemaVersionError,
    SelfReportedFields,
    TriggerType,
    UNVALIDATED_FIELDS,
    assert_allowed_dataset_path,
    compute_dataset_card,
    derive_pen_state_with_controller,
    load_dataset_config,
    new_pseudonymous_writer_id,
    replay_filtered,
)
from core.profile_storage import ProfileLibrary
from scripts import dataset_card as dataset_card_script


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


def _synthetic_hand_landmarks(tip_x: float, tip_y: float, pinch_ratio: float = 0.6) -> np.ndarray:
    """Build anatomically valid 21x3 landmarks scaled by palm=0.20 around (0.5, 0.5)."""
    lm = np.zeros((21, 3), dtype=np.float32)
    wrist = np.array([0.50, 0.65, 0.0], dtype=np.float32)
    mid_mcp = np.array([0.50, 0.45, 0.0], dtype=np.float32)  # palm_scale = 0.20
    lm[0] = wrist
    lm[9] = mid_mcp
    lm[5] = np.array([0.44, 0.47, 0.0], dtype=np.float32)
    lm[6] = np.array([float(tip_x), float(tip_y) + 0.05, -0.01], dtype=np.float32)
    lm[8] = np.array([float(tip_x), float(tip_y), -0.02], dtype=np.float32)
    # Place thumb tip at exact pinch_ratio * 0.20 distance from index_tip
    lm[4] = np.array([float(tip_x) - float(pinch_ratio) * 0.20, float(tip_y), -0.02], dtype=np.float32)
    lm[12] = np.array([0.52, 0.25, 0.0], dtype=np.float32)
    lm[16] = np.array([0.56, 0.28, 0.0], dtype=np.float32)
    lm[20] = np.array([0.60, 0.33, 0.0], dtype=np.float32)
    return lm


def _build_synthetic_session(
    *,
    writer_id: str = "w_syn_01",
    session_id: str = "s_syn_01",
    protocol_id: str = "PILOT",
    trigger_type: str = TriggerType.HOLD_SPACE.value,
    num_frames: int = 30,
    fps: float = 30.0,
    invalid_indices: set[int] | None = None,
    include_world: bool = True,
    include_cap: bool = False,
    fps_flag_samples: tuple[bool, ...] = (False, True),
    cfg: DatasetConfig | None = None,
    app_cfg: Config | None = None,
) -> DatasetSession:
    invalid_set = invalid_indices or set()
    dcfg = cfg or DatasetConfig()
    acfg = app_cfg or Config(trigger_mode="pinch" if trigger_type == TriggerType.PINCH.value else "space")
    dt = 1.0 / fps

    t = np.array([10.0 + i * dt for i in range(num_frames)], dtype=np.float64)
    frame_age_ms = np.full(num_frames, 8.5, dtype=np.float32)
    measured_fps = np.full(num_frames, fps, dtype=np.float32)
    seconds_since_rest = np.array([i * dt for i in range(num_frames)], dtype=np.float32)

    landmarks_raw = np.full((num_frames, 21, 3), np.nan, dtype=np.float32)
    world_landmarks = np.full((num_frames, 21, 3), np.nan, dtype=np.float32) if include_world else None
    handedness = np.empty(num_frames, dtype="U8")
    confidence = np.zeros(num_frames, dtype=np.float32)
    tracking_valid = np.zeros(num_frames, dtype=np.bool_)
    invalid_reason = np.empty(num_frames, dtype="U20")
    trigger_signal = np.zeros(num_frames, dtype=np.float32)
    pen_state = np.empty(num_frames, dtype="U8")

    for i in range(num_frames):
        valid = i not in invalid_set
        tracking_valid[i] = valid
        if valid:
            tip_x = 0.35 + 0.30 * (i / max(1, num_frames - 1))
            tip_y = 0.40 + 0.08 * math.sin(i * 0.25)
            pr = 0.20 if (6 <= i < 14 or 18 <= i < 26) else 0.70
            lm = _synthetic_hand_landmarks(tip_x, tip_y, pinch_ratio=pr)
            landmarks_raw[i] = lm
            if world_landmarks is not None:
                world_landmarks[i] = lm * 0.1 - 0.05
            handedness[i] = "Right"
            confidence[i] = 0.96
            invalid_reason[i] = Reason.OK.value
        else:
            handedness[i] = ""
            confidence[i] = 0.0
            invalid_reason[i] = Reason.NO_HAND.value

        is_down = (6 <= i < 14) or (18 <= i < 26)
        if trigger_type == TriggerType.HOLD_SPACE.value:
            trigger_signal[i] = 1.0 if is_down else 0.0
            pen_state[i] = PenStateLabel.INK.value if (valid and is_down) else PenStateLabel.TRANSIT.value
        else:
            trigger_signal[i] = 0.20 if is_down else 0.70

    if trigger_type == TriggerType.PINCH.value:
        derived_states, _ = derive_pen_state_with_controller(
            trigger_signal, tracking_valid, acfg, trigger_type=TriggerType.PINCH.value
        )
        pen_state = derived_states
        pen_quality = PenStateQuality.DERIVED.value
    else:
        pen_quality = PenStateQuality.EXACT.value

    cap_xy = np.zeros((num_frames, 2), dtype=np.float32) if include_cap else None
    cap_conf = np.ones(num_frames, dtype=np.float32) if include_cap else None

    mid = num_frames // 2
    events = [
        DatasetEvent(t=float(t[0]), frame_idx=0, event_type=EventType.BLOCK_START.value, block_id=0),
        DatasetEvent(t=float(t[4]), frame_idx=4, event_type=EventType.PROMPT_START.value, block_id=0, sample_id="smp_1"),
        DatasetEvent(t=float(t[6]), frame_idx=6, event_type=EventType.KEY_DOWN.value, block_id=0, sample_id="smp_1"),
        DatasetEvent(t=float(t[14]), frame_idx=14, event_type=EventType.KEY_UP.value, block_id=0, sample_id="smp_1"),
        DatasetEvent(t=float(t[mid - 1]), frame_idx=mid - 1, event_type=EventType.PROMPT_END.value, block_id=0, sample_id="smp_1"),
        DatasetEvent(t=float(t[mid]), frame_idx=mid, event_type=EventType.REDO.value, block_id=0),
        DatasetEvent(t=float(t[mid + 1]), frame_idx=mid + 1, event_type=EventType.PROMPT_START.value, block_id=0, sample_id="smp_2"),
        DatasetEvent(t=float(t[num_frames - 2]), frame_idx=num_frames - 2, event_type=EventType.DISCARD.value, block_id=0, sample_id="smp_2"),
        DatasetEvent(t=float(t[num_frames - 1]), frame_idx=num_frames - 1, event_type=EventType.REST_START.value, block_id=0),
    ]
    samples = [
        DatasetSample(
            sample_id="smp_1",
            target_text="a",
            label_type=LabelType.LETTER.value,
            confirmed=True,
            start_frame=4,
            end_frame=mid,
            block_id=0,
            prompt_id="T1:a:1",
            fps_flag=bool(fps_flag_samples[0]),
            measured_fps=float(fps),
            visible_hand_pct=100.0,
            data_origin=DataOrigin.SYNTHETIC.value,
        ),
        DatasetSample(
            sample_id="smp_2",
            target_text="hi",
            label_type=LabelType.WORD.value,
            confirmed=True,
            start_frame=mid,
            end_frame=num_frames,
            block_id=0,
            prompt_id="T3:hi:1",
            letter_boundaries=[
                {"char": "h", "start_frame": mid, "end_frame": mid + 6},
                {"char": "i", "start_frame": mid + 6, "end_frame": num_frames},
            ],
            ink_transit_labels=[str(x) for x in pen_state[mid:num_frames]],
            fps_flag=bool(fps_flag_samples[1]),
            measured_fps=12.0 if fps_flag_samples[1] else float(fps),
            visible_hand_pct=90.0,
            data_origin=DataOrigin.SYNTHETIC.value,
        ),
    ]
    meta = DatasetSessionMetadata(
        writer_id=writer_id,
        session_id=session_id,
        protocol_id=protocol_id,
        hand="Right",
        mirror_state=True,
        trigger_type=trigger_type,
        pen_state_quality=pen_quality,
        distance_tag="normal",
        lighting_tag="bright",
        blocks=[
            BlockMetadata(
                block_id=0,
                speed_tag="normal",
                size_tag="normal",
                distance_tag="normal",
                lighting_tag="bright",
                start_t=float(t[0]),
                end_t=float(t[-1]),
                start_frame=0,
                end_frame=num_frames,
            )
        ],
        camera_fingerprint=CameraFingerprint(
            device_name="Synthetic Test Camera",
            actual_width=640,
            actual_height=480,
            actual_fps=float(fps),
            camera_id=0,
            device_id="synthetic:cam0",
            backend="SYNTHETIC",
        ),
        software_version="test-10a",
        config_hash=dcfg.config_hash(),
        consent=ConsentMetadata(version=dcfg.consent_version, timestamp=1000.0, writer_id=writer_id),
        calibration_anchor_id="anchor_01",
        data_origin=DataOrigin.SYNTHETIC.value,
        filter_config=asdict(acfg),
        created_at=1001.0,
    )
    anchor = CalibrationAnchorSegment(
        anchor_id="anchor_01",
        start_frame=0,
        end_frame=4,
        hold_start_frame=0,
        hold_end_frame=2,
        corner_frames=[2, 3],
    )
    return DatasetSession(
        metadata=meta,
        t=t,
        frame_age_ms=frame_age_ms,
        measured_fps=measured_fps,
        seconds_since_rest=seconds_since_rest,
        landmarks_raw=landmarks_raw,
        world_landmarks=world_landmarks,
        handedness=handedness,
        confidence=confidence,
        tracking_valid=tracking_valid,
        invalid_reason=invalid_reason,
        trigger_signal=trigger_signal,
        pen_state=pen_state,
        events=events,
        samples=samples,
        calibration_anchor=anchor,
        cap_xy=cap_xy,
        cap_conf=cap_conf,
    )


def test_config_defaults_and_hash(tmp_path):
    cfg = load_dataset_config()
    assert cfg.writers == 1
    assert cfg.trigger == "HOLD_SPACE"
    assert cfg.block_length_s == 120.0
    assert cfg.rest_s == 45.0
    assert cfg.min_fps_gate == 15.0
    assert cfg.min_visible_hand_pct == 90.0
    assert cfg.idle_timeout_s == 1.5
    assert cfg.countdown_enabled is False
    assert set(UNVALIDATED_FIELDS) >= {
        "block_length_s", "rest_s", "min_fps_gate", "min_visible_hand_pct", "idle_timeout_s"
    }
    cfg_path = tmp_path / "ds_cfg.json"
    cfg.save(cfg_path)
    loaded = load_dataset_config(cfg_path)
    assert loaded.config_hash() == cfg.config_hash()

    bad = loaded.to_dict()
    bad["schema_version"] = 999
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SchemaVersionError):
        load_dataset_config(cfg_path)


def test_synthetic_round_trip_and_optional_fields(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    storage.save_consent("w_syn_01", accepted=True, timestamp=1000.0)

    sess = _build_synthetic_session(
        trigger_type=TriggerType.PINCH.value,
        invalid_indices={2, 16},
        include_world=True,
        include_cap=False,
    )
    sess_dir = storage.save_session(sess)
    assert (sess_dir / "session.npz").is_file()
    assert (sess_dir / "manifest.json").is_file()
    assert (root / "manifest.json").is_file()
    assert (root / "index.jsonl").is_file()

    reloaded = storage.load_session("w_syn_01", "s_syn_01")
    assert reloaded.metadata.data_origin == DataOrigin.SYNTHETIC.value
    assert reloaded.metadata.pen_state_quality == PenStateQuality.DERIVED.value
    assert reloaded.metadata.trigger_type == TriggerType.PINCH.value
    assert np.array_equal(reloaded.t, sess.t)
    assert np.allclose(reloaded.landmarks_raw, sess.landmarks_raw, equal_nan=True)
    assert reloaded.world_landmarks is not None
    assert np.allclose(reloaded.world_landmarks, sess.world_landmarks, equal_nan=True)
    assert reloaded.cap_xy is None and reloaded.cap_conf is None
    assert [e.event_type for e in reloaded.events] == [e.event_type for e in sess.events]
    assert [s.sample_id for s in reloaded.samples] == [s.sample_id for s in sess.samples]
    assert reloaded.calibration_anchor == sess.calibration_anchor

    # Index JSONL round trip check
    rows = storage.list_sessions()
    assert len(rows) == 1
    assert rows[0]["session_id"] == "s_syn_01"
    assert rows[0]["data_origin"] == DataOrigin.SYNTHETIC.value
    assert rows[0]["num_frames"] == 30


def test_schema_version_handling(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    storage.save_consent("w_syn_01", accepted=True, timestamp=1000.0)
    sess = _build_synthetic_session()
    sdir = storage.save_session(sess)

    man_path = sdir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for bad_ver in (99, 0, -1, "1", True, None):
        bad_man = dict(man)
        if bad_ver is None:
            bad_man.pop("schema_version", None)
        else:
            bad_man["schema_version"] = bad_ver
        man_path.write_text(json.dumps(bad_man), encoding="utf-8")
        with pytest.raises(SchemaVersionError):
            storage.load_session("w_syn_01", "s_syn_01")


def test_checksum_catches_changed_byte(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    storage.save_consent("w_syn_01", accepted=True, timestamp=1000.0)
    sess = _build_synthetic_session()
    sdir = storage.save_session(sess)

    # 1. Flip one byte in session.npz on disk
    npz_path = sdir / "session.npz"
    orig_npz = bytearray(npz_path.read_bytes())
    orig_npz[-5] ^= 0x01
    npz_path.write_bytes(bytes(orig_npz))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        storage.load_session("w_syn_01", "s_syn_01")

    # Restore NPZ, then flip one byte in session manifest while keeping root manifest checksum check active
    storage.save_session(sess)
    man_path = sdir / "manifest.json"
    man_bytes = bytearray(man_path.read_bytes())
    idx = man_bytes.rfind(b"SYNTHETIC")
    man_bytes[idx] = ord("s")
    man_path.write_bytes(bytes(man_bytes))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        storage.load_session("w_syn_01", "s_syn_01")

    # 2. Export & flip one byte inside archive payload -> import catches checksum mismatch
    storage.save_session(sess)
    archive = tmp_path / "export.zip"
    storage.export_archive(archive)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            raw = bytearray(zin.read(item.filename))
            if item.filename.endswith("session.npz"):
                raw[-3] ^= 0xFF
            zout.writestr(item, bytes(raw))
    target_storage = DatasetStorage(tmp_path / "ds_target")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        target_storage.import_archive(tampered)
    assert list((tmp_path / "ds_target").glob("*")) == []


def test_recording_blocked_without_consent_and_ui_http_gate(tmp_path):
    ds_root = tmp_path / "ds"
    storage = DatasetStorage(ds_root)
    sess = _build_synthetic_session(writer_id="w_noconsent")
    with pytest.raises(ConsentRequiredError, match="CONSENT_REQUIRED"):
        storage.save_session(sess)
    assert not (ds_root / "writers" / "w_noconsent" / "sessions").exists()

    # Revoked consent must also block saving
    storage.save_consent("w_noconsent", accepted=True, revoked=True, timestamp=1000.0)
    with pytest.raises(ConsentRequiredError):
        storage.save_session(sess)

    # WebRuntime / HTTP UI consent flow test
    clock = FakeClock(500.0)
    lib = ProfileLibrary(tmp_path / "profs")
    cfg = Config(dataset_data_root=str(ds_root))
    runtime = WebRuntime(cfg, clock=clock, wall_clock=clock, profile_library=lib, dataset_root=ds_root)
    server = make_server(runtime, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        runtime.command({"action": "profile_create", "client": "c1", "name": "TejuPrivatePII"})
        with urlopen(f"{url}/api/dataset/consent", timeout=3) as res:
            cstate = json.load(res)
        assert cstate["recording_allowed"] is False
        assert cstate["blocked_reason"] == "CONSENT_REQUIRED"
        assert cstate["consent_version"] == "1.0"
        assert "TejuPrivatePII" not in cstate["writer_id"]

        with pytest.raises(ConsentRequiredError):
            runtime.require_dataset_recording()

        # Unchecked submission fails cleanly with HTTP 403 CONSENT_REQUIRED
        bad_req = Request(
            f"{url}/api/command",
            data=json.dumps({"action": "dataset_consent_accept", "client": "c1", "accepted": False}).encode(),
            headers={"X-Airwrite": "1", "Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(bad_req, timeout=3)
        assert exc.value.code == 403
        assert json.loads(exc.value.read().decode())["code"] == "CONSENT_REQUIRED"

        # Accept consent with optional self-reported fields
        ok_req = Request(
            f"{url}/api/command",
            data=json.dumps({
                "action": "dataset_consent_accept",
                "client": "c1",
                "accepted": True,
                "self_reported": {"handedness_self_report": "Right", "age_bracket": "25-34", "experience_note": "first run"},
            }).encode(),
            headers={"X-Airwrite": "1", "Content-Type": "application/json"},
        )
        with urlopen(ok_req, timeout=3) as res:
            assert res.status == 200 and json.load(res)["ok"]

        wid = runtime.require_dataset_recording()
        assert wid == cstate["writer_id"]
        # Ensure PII profile display name never appears anywhere in dataset files
        for f in ds_root.rglob("*.json*"):
            assert "TejuPrivatePII" not in f.read_text(encoding="utf-8")

        # Save a synthetic session for this writer, then trigger delete-my-data via UI command
        storage.save_session(_build_synthetic_session(writer_id=wid, session_id="s_ui_01"))
        del_req = Request(
            f"{url}/api/command",
            data=json.dumps({"action": "dataset_delete_my_data", "client": "c1"}).encode(),
            headers={"X-Airwrite": "1", "Content-Type": "application/json"},
        )
        with urlopen(del_req, timeout=3) as res:
            assert res.status == 200
        assert not (ds_root / "writers" / wid).exists()
        assert storage.list_sessions(writer_id=wid) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()


def test_per_writer_delete_removes_every_file_preserving_others(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    wid_a = new_pseudonymous_writer_id("writer-alpha")
    wid_b = new_pseudonymous_writer_id("writer-beta")
    storage.save_consent(wid_a, accepted=True, timestamp=100.0)
    storage.save_consent(wid_b, accepted=True, timestamp=101.0)
    storage.save_session(_build_synthetic_session(writer_id=wid_a, session_id="s_a1"))
    storage.save_session(_build_synthetic_session(writer_id=wid_a, session_id="s_a2"))
    storage.save_session(_build_synthetic_session(writer_id=wid_b, session_id="s_b1"))

    res = storage.delete_writer(wid_a)
    assert res["deleted"] is True and res["files_removed"] >= 5

    # Every file and directory belonging to writer A is gone; writer B intact
    assert not (root / "writers" / wid_a).exists()
    all_remaining = [p.relative_to(root).as_posix() for p in root.rglob("*")]
    assert not any(wid_a in rel for rel in all_remaining)
    assert wid_a not in (root / "manifest.json").read_text(encoding="utf-8")
    assert wid_a not in (root / "index.jsonl").read_text(encoding="utf-8")

    # Writer B still loads cleanly
    loaded_b = storage.load_session(wid_b, "s_b1")
    assert loaded_b.metadata.writer_id == wid_b


def test_bad_archives_rejected_and_valid_round_trip(tmp_path):
    src_root = tmp_path / "src"
    src = DatasetStorage(src_root)
    src.save_consent("w_exp", accepted=True, timestamp=1000.0)
    src.save_session(_build_synthetic_session(writer_id="w_exp", session_id="s_exp"))

    valid_zip = tmp_path / "valid.zip"
    src.export_archive(valid_zip)

    # Valid import round trip
    dst_ok = DatasetStorage(tmp_path / "dst_ok")
    imp = dst_ok.import_archive(valid_zip)
    assert imp["imported_sessions"] == ["s_exp"]
    loaded = dst_ok.load_session("w_exp", "s_exp")
    assert loaded.metadata.session_id == "s_exp"

    # Build helper to clone & corrupt archive
    def _make_bad_zip(name: str, mutator) -> Path:
        out = tmp_path / name
        with zipfile.ZipFile(valid_zip, "r") as zin:
            items = [(info, zin.read(info.filename)) for info in zin.infolist()]
        mutator(items)
        with zipfile.ZipFile(out, "w") as zout:
            for info, data in items:
                zout.writestr(info, data)
        return out

    # 1. Path traversal
    def add_traversal(items):
        items.append((zipfile.ZipInfo("../evil.json"), b"{}"))
    with pytest.raises(ValueError, match="traversal|unsafe"):
        DatasetStorage(tmp_path / "dst1").import_archive(_make_bad_zip("trav.zip", add_traversal))

    # 2. Forbidden image/video file inside archive
    def add_image(items):
        items.append((zipfile.ZipInfo("writers/w_exp/frame.png"), b"\x89PNG\r\n\x1a\n"))
    with pytest.raises(ValueError, match="forbidden media"):
        DatasetStorage(tmp_path / "dst2").import_archive(_make_bad_zip("img.zip", add_image))

    # 3. Symlink entry
    def add_symlink(items):
        zi = zipfile.ZipInfo("writers/w_exp/link.json")
        zi.external_attr = 0o120777 << 16
        items.append((zi, b"target.json"))
    with pytest.raises(ValueError, match="symlink"):
        DatasetStorage(tmp_path / "dst3").import_archive(_make_bad_zip("sym.zip", add_symlink))

    # 4. Unsupported schema_version in archive_manifest.json
    def bad_schema(items):
        for idx, (info, raw) in enumerate(items):
            if info.filename == "archive_manifest.json":
                doc = json.loads(raw.decode("utf-8"))
                doc["schema_version"] = 42
                items[idx] = (info, json.dumps(doc).encode("utf-8"))
    with pytest.raises(SchemaVersionError):
        DatasetStorage(tmp_path / "dst4").import_archive(_make_bad_zip("bad_ver.zip", bad_schema))

    # 5. Unlisted extra JSON file
    def add_unlisted(items):
        items.append((zipfile.ZipInfo("writers/w_exp/sneaky.json"), b"{}"))
    with pytest.raises(ValueError, match="manifest mismatch"):
        DatasetStorage(tmp_path / "dst5").import_archive(_make_bad_zip("extra.zip", add_unlisted))

    # 6. Zip exceeds entry limit / size limit
    small_cfg = DatasetConfig(max_import_bytes=2048, max_import_files=2)
    with pytest.raises(ValueError, match="too many entries|size"):
        DatasetStorage(tmp_path / "dst6", config=small_cfg).import_archive(valid_zip)

    # 7. Pickled object array inside NPZ
    def pickle_npz(items):
        buf = io.BytesIO()
        np.savez(buf, evil=np.array([{"a": 1}], dtype=object))
        evil_bytes = buf.getvalue()
        import hashlib
        sha = hashlib.sha256(evil_bytes).hexdigest()
        for idx, (info, raw) in enumerate(items):
            if info.filename.endswith("session.npz"):
                items[idx] = (zipfile.ZipInfo(info.filename), evil_bytes)
            elif info.filename == "archive_manifest.json":
                doc = json.loads(raw.decode("utf-8"))
                for f in doc["files"]:
                    if f["path"].endswith("session.npz"):
                        f["sha256"] = sha
                        f["size"] = len(evil_bytes)
                items[idx] = (zipfile.ZipInfo(info.filename), json.dumps(doc).encode("utf-8"))
    with pytest.raises(ValueError):
        DatasetStorage(tmp_path / "dst7").import_archive(_make_bad_zip("pickle.zip", pickle_npz))


def test_no_image_or_video_file_type_ever_written(tmp_path):
    root = tmp_path / "ds"
    storage = DatasetStorage(root)
    storage.save_consent("w_priv", accepted=True, timestamp=500.0)
    storage.save_session(_build_synthetic_session(writer_id="w_priv", session_id="s_priv"))

    for ext in (".png", ".jpg", ".mp4", ".avi", ".exe", ".py"):
        with pytest.raises(ValueError):
            assert_allowed_dataset_path(root / f"bad{ext}")

    written_media = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTENSIONS
    ]
    assert written_media == []


@pytest.mark.parametrize("trigger_mode", ["space", "pinch"])
def test_replay_filtered_parity_with_live_pipeline(tmp_path, trigger_mode):
    """Feed synthetic detections through live HandTracker + InkSession, store, and verify replay_filtered parity."""
    clock = FakeClock(10.0)
    app_cfg = Config(trigger_mode=trigger_mode, pen_finger="middle" if trigger_mode == "pinch" else "index")
    tracker = HandTracker(app_cfg)
    canvas = VectorCanvas(app_cfg, clock)
    live_session = InkSession(app_cfg, canvas)

    n_frames = 35
    dt = 1.0 / 30.0
    lm_seq = np.full((n_frames, 21, 3), np.nan, dtype=np.float32)
    t_arr = np.zeros(n_frames, dtype=np.float64)
    fps_arr = np.full(n_frames, 30.0, dtype=np.float32)
    age_arr = np.full(n_frames, 5.0, dtype=np.float32)
    rest_arr = np.zeros(n_frames, dtype=np.float32)
    hand_arr = np.empty(n_frames, dtype="U8")
    conf_arr = np.zeros(n_frames, dtype=np.float32)
    valid_arr = np.zeros(n_frames, dtype=np.bool_)
    reason_arr = np.empty(n_frames, dtype="U20")
    trig_arr = np.zeros(n_frames, dtype=np.float32)
    pen_arr = np.empty(n_frames, dtype="U8")

    live_cursors: list[tuple[float, float] | None] = []
    # Frame schedule:
    # 0-2: hover (trigger off -> clears require_fresh_trigger)
    # 3-14: stroke 1 (trigger on)
    # 15-16: dropout (no detection -> triggers suspension / stroke 1 end)
    # 17-20: recovery hover (trigger off >= recovery_frames=3)
    # 21-31: stroke 2 (trigger on)
    # 32-34: release hover (trigger off -> stroke 2 end)
    for i in range(n_frames):
        now = clock.advance(dt)
        t_arr[i] = now
        rest_arr[i] = float(i * dt)
        is_drop = i in (15, 16)
        is_down = (3 <= i <= 14) or (21 <= i <= 31)

        if is_drop:
            detections = []
            space_held = is_down
        else:
            x = 0.28 + 0.45 * (i / (n_frames - 1))
            y = 0.45 + 0.10 * math.sin(i * 0.3)
            pr = 0.18 if is_down else 0.72
            lm = _synthetic_hand_landmarks(x, y, pinch_ratio=pr)
            lm_seq[i] = lm
            detections = [Detection(landmarks=lm.astype(np.float64), confidence=0.95, handedness="Right")]
            space_held = is_down

        track = tracker.update(detections, now, now + 0.005)
        live_session.update(track, space_held=space_held)

        valid_arr[i] = track.valid
        reason_arr[i] = track.reason.value
        hand_arr[i] = "Right" if track.valid else ""
        conf_arr[i] = 0.95 if track.valid else 0.0
        trig_arr[i] = (
            (1.0 if space_held else 0.0)
            if trigger_mode == "space"
            else (track.pinch_ratio if track.valid and math.isfinite(track.pinch_ratio) else math.nan)
        )
        pen_arr[i] = (
            PenStateLabel.INK.value
            if live_session.pen.state.value == "WRITING"
            else PenStateLabel.TRANSIT.value
        )
        live_cursors.append(live_session.cursor)

    dcfg = DatasetConfig(trigger="PINCH" if trigger_mode == "pinch" else "HOLD_SPACE")
    sess = DatasetSession(
        metadata=DatasetSessionMetadata(
            writer_id="w_parity",
            session_id=f"s_parity_{trigger_mode}",
            protocol_id="PILOT",
            hand="Right",
            mirror_state=True,
            trigger_type=dcfg.trigger,
            pen_state_quality=PenStateQuality.DERIVED.value if trigger_mode == "pinch" else PenStateQuality.EXACT.value,
            camera_fingerprint=CameraFingerprint("Synthetic", 640, 480, 30.0),
            software_version="test-10a",
            config_hash=dcfg.config_hash(),
            consent=ConsentMetadata(version="1.0", timestamp=100.0, writer_id="w_parity"),
            data_origin=DataOrigin.SYNTHETIC.value,
            filter_config=asdict(app_cfg),
            created_at=100.0,
        ),
        t=t_arr,
        frame_age_ms=age_arr,
        measured_fps=fps_arr,
        seconds_since_rest=rest_arr,
        landmarks_raw=lm_seq,
        handedness=hand_arr,
        confidence=conf_arr,
        tracking_valid=valid_arr,
        invalid_reason=reason_arr,
        trigger_signal=trig_arr,
        pen_state=pen_arr,
    )
    storage = DatasetStorage(tmp_path / f"ds_{trigger_mode}", config=dcfg)
    storage.save_consent("w_parity", accepted=True, timestamp=100.0)
    storage.save_session(sess)
    reloaded = storage.load_session("w_parity", f"s_parity_{trigger_mode}")

    replay = replay_filtered(reloaded, app_cfg)
    assert len(canvas.strokes) == 2
    assert len(replay.strokes) == len(canvas.strokes)
    assert np.array_equal(replay.pen_state, pen_arr)

    # Stated floating-point tolerance: float32 quantization of landmarks (~1.2e-7) scaled by
    # canvas reach projection (~1371 px) yields < 1e-2 px after OneEuro smoothing.
    TOLERANCE_PX = 1e-2
    max_stroke_diff = 0.0
    for live_stroke, rep_stroke in zip(canvas.strokes, replay.strokes):
        live_pts = np.asarray(live_stroke.raw_points, dtype=np.float64)
        assert rep_stroke.shape == live_pts.shape
        diff = float(np.max(np.abs(rep_stroke - live_pts)))
        max_stroke_diff = max(max_stroke_diff, diff)
        assert diff <= TOLERANCE_PX

    max_cursor_diff = 0.0
    for i, lc in enumerate(live_cursors):
        if lc is None:
            assert np.isnan(replay.filtered_xy[i]).all()
        else:
            diff = float(np.max(np.abs(replay.filtered_xy[i] - np.asarray(lc, dtype=np.float64))))
            max_cursor_diff = max(max_cursor_diff, diff)
            assert diff <= TOLERANCE_PX
    assert max_stroke_diff <= TOLERANCE_PX and max_cursor_diff <= TOLERANCE_PX


def test_dataset_card_matches_independent_fixture_computation(tmp_path):
    root = tmp_path / "ds_card"
    storage = DatasetStorage(root)
    storage.save_consent("w_01", accepted=True, timestamp=100.0)
    storage.save_consent("w_02", accepted=True, timestamp=101.0)

    # Build 2 sessions with distinct conditions, fps flags, and invalid frames
    s1 = _build_synthetic_session(
        writer_id="w_01",
        session_id="s_01",
        num_frames=30,
        fps=30.0,
        invalid_indices={0, 1, 2},  # 27/30 valid
        fps_flag_samples=(False, True),
    )
    s2 = _build_synthetic_session(
        writer_id="w_02",
        session_id="s_02",
        trigger_type=TriggerType.PINCH.value,
        num_frames=20,
        fps=20.0,
        invalid_indices={5},  # 19/20 valid
        fps_flag_samples=(True, True),
    )
    storage.save_session(s1)
    storage.save_session(s2)

    card = compute_dataset_card(root)

    # Independently expected values from fixture definitions above
    expected_total_frames = 30 + 20
    expected_valid_frames = 27 + 19
    expected_valid_pct = round(100.0 * expected_valid_frames / expected_total_frames, 4)
    expected_total_samples = 4
    expected_fps_flagged = 3
    expected_fps_flagged_pct = round(100.0 * expected_fps_flagged / expected_total_samples, 4)
    expected_duration = round((29 / 30.0) + (19 / 20.0), 6)

    assert card["total_writers"] == 2
    assert card["total_sessions"] == 2
    assert card["real_sessions"] == 0
    assert card["synthetic_sessions"] == 2
    assert card["total_frames"] == expected_total_frames
    assert card["valid_frames"] == expected_valid_frames
    assert card["tracking_valid_pct"] == expected_valid_pct
    assert card["total_samples"] == expected_total_samples
    assert card["fps_flagged_samples"] == expected_fps_flagged
    assert card["fps_flagged_pct"] == expected_fps_flagged_pct
    assert abs(card["total_duration_s"] - expected_duration) < 1e-4
    assert card["counts_by_class"] == {"LETTER": 2, "WORD": 2}
    assert card["counts_by_condition"]["trigger_type"] == {"HOLD_SPACE": 2, "PINCH": 2}
    assert card["counts_by_condition"]["pen_state_quality"] == {"EXACT": 2, "DERIVED": 2}
    assert card["counts_by_condition"]["data_origin"] == {"SYNTHETIC": 4}
    assert card["counts_by_writer"]["w_01"]["valid_frames"] == 27
    assert card["counts_by_writer"]["w_02"]["fps_flagged_samples"] == 2

    # CLI check (exclude-synthetic vs all)
    assert dataset_card_script.main(["--data-root", str(root), "--json"]) == 0
    real_only = compute_dataset_card(root, include_synthetic=False)
    assert real_only["total_sessions"] == 0 and real_only["tracking_valid_pct"] is None
