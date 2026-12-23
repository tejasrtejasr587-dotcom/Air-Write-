"""Headless CLI tests for scripts/train_writer.py (pure NumPy, zero GUI imports)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from airwrite.config import Config
from core.dataset.config import DatasetConfig
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    PenStateLabel,
    PenStateQuality,
)
from core.dataset.storage import DatasetStorage


def _build_synthetic_session(
    storage: DatasetStorage,
    writer_id: str,
    session_id: str,
    specs: list[tuple[str, float, float]],
) -> None:
    """Create one synthetic session with distinct trajectories per target label."""
    frames_t: list[float] = []
    frames_lm: list[np.ndarray] = []
    frames_pen: list[str] = []
    samples: list[DatasetSample] = []
    t_cur = 0.0
    dt = 1.0 / 30.0
    for idx, (label, vx, vy) in enumerate(specs, start=1):
        s0 = len(frames_t)
        n_pts = 18
        for k in range(n_pts):
            lm = np.zeros((21, 3), dtype=np.float32)
            px = 0.30 + vx * (k / max(1, n_pts - 1))
            py = 0.30 + vy * (k / max(1, n_pts - 1))
            if label == "c":
                ang = np.pi * (k / max(1, n_pts - 1))
                px = 0.50 + 0.14 * np.cos(ang)
                py = 0.50 + 0.14 * np.sin(ang)
            lm[0] = [px, py + 0.15, 0.0]
            lm[5] = [px - 0.02, py, 0.0]
            lm[9] = [px, py, 0.0]
            lm[13] = [px + 0.03, py, 0.0]
            lm[17] = [px + 0.06, py, 0.0]
            lm[6] = [px, py - 0.05, 0.0]
            lm[7] = [px, py - 0.08, 0.0]
            lm[8] = [px, py, 0.0]
            frames_t.append(t_cur)
            frames_lm.append(lm)
            frames_pen.append(PenStateLabel.INK.value if 2 <= k <= n_pts - 3 else PenStateLabel.TRANSIT.value)
            t_cur += dt
        s1 = len(frames_t)
        samples.append(
            DatasetSample(
                sample_id=f"smp_{idx:04d}",
                target_text=label,
                label_type="LETTER",
                confirmed=True,
                start_frame=s0,
                end_frame=s1,
                block_id=0,
                prompt_id=f"SYN:{label}:{idx}",
                fps_flag=False,
                visibility_flag=False,
                discarded=False,
                measured_fps=30.0,
                visible_hand_pct=100.0,
                data_origin=DataOrigin.SYNTHETIC.value,
                attempt_index=idx,
                finger="index",
            )
        )

    n = len(frames_t)
    meta = DatasetSessionMetadata(
        writer_id=writer_id,
        session_id=session_id,
        protocol_id="PILOT",
        hand="Right",
        mirror_state=True,
        trigger_type="HOLD_SPACE",
        pen_state_quality=PenStateQuality.EXACT.value,
        distance_tag="normal",
        lighting_tag="normal",
        consent=ConsentMetadata(version="1.0", timestamp=1.0, writer_id=writer_id),
        camera_fingerprint=CameraFingerprint(device_name="Synthetic", actual_width=640, actual_height=480, actual_fps=30.0),
        software_version="test",
        config_hash="0" * 64,
        data_origin=DataOrigin.SYNTHETIC.value,
        filter_config=asdict(Config()),
    )
    sess = DatasetSession(
        metadata=meta,
        t=np.asarray(frames_t, dtype=np.float64),
        frame_age_ms=np.full(n, 4.0, dtype=np.float32),
        measured_fps=np.full(n, 30.0, dtype=np.float32),
        seconds_since_rest=np.asarray(frames_t, dtype=np.float32),
        landmarks_raw=np.stack(frames_lm, axis=0),
        handedness=np.array(["Right"] * n),
        confidence=np.full(n, 0.95, dtype=np.float32),
        tracking_valid=np.ones(n, dtype=bool),
        invalid_reason=np.array(["OK"] * n),
        trigger_signal=np.array([1.0 if p == PenStateLabel.INK.value else 0.0 for p in frames_pen], dtype=np.float32),
        pen_state=np.array(frames_pen),
        samples=samples,
    )
    storage.save_session(sess)


def test_train_writer_cli_help_loads_zero_gui_modules():
    proc = subprocess.run(
        [sys.executable, "scripts/train_writer.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--export-features" in proc.stdout

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, '.'); "
                "import scripts.train_writer; "
                "bad=[m for m in sys.modules if any(m==b or m.startswith(b+'.') for b in ('PySide6','PyQt5','PyQt6','cv2','tkinter'))]; "
                "assert not bad, f'GUI loaded: {bad}'; print('ZERO_GUI_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert "ZERO_GUI_OK" in probe.stdout


def test_train_writer_cli_three_sessions_leak_free_and_feature_export(tmp_path):
    ds_root = tmp_path / "ds"
    out_dir = tmp_path / "out"
    export_npz = tmp_path / "export" / "features_30hz.npz"
    storage = DatasetStorage(data_root=ds_root, config=DatasetConfig())
    storage.save_consent("w_syn", accepted=True, timestamp=1.0)

    specs = [("a", 0.35, 0.0), ("b", 0.0, 0.35), ("c", 0.25, 0.25)]
    for sid in ("s_001", "s_002", "s_003"):
        _build_synthetic_session(storage, "w_syn", sid, specs)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/train_writer.py",
            "--data-root",
            str(ds_root),
            "--out-dir",
            str(out_dir),
            "--export-features",
            str(export_npz),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["status"] == "OK"
    assert res["evaluation_mode"] == "CROSS_SESSION"
    assert res["promoted"] is True
    assert res["after_top1"] > (1.0 / 3.0)
    assert not (ds_root / "models").exists(), "Must not mutate --data-root when --out-dir is passed"
    assert (out_dir / "training_report.json").is_file()
    assert (out_dir / "models" / "w_syn" / "registry.json").is_file()

    # Verify exported 30 Hz tensors are finite, labeled, and session-disjoint across splits
    assert export_npz.is_file()
    split_json = export_npz.with_suffix(".split.json")
    assert split_json.is_file()
    meta = json.loads(split_json.read_text(encoding="utf-8"))
    sess_splits = meta["session_splits"]
    assert set(sess_splits.values()) == {"train", "val", "test"}
    assert len(sess_splits) == 3

    z = np.load(export_npz, allow_pickle=False)
    kin = z["kinematics_30hz"]
    lbl = z["ink_vs_transit"]
    ink_v = z["ink_vec"]
    assert kin.ndim == 2 and kin.shape[1] == 7 and kin.shape[0] > 0
    assert np.isfinite(kin).all()
    assert np.isfinite(ink_v).all()
    assert set(np.unique(lbl).tolist()).issubset({0, 1})
    assert 0 in lbl and 1 in lbl

    # Ensure zero raw image/video files exist anywhere in ds_root or export dir
    forbidden = {".png", ".jpg", ".jpeg", ".mp4", ".avi", ".mov", ".mkv"}
    for root in (ds_root, out_dir, export_npz.parent):
        for p in Path(root).rglob("*"):
            assert p.suffix.lower() not in forbidden


def test_train_writer_cli_tiny_dataset_returns_not_enough_data(tmp_path):
    ds_root = tmp_path / "tiny"
    storage = DatasetStorage(data_root=ds_root, config=DatasetConfig())
    storage.save_consent("w_tiny", accepted=True, timestamp=1.0)
    _build_synthetic_session(storage, "w_tiny", "s_only", [("a", 0.3, 0.0)])

    proc = subprocess.run(
        [sys.executable, "scripts/train_writer.py", "--data-root", str(ds_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["status"] == "NOT_ENOUGH_DATA"
    assert res["missing_requirements"]
    assert not (ds_root / "models").exists()
