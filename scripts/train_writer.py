"""scripts/train_writer.py - Headless pure-NumPy dual-stream training & feature export CLI."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset.combined_model import (
    DEFAULT_FUSION_ALPHA,
    _split_train_validation,
    collect_writer_training_features,
    train_and_evaluate_writer_model,
)
from core.dataset.config import load_dataset_config
from core.dataset.qc import FINGER_LANDMARK_MAP, effective_target_text
from core.dataset.schema import (
    FORBIDDEN_MEDIA_EXTENSIONS,
    PenStateLabel,
    assert_allowed_dataset_path,
)
from core.dataset.storage import DatasetStorage

EXPORT_RATE_HZ = 30.0
FORBIDDEN_GUI_MODULES = ("PySide6", "PyQt5", "PyQt6", "tkinter", "cv2")


def _assert_headless_imports() -> None:
    loaded = [m for m in sys.modules if any(m == bad or m.startswith(bad + ".") for bad in FORBIDDEN_GUI_MODULES)]
    if loaded:
        raise RuntimeError(f"Headless training CLI unexpectedly loaded GUI/video modules: {loaded}")


def _resolve_writer_id(storage: DatasetStorage, requested: str | None) -> tuple[str | None, str | None]:
    writers = storage.list_writers()
    if requested:
        return str(requested).strip(), None
    if len(writers) == 1:
        return writers[0], None
    if not writers:
        return None, f"No writers found under {storage.root}."
    return None, f"Multiple writers found ({writers}); pass --writer-id explicitly."


def _assign_session_splits(session_ids: list[str]) -> dict[str, str]:
    """Assign whole sessions deterministically without cross-split leakage."""
    ordered = sorted(set(session_ids))
    n = len(ordered)
    if n >= 3:
        out: dict[str, str] = {}
        for i, sid in enumerate(ordered):
            if i == n - 1:
                out[sid] = "test"
            elif i == n - 2:
                out[sid] = "val"
            else:
                out[sid] = "train"
        return out
    if n == 2:
        return {ordered[0]: "train", ordered[1]: "val"}
    if n == 1:
        return {ordered[0]: "train"}
    return {}


def _aspect_normalize_xy(xy: np.ndarray) -> np.ndarray:
    """Center and scale 2D XY trajectory by max(width, height) preserving aspect ratio."""
    finite_mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    out = np.zeros_like(xy, dtype=np.float64)
    if not np.any(finite_mask):
        return out
    pts = xy[finite_mask]
    mn = np.min(pts, axis=0)
    mx = np.max(pts, axis=0)
    center = 0.5 * (mn + mx)
    span = float(max(mx[0] - mn[0], mx[1] - mn[1], 1e-4))
    out[finite_mask] = (pts - center) / span
    return out


def _resample_sample_30hz(
    t: np.ndarray,
    lm: np.ndarray,
    valid: np.ndarray,
    pen: np.ndarray,
    finger: str = "index",
    *,
    rate_hz: float = EXPORT_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample one sample slice to uniform 30 Hz kinematic (T, 7) + ink_vs_transit (T,) labels."""
    n = int(t.shape[0])
    if n == 0:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int8)

    tip_idx = FINGER_LANDMARK_MAP.get(finger, 8)
    raw_xy = np.full((n, 2), np.nan, dtype=np.float64)
    palm_s = np.zeros(n, dtype=np.float64)
    flex = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if bool(valid[i]) and np.isfinite(lm[i, tip_idx, :2]).all():
            raw_xy[i] = lm[i, tip_idx, :2]
            if np.isfinite(lm[i, 0, :2]).all() and np.isfinite(lm[i, 9, :2]).all():
                ps = float(np.linalg.norm(lm[i, 9, :2] - lm[i, 0, :2]))
                palm_s[i] = ps
                if ps > 1e-6:
                    flex[i] = float(np.linalg.norm(lm[i, tip_idx, :2] - lm[i, 0, :2]) / ps)

    ok_idx = np.flatnonzero(np.isfinite(raw_xy[:, 0]) & np.isfinite(raw_xy[:, 1]))
    if ok_idx.size == 0:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int8)

    # Interpolate missing gaps strictly across observed span for uniform 30 Hz grid
    t_rel = t - float(t[0])
    dur = float(t_rel[-1]) if n >= 2 else 0.0
    if dur <= 1e-4:
        t_grid = np.array([0.0], dtype=np.float64)
    else:
        steps = max(2, int(round(dur * rate_hz)) + 1)
        t_grid = np.linspace(0.0, dur, steps, dtype=np.float64)

    t_ok = t_rel[ok_idx]
    order_keep = np.concatenate([[True], np.diff(t_ok) > 1e-9]) if t_ok.size >= 2 else np.array([True])
    t_ok = t_ok[order_keep]
    idx_ok = ok_idx[order_keep]

    gx = np.interp(t_grid, t_ok, raw_xy[idx_ok, 0])
    gy = np.interp(t_grid, t_ok, raw_xy[idx_ok, 1])
    norm_xy = _aspect_normalize_xy(np.stack([gx, gy], axis=1))
    g_palm = np.interp(t_grid, t_ok, palm_s[idx_ok])
    base_p = float(np.median(g_palm[g_palm > 1e-6])) if np.any(g_palm > 1e-6) else 0.0
    palm_delta = (g_palm - base_p) / max(base_p, 1e-4) if base_p > 1e-6 else np.zeros_like(g_palm)
    g_flex = np.interp(t_grid, t_ok, flex[idx_ok])

    dx = np.gradient(norm_xy[:, 0]) if t_grid.size >= 2 else np.zeros(1)
    dy = np.gradient(norm_xy[:, 1]) if t_grid.size >= 2 else np.zeros(1)
    speed = np.hypot(dx, dy) * rate_hz
    cos_t = np.where(speed > 1e-6, dx / np.maximum(np.hypot(dx, dy), 1e-9), 1.0)
    sin_t = np.where(speed > 1e-6, dy / np.maximum(np.hypot(dx, dy), 1e-9), 0.0)
    speed_norm = speed / max(float(np.max(speed)), 1e-6)

    kin = np.stack([norm_xy[:, 0], norm_xy[:, 1], cos_t, sin_t, speed_norm, palm_delta, g_flex], axis=1)
    kin = np.nan_to_num(kin, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    pen_bin = np.array([1 if str(p) == PenStateLabel.INK.value else 0 for p in pen], dtype=np.float64)
    if n >= 2 and dur > 1e-4:
        t_p = t_rel
        p_keep = np.concatenate([[True], np.diff(t_p) > 1e-9])
        ink_interp = np.interp(t_grid, t_p[p_keep], pen_bin[p_keep])
        labels = (ink_interp >= 0.5).astype(np.int8)
    else:
        labels = np.full(t_grid.shape, int(pen_bin[0]), dtype=np.int8)
    return kin, labels


def export_resampled_features(
    storage: DatasetStorage,
    writer_id: str,
    export_path: Path,
    *,
    cleaner_strength: str = "balanced",
    exclude_flagged: bool = False,
) -> dict[str, Any]:
    """Export fixed-rate 30 Hz aspect-normalized kinematic + ink tensors & leak-free splits."""
    suffix = export_path.suffix.lower()
    if suffix in FORBIDDEN_MEDIA_EXTENSIONS:
        raise ValueError(f"Refusing to export features to forbidden media extension: {export_path}")
    target_npz = export_path if suffix == ".npz" else export_path.with_suffix(".npz")
    assert_allowed_dataset_path(target_npz)
    target_manifest = target_npz.with_suffix(".split.json")

    feats, _ = collect_writer_training_features(
        storage,
        writer_id,
        cleaner_strength=cleaner_strength,
        exclude_flagged=exclude_flagged,
    )
    feat_by_key = {(f.session_id, f.sample_id): f for f in feats}

    sparent = storage.writers_dir / writer_id / "sessions"
    records: list[dict[str, Any]] = []
    kin_chunks: list[np.ndarray] = []
    lbl_chunks: list[np.ndarray] = []
    ink_vecs: list[np.ndarray] = []
    sample_offsets: list[int] = [0]
    session_ids_used: list[str] = []

    if sparent.is_dir():
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            if not sdir.is_dir() or not (sdir / "manifest.json").is_file():
                continue
            sess = storage.load_session(writer_id, sdir.name)
            for smp in sess.samples:
                if smp.discarded:
                    continue
                fobj = feat_by_key.get((sess.metadata.session_id, smp.sample_id))
                if fobj is None:
                    continue
                s0, s1 = smp.start_frame, smp.end_frame
                if s1 <= s0:
                    continue
                kin, lbl = _resample_sample_30hz(
                    sess.t[s0:s1],
                    sess.landmarks_raw[s0:s1],
                    sess.tracking_valid[s0:s1],
                    sess.pen_state[s0:s1],
                    finger=getattr(smp, "finger", "index") or "index",
                )
                if kin.shape[0] == 0:
                    continue
                ink_arr = np.asarray(fobj.ink_vec if fobj.ink_vec else np.zeros(80, dtype=np.float32), dtype=np.float32)
                if ink_arr.shape != (80,):
                    padded = np.zeros(80, dtype=np.float32)
                    padded[:min(80, ink_arr.size)] = ink_arr.ravel()[:80]
                    ink_arr = padded
                ink_arr = np.nan_to_num(ink_arr, nan=0.0, posinf=0.0, neginf=0.0)
                kin_chunks.append(kin)
                lbl_chunks.append(lbl)
                ink_vecs.append(ink_arr)
                sample_offsets.append(sample_offsets[-1] + int(kin.shape[0]))
                sid = sess.metadata.session_id
                session_ids_used.append(sid)
                records.append({
                    "session_id": sid,
                    "sample_id": smp.sample_id,
                    "target_text": effective_target_text(smp),
                    "num_steps_30hz": int(kin.shape[0]),
                    "ink_steps": int(np.sum(lbl == 1)),
                    "transit_steps": int(np.sum(lbl == 0)),
                })

    split_map = _assign_session_splits(session_ids_used)
    for rec in records:
        rec["split"] = split_map.get(rec["session_id"], "train")

    kin_cat = np.concatenate(kin_chunks, axis=0) if kin_chunks else np.zeros((0, 7), dtype=np.float32)
    lbl_cat = np.concatenate(lbl_chunks, axis=0) if lbl_chunks else np.zeros((0,), dtype=np.int8)
    ink_mat = np.stack(ink_vecs, axis=0) if ink_vecs else np.zeros((0, 80), dtype=np.float32)

    target_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target_npz,
        kinematics_30hz=kin_cat,
        ink_vs_transit=lbl_cat,
        ink_vec=ink_mat,
        sample_offsets=np.asarray(sample_offsets, dtype=np.int32),
        sample_ids=np.asarray([r["sample_id"] for r in records]),
        session_ids=np.asarray([r["session_id"] for r in records]),
        target_texts=np.asarray([r["target_text"] for r in records]),
        splits=np.asarray([r["split"] for r in records]),
    )
    split_manifest = {
        "writer_id": writer_id,
        "resample_hz": EXPORT_RATE_HZ,
        "aspect_ratio_normalized": True,
        "total_samples": len(records),
        "total_steps_30hz": int(kin_cat.shape[0]),
        "session_splits": split_map,
        "split_counts": dict(Counter(r["split"] for r in records)),
        "npz_file": str(target_npz),
        "samples": records,
    }
    target_manifest.write_text(json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "npz_path": str(target_npz),
        "split_manifest_path": str(target_manifest),
        "total_samples": len(records),
        "total_steps_30hz": int(kin_cat.shape[0]),
        "session_splits": split_map,
        "split_counts": split_manifest["split_counts"],
    }


def _missing_requirements(features: list[Any], split_mode: str) -> list[str]:
    msgs: list[str] = []
    sessions = sorted({f.session_id for f in features})
    cls_counts = Counter(f.target_text for f in features if f.target_text)
    if len(cls_counts) < 2 or sum(1 for c in cls_counts.values() if c >= 2) < 2:
        msgs.append("Record at least 2 distinct characters with >= 2 non-discarded attempts each.")
    if len(sessions) < 3:
        msgs.append(f"Record at least 3 sessions with non-discarded samples for leak-free splits (found {len(sessions)}).")
    if split_mode != "CROSS_SESSION":
        msgs.append("Include at least 2 overlapping characters across separate sessions (pass --allow-single-session to run an opt-in single-session estimate).")
    return msgs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Headless pure-NumPy AirWrite writer training, evaluation, and 30 Hz feature export."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/dataset"), help="Dataset root directory.")
    parser.add_argument("--config", type=Path, help="Optional DatasetConfig JSON path.")
    parser.add_argument("--writer-id", help="Writer ID (auto-detected if exactly one writer exists).")
    parser.add_argument("--out-dir", type=Path, help="Optional output directory for checkpoints and training_report.json (never mutates --data-root).")
    parser.add_argument("--cleaner-strength", choices=("off", "gentle", "balanced", "strong"), default="balanced")
    parser.add_argument("--alpha", type=float, default=DEFAULT_FUSION_ALPHA, help="Kinematic branch fusion weight [0..1].")
    parser.add_argument("--exclude-flagged", action="store_true", help="Exclude QC-flagged samples from training.")
    parser.add_argument("--force-promote", action="store_true", help="Promote candidate checkpoint even if accuracy regresses.")
    parser.add_argument("--allow-single-session", action="store_true", help="Opt in to SINGLE_SESSION_ESTIMATE when cross-session overlap is unavailable.")
    parser.add_argument("--export-features", type=Path, help="Export fixed-rate 30 Hz kinematic + ink tensors (.npz + .split.json).")
    return parser


def main(argv: list[str] | None = None) -> int:
    _assert_headless_imports()
    args = build_parser().parse_args(argv)
    if not (0.0 <= float(args.alpha) <= 1.0) or not math.isfinite(float(args.alpha)):
        print(json.dumps({"status": "ERROR", "reason": "--alpha must be finite in [0.0, 1.0]."}, indent=2))
        return 1

    cfg = load_dataset_config(args.config)
    storage = DatasetStorage(data_root=args.data_root, config=cfg)
    writer_id, err = _resolve_writer_id(storage, args.writer_id)
    if err is not None or writer_id is None:
        print(json.dumps({"status": "NOT_ENOUGH_DATA", "reason": err, "data_root": str(storage.root)}, indent=2))
        return 0

    features, stats = collect_writer_training_features(
        storage,
        writer_id,
        cleaner_strength=args.cleaner_strength,
        exclude_flagged=bool(args.exclude_flagged),
    )
    class_counts = Counter(f.target_text for f in features if f.target_text)
    sessions_used = sorted({f.session_id for f in features})
    _, _, split_mode = _split_train_validation(features) if features else ([], [], "NONE")

    export_info: dict[str, Any] | None = None
    if args.export_features is not None:
        export_info = export_resampled_features(
            storage,
            writer_id,
            args.export_features,
            cleaner_strength=args.cleaner_strength,
            exclude_flagged=bool(args.exclude_flagged),
        )

    if len(class_counts) < 2 or sum(1 for c in class_counts.values() if c >= 2) < 2:
        out: dict[str, Any] = {
            "status": "NOT_ENOUGH_DATA",
            "writer_id": writer_id,
            "data_root": str(storage.root),
            "reason": (
                "Need at least 2 distinct characters with at least 2 non-discarded attempts each "
                f"(currently {len(class_counts)} classes, {len(features)} usable attempts)."
            ),
            "missing_requirements": _missing_requirements(features, split_mode),
            "sessions_with_usable_samples": len(sessions_used),
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
        }
        if export_info is not None:
            out["export"] = export_info
        print(json.dumps(out, indent=2))
        return 0

    if split_mode != "CROSS_SESSION" and not args.allow_single_session:
        out = {
            "status": "NOT_ENOUGH_DATA",
            "writer_id": writer_id,
            "data_root": str(storage.root),
            "evaluation_mode": split_mode,
            "reason": (
                "Insufficient cross-session overlap for leak-free multi-session evaluation. "
                "Re-run with --allow-single-session to produce an opt-in SINGLE_SESSION_ESTIMATE."
            ),
            "missing_requirements": _missing_requirements(features, split_mode),
            "sessions_with_usable_samples": len(sessions_used),
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
        }
        if export_info is not None:
            out["export"] = export_info
        print(json.dumps(out, indent=2))
        return 0

    result = train_and_evaluate_writer_model(
        storage,
        writer_id,
        alpha=float(args.alpha),
        cleaner_strength=args.cleaner_strength,
        exclude_flagged=bool(args.exclude_flagged),
        force_promote=bool(args.force_promote),
        checkpoint_root=args.out_dir,
    )
    payload: dict[str, Any] = {
        "writer_id": writer_id,
        "data_root": str(storage.root),
        "checkpoint_root": str(args.out_dir if args.out_dir is not None else storage.root),
        "sessions_with_usable_samples": len(sessions_used),
        **result,
    }
    if result.get("evaluation_mode") == "SINGLE_SESSION_ESTIMATE":
        payload["warning"] = "SINGLE_SESSION_ESTIMATE: Collect overlapping multi-session data for unbiased validation."
    if export_info is not None:
        payload["export"] = export_info

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "training_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _assert_headless_imports()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
