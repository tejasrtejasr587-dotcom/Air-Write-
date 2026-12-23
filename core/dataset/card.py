"""Compute dataset summary metrics strictly from recorded session data on disk."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from core.dataset.config import DatasetConfig
from core.dataset.schema import DATASET_SCHEMA_VERSION, DataOrigin, MAX_VALID_FPS
from core.dataset.storage import DatasetStorage


def _inc(mapping: dict[str, int], key: str, delta: int = 1) -> None:
    mapping[key] = mapping.get(key, 0) + delta


def compute_dataset_card(
    data_root: str | Path | None = None,
    *,
    config: DatasetConfig | None = None,
    include_synthetic: bool = True,
) -> dict[str, Any]:
    """Compute counts per class, writer, condition, block, duration, tracking-valid %, fps-flagged %."""
    storage = DatasetStorage(data_root=data_root, config=config)

    counts_by_class: dict[str, int] = {}
    counts_by_target: dict[str, int] = {}
    counts_by_writer: dict[str, dict[str, Any]] = {}
    counts_by_condition: dict[str, dict[str, int]] = {
        "trigger_type": {},
        "hand": {},
        "mirror_state": {},
        "pen_state_quality": {},
        "lighting_tag": {},
        "distance_tag": {},
        "speed_tag": {},
        "size_tag": {},
        "data_origin": {},
    }
    counts_by_block: list[dict[str, Any]] = []

    total_sessions = 0
    real_sessions = 0
    synthetic_sessions = 0
    total_samples = 0
    confirmed_samples = 0
    discarded_samples = 0
    fps_flagged_samples = 0
    total_frames = 0
    valid_frames = 0
    total_duration_s = 0.0
    sample_duration_s = 0.0
    all_valid_fps: list[float] = []
    fps_outliers_ignored = 0

    writers = storage.list_writers()
    for wid in writers:
        sessions_parent = storage.writers_dir / wid / "sessions"
        if not sessions_parent.is_dir():
            continue
        for sdir in sorted(sessions_parent.iterdir(), key=lambda p: p.name):
            if not sdir.is_dir() or not (sdir / "manifest.json").is_file():
                continue
            sess = storage.load_session(wid, sdir.name)
            meta = sess.metadata
            if not include_synthetic and meta.data_origin == DataOrigin.SYNTHETIC.value:
                continue

            total_sessions += 1
            is_syn = meta.data_origin == DataOrigin.SYNTHETIC.value
            if is_syn:
                synthetic_sessions += 1
            else:
                real_sessions += 1

            n_frames = sess.num_frames
            n_valid = int(np.count_nonzero(sess.tracking_valid))
            dur = float(sess.t[-1] - sess.t[0]) if n_frames >= 2 else 0.0
            total_frames += n_frames
            valid_frames += n_valid
            total_duration_s += dur

            fps_arr_s = np.asarray(sess.measured_fps, dtype=np.float64)
            valid_fps_mask = np.isfinite(fps_arr_s) & (fps_arr_s > 0.0) & (fps_arr_s <= MAX_VALID_FPS)
            valid_fps = fps_arr_s[valid_fps_mask]
            fps_outliers_ignored += int(fps_arr_s.size - valid_fps.size)
            if valid_fps.size > 0:
                all_valid_fps.extend(float(x) for x in valid_fps)

            wstats = counts_by_writer.setdefault(wid, {
                "sessions": 0,
                "real_sessions": 0,
                "synthetic_sessions": 0,
                "samples": 0,
                "confirmed_samples": 0,
                "discarded_samples": 0,
                "frames": 0,
                "valid_frames": 0,
                "fps_flagged_samples": 0,
                "duration_s": 0.0,
            })
            wstats["sessions"] += 1
            wstats["synthetic_sessions" if is_syn else "real_sessions"] += 1
            wstats["frames"] += n_frames
            wstats["valid_frames"] += n_valid
            wstats["duration_s"] += dur

            block_map = {b.block_id: b for b in meta.blocks}
            block_sample_counts: dict[int, int] = defaultdict(int)
            block_fps_flags: dict[int, int] = defaultdict(int)

            for sample in sess.samples:
                total_samples += 1
                wstats["samples"] += 1
                if sample.confirmed:
                    confirmed_samples += 1
                    wstats["confirmed_samples"] += 1
                if sample.discarded:
                    discarded_samples += 1
                    wstats["discarded_samples"] += 1
                if sample.fps_flag:
                    fps_flagged_samples += 1
                    wstats["fps_flagged_samples"] += 1
                    block_fps_flags[sample.block_id] += 1

                _inc(counts_by_class, sample.label_type)
                _inc(counts_by_target, sample.target_text)
                block_sample_counts[sample.block_id] += 1

                if sample.end_frame - sample.start_frame >= 2:
                    s_t = sess.t[sample.start_frame:sample.end_frame]
                    sample_duration_s += float(s_t[-1] - s_t[0])

                blk = block_map.get(sample.block_id)
                _inc(counts_by_condition["trigger_type"], meta.trigger_type)
                _inc(counts_by_condition["hand"], meta.hand)
                _inc(counts_by_condition["mirror_state"], str(bool(meta.mirror_state)).lower())
                _inc(counts_by_condition["pen_state_quality"], meta.pen_state_quality)
                _inc(counts_by_condition["lighting_tag"], blk.lighting_tag if blk else meta.lighting_tag)
                _inc(counts_by_condition["distance_tag"], blk.distance_tag if blk else meta.distance_tag)
                _inc(counts_by_condition["speed_tag"], blk.speed_tag if blk else "unspecified")
                _inc(counts_by_condition["size_tag"], blk.size_tag if blk else "unspecified")
                _inc(counts_by_condition["data_origin"], sample.data_origin)

            for blk in meta.blocks:
                bf0, bf1 = blk.start_frame, blk.end_frame
                b_frames = max(0, bf1 - bf0)
                b_valid = int(np.count_nonzero(sess.tracking_valid[bf0:bf1])) if b_frames > 0 else 0
                b_dur = float(sess.t[bf1 - 1] - sess.t[bf0]) if b_frames >= 2 else max(0.0, blk.end_t - blk.start_t)
                counts_by_block.append({
                    "writer_id": wid,
                    "session_id": meta.session_id,
                    "block_id": blk.block_id,
                    "speed_tag": blk.speed_tag,
                    "size_tag": blk.size_tag,
                    "distance_tag": blk.distance_tag,
                    "lighting_tag": blk.lighting_tag,
                    "samples": block_sample_counts.get(blk.block_id, 0),
                    "fps_flagged_samples": block_fps_flags.get(blk.block_id, 0),
                    "frames": b_frames,
                    "valid_frames": b_valid,
                    "tracking_valid_pct": round(100.0 * b_valid / b_frames, 4) if b_frames > 0 else None,
                    "duration_s": round(b_dur, 6),
                })

    for wstats in counts_by_writer.values():
        wf = wstats["frames"]
        ws = wstats["samples"]
        wstats["duration_s"] = round(wstats["duration_s"], 6)
        wstats["tracking_valid_pct"] = round(100.0 * wstats["valid_frames"] / wf, 4) if wf > 0 else None
        wstats["fps_flagged_pct"] = round(100.0 * wstats["fps_flagged_samples"] / ws, 4) if ws > 0 else None

    if all_valid_fps:
        fps_arr = np.asarray(all_valid_fps, dtype=np.float64)
        fps_summary = {
            "count": int(fps_arr.size),
            "min": round(float(np.min(fps_arr)), 3),
            "p5": round(float(np.percentile(fps_arr, 5)), 3),
            "median": round(float(np.median(fps_arr)), 3),
            "p95": round(float(np.percentile(fps_arr, 95)), 3),
            "max": round(float(np.max(fps_arr)), 3),
        }
    else:
        fps_summary = None

    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "data_root": str(storage.root),
        "total_writers": len(counts_by_writer),
        "total_sessions": total_sessions,
        "real_sessions": real_sessions,
        "synthetic_sessions": synthetic_sessions,
        "total_samples": total_samples,
        "confirmed_samples": confirmed_samples,
        "discarded_samples": discarded_samples,
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "tracking_valid_pct": round(100.0 * valid_frames / total_frames, 4) if total_frames > 0 else None,
        "fps_flagged_samples": fps_flagged_samples,
        "fps_flagged_pct": round(100.0 * fps_flagged_samples / total_samples, 4) if total_samples > 0 else None,
        "total_duration_s": round(total_duration_s, 6),
        "sample_duration_s": round(sample_duration_s, 6),
        "counts_by_class": counts_by_class,
        "counts_by_target": counts_by_target,
        "counts_by_writer": counts_by_writer,
        "counts_by_condition": counts_by_condition,
        "counts_by_block": counts_by_block,
        "measured_fps": fps_summary,
        "fps_outliers_ignored": fps_outliers_ignored,
    }


def format_dataset_card(card: dict[str, Any]) -> str:
    """Format a human-readable measured summary table from dataset card values."""
    tv = f"{card['tracking_valid_pct']:.2f}%" if card["tracking_valid_pct"] is not None else "NOT MEASURED"
    ff = f"{card['fps_flagged_pct']:.2f}%" if card["fps_flagged_pct"] is not None else "NOT MEASURED"
    lines = [
        f"AirWrite Dataset Card (schema_version={card['schema_version']})",
        f"Data root: {card['data_root']}",
        f"Writers: {card['total_writers']} | Sessions: {card['total_sessions']} "
        f"(real={card['real_sessions']}, SYNTHETIC={card['synthetic_sessions']})",
        f"Samples: {card['total_samples']} (confirmed={card['confirmed_samples']}, "
        f"discarded={card['discarded_samples']}, fps_flagged={card['fps_flagged_samples']} [{ff}])",
        f"Frames: {card['valid_frames']}/{card['total_frames']} valid ({tv}) | "
        f"Session duration: {card['total_duration_s']:.2f}s (sample active: {card['sample_duration_s']:.2f}s)",
        f"Counts by class: {card['counts_by_class']}",
        f"Counts by writer: {card['counts_by_writer']}",
        f"Counts by condition: {card['counts_by_condition']}",
        f"Blocks recorded: {len(card['counts_by_block'])}",
        f"Measured FPS: {card['measured_fps'] if card['measured_fps'] is not None else 'NOT MEASURED'} "
        f"(outliers_ignored={card.get('fps_outliers_ignored', 0)})",
    ]
    return "\n".join(lines)
