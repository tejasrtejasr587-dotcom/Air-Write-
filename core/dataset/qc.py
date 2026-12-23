"""Automatic QC flags, replay viewer trajectories, label revisions, and dashboard metrics."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from airwrite.config import Config
from core.dataset.card import compute_dataset_card
from core.dataset.config import DatasetConfig
from core.dataset.prompts import build_character_coverage
from core.dataset.replay import config_from_session, replay_filtered
from core.dataset.schema import (
    DATASET_SCHEMA_VERSION,
    DatasetSample,
    DatasetSession,
    MAX_VALID_FPS,
    MIN_FRAME_DT_S,
    PenStateLabel,
)
from core.dataset.storage import DatasetStorage
from core.dataset.wordlist import COMMON_ENGLISH_BIGRAMS

FINGER_LANDMARK_MAP: dict[str, int] = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "little": 20,
}

# All numeric QC bounds below are UNVALIDATED defaults pending real dataset calibration.
QC_UNVALIDATED_FIELDS: tuple[str, ...] = (
    "max_gap_ms",
    "min_stroke_duration_s",
    "max_sample_duration_s",
    "min_ink_frames",
    "min_path_len_px",
    "max_path_len_px",
    "duplicate_max_diff_px",
    "min_speed_px_s",
    "max_speed_px_s",
    "min_bbox_diag_px",
    "max_bbox_diag_px",
    "outlier_mad_z",
)


@dataclass(frozen=True)
class QCConfig:
    """Automatic QC thresholds (all heuristic bounds are UNVALIDATED)."""

    max_gap_ms: float = 250.0  # UNVALIDATED
    min_stroke_duration_s: float = 0.08  # UNVALIDATED
    max_sample_duration_s: float = 25.0  # UNVALIDATED
    min_ink_frames: int = 3  # UNVALIDATED
    min_path_len_px: float = 8.0  # UNVALIDATED
    max_path_len_px: float = 12000.0  # UNVALIDATED
    duplicate_max_diff_px: float = 1.5  # UNVALIDATED
    min_speed_px_s: float = 5.0  # UNVALIDATED
    max_speed_px_s: float = 4500.0  # UNVALIDATED
    min_bbox_diag_px: float = 4.0  # UNVALIDATED
    max_bbox_diag_px: float = 1100.0  # UNVALIDATED
    outlier_mad_z: float = 4.0  # UNVALIDATED


def effective_target_text(sample: DatasetSample) -> str:
    """Return latest non-discarded revised label if edited, preserving original target_text."""
    revs = sample.label_revisions or []
    for rev in reversed(revs):
        new_txt = rev.get("new_text")
        if isinstance(new_txt, str) and new_txt != "":
            return new_txt
    return sample.target_text


def _longest_invalid_gap_ms(t_slice: np.ndarray, valid_slice: np.ndarray) -> tuple[float, float]:
    """Return (longest_invalid_gap_ms, max_frame_dt_ms)."""
    n = int(t_slice.shape[0])
    if n == 0:
        return 0.0, 0.0
    max_dt_ms = float(np.max(np.diff(t_slice)) * 1000.0) if n >= 2 else 0.0
    longest_gap = 0.0
    gap_start: float | None = None
    for i in range(n):
        if not bool(valid_slice[i]) and gap_start is None:
            gap_start = float(t_slice[i - 1] if i > 0 else t_slice[i])
        elif bool(valid_slice[i]) and gap_start is not None:
            longest_gap = max(longest_gap, (float(t_slice[i]) - gap_start) * 1000.0)
            gap_start = None
    if gap_start is not None:
        longest_gap = max(longest_gap, (float(t_slice[-1]) - gap_start) * 1000.0)
    return longest_gap, max_dt_ms


def _sample_kinematics_summary(
    session: DatasetSession,
    sample: DatasetSample,
    config: Config,
) -> dict[str, Any]:
    s0, s1 = sample.start_frame, sample.end_frame
    replay = replay_filtered(session, config)
    t_sl = session.t[s0:s1]
    val_sl = session.tracking_valid[s0:s1]
    fps_sl = session.measured_fps[s0:s1]
    pen_sl = session.pen_state[s0:s1]
    xy_sl = replay.filtered_xy[s0:s1]

    n = s1 - s0
    duration_s = float(t_sl[-1] - t_sl[0]) if n >= 2 else 0.0
    ink_pos = np.flatnonzero(pen_sl == PenStateLabel.INK.value)
    if ink_pos.size > 0:
        a0, a1 = int(ink_pos[0]), int(ink_pos[-1]) + 1
        active_val = val_sl[a0:a1]
        active_t = t_sl[a0:a1]
    else:
        active_val = val_sl
        active_t = t_sl
    valid_count = int(np.count_nonzero(active_val))
    vis_pct = (100.0 * valid_count / len(active_val)) if len(active_val) > 0 else 0.0
    longest_gap_ms, max_dt_ms = _longest_invalid_gap_ms(active_t, active_val)

    if n >= 2 and duration_s >= MIN_FRAME_DT_S:
        eff_fps = float(min(MAX_VALID_FPS, (n - 1) / duration_s))
    else:
        pos_fps = fps_sl[np.isfinite(fps_sl) & (fps_sl > 0.0) & (fps_sl <= MAX_VALID_FPS)]
        eff_fps = float(np.median(pos_fps)) if pos_fps.size > 0 else 0.0

    ink_mask = val_sl & (pen_sl == PenStateLabel.INK.value) & np.isfinite(xy_sl[:, 0]) & np.isfinite(xy_sl[:, 1])
    ink_pts = xy_sl[ink_mask]
    ink_t = t_sl[ink_mask]
    ink_frames = int(ink_pts.shape[0])

    path_len_px = 0.0
    mean_speed_px_s = 0.0
    ink_duration_s = float(ink_t[-1] - ink_t[0]) if ink_frames >= 2 else 0.0
    bbox_diag_px = 0.0
    sig_pts = None

    if ink_frames >= 2:
        diffs = np.diff(ink_pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        path_len_px = float(np.sum(seg_lens))
        if ink_duration_s > 0:
            mean_speed_px_s = float(path_len_px / ink_duration_s)
    if ink_frames >= 1:
        mn = np.min(ink_pts, axis=0)
        mx = np.max(ink_pts, axis=0)
        bbox_diag_px = float(np.hypot(mx[0] - mn[0], mx[1] - mn[1]))
        # Uniform 16-point index signature for fast structural duplicate comparison
        idx = np.linspace(0, ink_frames - 1, num=16).astype(int)
        sig_pts = ink_pts[idx].astype(np.float64)

    return {
        "n_frames": n,
        "valid_frames": valid_count,
        "visible_hand_pct": round(vis_pct, 2),
        "longest_gap_ms": round(longest_gap_ms, 2),
        "max_dt_ms": round(max_dt_ms, 2),
        "duration_s": round(duration_s, 4),
        "ink_duration_s": round(ink_duration_s, 4),
        "ink_frames": ink_frames,
        "effective_fps": round(eff_fps, 2),
        "path_len_px": round(path_len_px, 2),
        "mean_speed_px_s": round(mean_speed_px_s, 2),
        "bbox_diag_px": round(bbox_diag_px, 2),
        "sig_pts": sig_pts,
    }


def _extract_sample_strokes(xy: np.ndarray, valid: np.ndarray, pen_state: np.ndarray) -> list[list[tuple[float, float]]]:
    strokes: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for i in range(xy.shape[0]):
        if bool(valid[i]) and pen_state[i] == PenStateLabel.INK.value and np.isfinite(xy[i]).all():
            cur.append((float(xy[i, 0]), float(xy[i, 1])))
        elif cur:
            strokes.append(cur)
            cur = []
    if cur:
        strokes.append(cur)
    return strokes


def _try_recognize_sample(
    strokes: list[list[tuple[float, float]]],
    recognizer: Callable[[list[list[tuple[float, float]]]], str | None] | None,
) -> tuple[str | None, str]:
    if recognizer is None:
        return None, "unavailable"
    try:
        res = recognizer(strokes)
        if res is None:
            return None, "no_result"
        return str(res), "ok"
    except Exception as exc:
        return None, f"error:{exc}"


def audit_session_qc(
    session: DatasetSession,
    *,
    dataset_config: DatasetConfig | None = None,
    qc_config: QCConfig | None = None,
    recognizer: Callable[[list[list[tuple[float, float]]]], str | None] | None = None,
    peer_summaries: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute automatic QC flags for every sample in one session (never mutates labels)."""
    dcfg = dataset_config or DatasetConfig()
    qcfg = qc_config or QCConfig()
    acfg = config_from_session(session)
    replay = replay_filtered(session, acfg)

    summaries: list[dict[str, Any]] = []
    for smp in session.samples:
        summ = _sample_kinematics_summary(session, smp, acfg)
        summ["sample"] = smp
        summ["session_id"] = session.metadata.session_id
        summ["writer_id"] = session.metadata.writer_id
        summaries.append(summ)

    all_for_stats = peer_summaries if peer_summaries is not None else summaries

    def _stats_for_label(lt: str):
        subset = [s for s in all_for_stats if s.get("sample") and s["sample"].label_type == lt]
        pool = subset if len(subset) >= 4 else all_for_stats
        spds = [s["mean_speed_px_s"] for s in pool if s["mean_speed_px_s"] > 0]
        diags = [s["bbox_diag_px"] for s in pool if s["bbox_diag_px"] > 0]
        sm = float(np.median(spds)) if len(spds) >= 4 else None
        smad = float(np.median(np.abs(np.asarray(spds) - sm))) if sm is not None else None
        dm = float(np.median(diags)) if len(diags) >= 4 else None
        dmad = float(np.median(np.abs(np.asarray(diags) - dm))) if dm is not None else None
        return sm, smad, dm, dmad

    results: list[dict[str, Any]] = []
    for idx, summ in enumerate(summaries):
        smp: DatasetSample = summ["sample"]
        speed_med, speed_mad, diag_med, diag_mad = _stats_for_label(smp.label_type)
        flags: list[dict[str, Any]] = []

        # 1. Tracking loss / frame gap
        if (
            smp.visibility_flag
            or summ["visible_hand_pct"] < dcfg.min_visible_hand_pct
            or summ["longest_gap_ms"] >= qcfg.max_gap_ms
            or summ["max_dt_ms"] > acfg.stale_ms
        ):
            flags.append({
                "code": "TRACKING_LOSS",
                "detail": (
                    f"visible={summ['visible_hand_pct']}%, max_gap={summ['longest_gap_ms']}ms, "
                    f"max_dt={summ['max_dt_ms']}ms"
                ),
            })

        # 2. Low FPS
        if smp.fps_flag or (0 < summ["effective_fps"] < dcfg.min_fps_gate):
            flags.append({
                "code": "LOW_FPS",
                "detail": f"effective_fps={summ['effective_fps']} < {dcfg.min_fps_gate}",
            })

        # 3. Too short or too long stroke
        is_dot_punct = smp.label_type == "PUNCT" and smp.target_text in (".", ",", ":", ";", "!", "?")
        if (
            summ["ink_frames"] < qcfg.min_ink_frames
            or summ["ink_duration_s"] < qcfg.min_stroke_duration_s
            or (not is_dot_punct and summ["path_len_px"] < qcfg.min_path_len_px)
        ):
            flags.append({
                "code": "TOO_SHORT_STROKE",
                "detail": (
                    f"ink_frames={summ['ink_frames']}, dur={summ['ink_duration_s']}s, "
                    f"path_len={summ['path_len_px']}px"
                ),
            })
        if summ["duration_s"] > qcfg.max_sample_duration_s or summ["path_len_px"] > qcfg.max_path_len_px:
            flags.append({
                "code": "TOO_LONG_STROKE",
                "detail": f"dur={summ['duration_s']}s, path_len={summ['path_len_px']}px",
            })

        # 4. Duplicate check against earlier/peer samples
        sig = summ["sig_pts"]
        if sig is not None:
            for other in all_for_stats:
                osmp = other.get("sample")
                if other is summ or osmp is None:
                    continue
                if other.get("session_id") == session.metadata.session_id and osmp.sample_id == smp.sample_id:
                    continue
                osig = other.get("sig_pts")
                if osig is not None and osig.shape == sig.shape:
                    diff = float(np.max(np.abs(sig - osig)))
                    if diff <= qcfg.duplicate_max_diff_px:
                        flags.append({
                            "code": "DUPLICATE_SAMPLE",
                            "detail": (
                                f"Matches {other.get('sample').sample_id} in {other.get('session_id')} "
                                f"(max_diff={diff:.2f}px)"
                            ),
                        })
                        break

        # 5. Outlier speed & size
        spd = summ["mean_speed_px_s"]
        is_speed_outlier = False
        if summ["ink_frames"] >= 2:
            if spd < qcfg.min_speed_px_s or spd > qcfg.max_speed_px_s:
                is_speed_outlier = True
            elif speed_med is not None and speed_mad is not None and speed_mad > 0:
                if abs(spd - speed_med) / (1.4826 * speed_mad) > qcfg.outlier_mad_z:
                    is_speed_outlier = True
        if is_speed_outlier:
            flags.append({"code": "OUTLIER_SPEED", "detail": f"mean_speed={spd} px/s"})

        diag = summ["bbox_diag_px"]
        is_size_outlier = False
        if summ["ink_frames"] >= 1 and not is_dot_punct:
            if diag < qcfg.min_bbox_diag_px or diag > qcfg.max_bbox_diag_px:
                is_size_outlier = True
            elif diag_med is not None and diag_mad is not None and diag_mad > 0:
                if abs(diag - diag_med) / (1.4826 * diag_mad) > qcfg.outlier_mad_z:
                    is_size_outlier = True
        if is_size_outlier:
            flags.append({"code": "OUTLIER_SIZE", "detail": f"bbox_diag={diag} px"})

        # 6. Recognizer text mismatch (flag ONLY; never overwrite label)
        s0, s1 = smp.start_frame, smp.end_frame
        strokes = _extract_sample_strokes(
            replay.filtered_xy[s0:s1],
            session.tracking_valid[s0:s1],
            session.pen_state[s0:s1],
        )
        rec_text, rec_status = _try_recognize_sample(strokes, recognizer)
        exp_text = effective_target_text(smp)
        if rec_status == "ok" and rec_text is not None:
            if rec_text.strip().casefold() != exp_text.strip().casefold() and smp.label_type in ("LETTER", "WORD", "DIGIT"):
                flags.append({
                    "code": "RECOGNIZER_TEXT_MISMATCH",
                    "detail": f"recognizer='{rec_text}' vs label='{exp_text}'",
                    "recognized_text": rec_text,
                    "expected_text": exp_text,
                })

        results.append({
            "writer_id": session.metadata.writer_id,
            "session_id": session.metadata.session_id,
            "sample_id": smp.sample_id,
            "original_text": smp.target_text,
            "effective_text": exp_text,
            "label_type": smp.label_type,
            "confirmed": smp.confirmed,
            "discarded": smp.discarded,
            "revisions_count": len(smp.label_revisions),
            "metrics": {k: v for k, v in summ.items() if k not in ("sig_pts", "sample")},
            "flags": flags,
            "flagged": bool(flags),
            "recognizer_status": rec_status,
        })

    return results


def build_replay_payload(
    session: DatasetSession,
    sample_id: str,
    *,
    finger: str = "index",
    qc_config: QCConfig | None = None,
    recognizer: Callable[[list[list[tuple[float, float]]]], str | None] | None = None,
) -> dict[str, Any]:
    """Build full replay-viewer frame payload for a sample with selectable fingertip."""
    clean_finger = str(finger).strip().lower()
    if clean_finger not in FINGER_LANDMARK_MAP:
        raise ValueError(f"Unknown finger {finger!r}; choose from {sorted(FINGER_LANDMARK_MAP)}")
    tip_idx = FINGER_LANDMARK_MAP[clean_finger]

    smp = next((s for s in session.samples if s.sample_id == sample_id), None)
    if smp is None:
        raise KeyError(f"Sample {sample_id!r} not found in session {session.metadata.session_id!r}")

    acfg = config_from_session(session)
    replay = replay_filtered(session, acfg, landmark_index=tip_idx)
    qc_list = audit_session_qc(session, qc_config=qc_config, recognizer=recognizer)
    qc_item = next((q for q in qc_list if q["sample_id"] == sample_id), {"flags": []})

    s0, s1 = smp.start_frame, smp.end_frame
    frames: list[dict[str, Any]] = []
    t0 = float(session.t[s0]) if s1 > s0 else 0.0
    for i in range(s0, s1):
        valid = bool(session.tracking_valid[i])
        rxy = session.landmarks_raw[i, tip_idx, :2]
        fxy = replay.filtered_xy[i]
        frames.append({
            "frame_idx": i,
            "rel_idx": i - s0,
            "t": float(session.t[i]),
            "rel_t": round(float(session.t[i]) - t0, 4),
            "valid": valid,
            "reason": str(session.invalid_reason[i]),
            "pen_state": str(session.pen_state[i]),
            "trigger_signal": float(session.trigger_signal[i]) if math.isfinite(float(session.trigger_signal[i])) else None,
            "raw_xy": [round(float(rxy[0]), 5), round(float(rxy[1]), 5)] if np.isfinite(rxy).all() else None,
            "filtered_xy": [round(float(fxy[0]), 2), round(float(fxy[1]), 2)] if np.isfinite(fxy).all() else None,
        })

    return {
        "writer_id": session.metadata.writer_id,
        "session_id": session.metadata.session_id,
        "sample_id": smp.sample_id,
        "finger": clean_finger,
        "landmark_index": tip_idx,
        "canvas_width": acfg.canvas_width,
        "canvas_height": acfg.canvas_height,
        "label_type": smp.label_type,
        "original_text": smp.target_text,
        "effective_text": effective_target_text(smp),
        "confirmed": smp.confirmed,
        "discarded": smp.discarded,
        "letter_boundaries": smp.letter_boundaries,
        "label_revisions": list(smp.label_revisions),
        "flags": qc_item["flags"],
        "num_frames": len(frames),
        "frames": frames,
    }


def compute_dataset_dashboard(
    data_root: str | Path | None = None,
    *,
    config: DatasetConfig | None = None,
    qc_config: QCConfig | None = None,
    include_synthetic: bool = True,
    recognizer: Callable[[list[list[tuple[float, float]]]], str | None] | None = None,
) -> dict[str, Any]:
    """Compute counts, letter/bigram coverage heatmap, QC flag rates, and data-quality metrics."""
    dcfg = config or DatasetConfig()
    card = compute_dataset_card(data_root=data_root, config=dcfg, include_synthetic=include_synthetic)
    storage = DatasetStorage(data_root=data_root, config=dcfg)

    sessions: list[DatasetSession] = []
    all_summaries: list[dict[str, Any]] = []
    for wid in storage.list_writers():
        sparent = storage.writers_dir / wid / "sessions"
        if not sparent.is_dir():
            continue
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            if not sdir.is_dir() or not (sdir / "manifest.json").is_file():
                continue
            sess = storage.load_session(wid, sdir.name)
            if not include_synthetic and sess.metadata.data_origin == "SYNTHETIC":
                continue
            sessions.append(sess)
            acfg = config_from_session(sess)
            for smp in sess.samples:
                summ = _sample_kinematics_summary(sess, smp, acfg)
                summ["sample"] = smp
                summ["session_id"] = sess.metadata.session_id
                summ["writer_id"] = sess.metadata.writer_id
                all_summaries.append(summ)

    counts_by_session: dict[str, dict[str, Any]] = {}
    counts_by_target: Counter[str] = Counter()
    letters_isolated = {chr(c): 0 for c in range(ord("a"), ord("z") + 1)}
    letters_in_text = {chr(c): 0 for c in range(ord("a"), ord("z") + 1)}
    bigram_counts: Counter[str] = Counter()
    flag_breakdown: Counter[str] = Counter()
    qc_reports: list[dict[str, Any]] = []
    vis_flagged_samples = 0
    qc_flagged_samples = 0

    for sess in sessions:
        sid = sess.metadata.session_id
        audits = audit_session_qc(
            sess,
            dataset_config=dcfg,
            qc_config=qc_config,
            recognizer=recognizer,
            peer_summaries=all_summaries,
        )
        n_f = sess.num_frames
        v_f = int(np.count_nonzero(sess.tracking_valid))
        dur = float(sess.t[-1] - sess.t[0]) if n_f >= 2 else 0.0
        pos_fps = sess.measured_fps[
            np.isfinite(sess.measured_fps) & (sess.measured_fps > 0.0) & (sess.measured_fps <= MAX_VALID_FPS)
        ]
        med_fps = round(float(np.median(pos_fps)), 2) if pos_fps.size > 0 else None

        s_flagged = sum(1 for a in audits if a["flagged"])
        counts_by_session[sid] = {
            "writer_id": sess.metadata.writer_id,
            "protocol_id": sess.metadata.protocol_id,
            "data_origin": sess.metadata.data_origin,
            "samples": len(sess.samples),
            "confirmed_samples": sum(1 for s in sess.samples if s.confirmed),
            "discarded_samples": sum(1 for s in sess.samples if s.discarded),
            "flagged_samples": s_flagged,
            "frames": n_f,
            "valid_frames": v_f,
            "tracking_valid_pct": round(100.0 * v_f / n_f, 4) if n_f > 0 else None,
            "duration_s": round(dur, 6),
            "measured_fps_median": med_fps,
        }

        for smp, audit in zip(sess.samples, audits):
            qc_reports.append(audit)
            if smp.visibility_flag:
                vis_flagged_samples += 1
            if audit["flagged"]:
                qc_flagged_samples += 1
            for fl in audit["flags"]:
                flag_breakdown[fl["code"]] += 1

            if smp.discarded:
                continue
            eff = effective_target_text(smp)
            if eff:
                counts_by_target[eff] += 1
            if smp.label_type == "LETTER" and len(eff) == 1 and eff.lower() in letters_isolated:
                if eff.islower():
                    letters_isolated[eff] += 1
            clean = "".join(ch for ch in eff.lower() if "a" <= ch <= "z")
            for ch in clean:
                letters_in_text[ch] += 1
            if len(clean) >= 2:
                for a, b in zip(clean, clean[1:]):
                    bigram_counts[a + b] += 1

    total_smp = card["total_samples"]
    common_heatmap = {bg: bigram_counts.get(bg, 0) for bg in COMMON_ENGLISH_BIGRAMS}

    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "data_root": card["data_root"],
        "totals": {
            "writers": card["total_writers"],
            "sessions": card["total_sessions"],
            "real_sessions": card["real_sessions"],
            "synthetic_sessions": card["synthetic_sessions"],
            "samples": total_smp,
            "confirmed_samples": card["confirmed_samples"],
            "discarded_samples": card["discarded_samples"],
            "frames": card["total_frames"],
            "valid_frames": card["valid_frames"],
            "duration_s": card["total_duration_s"],
        },
        "counts_by_class": card["counts_by_class"],
        "counts_by_writer": card["counts_by_writer"],
        "counts_by_session": counts_by_session,
        "counts_by_target": dict(counts_by_target),
        "coverage_summary": build_character_coverage(dict(counts_by_target)),
        "counts_by_condition": card["counts_by_condition"],
        "coverage_heatmap": {
            "letters_isolated": letters_isolated,
            "letters_in_text": letters_in_text,
            "common_bigrams": common_heatmap,
            "all_bigrams": dict(sorted(bigram_counts.items())),
        },
        "data_quality": {
            "tracking_valid_pct": card["tracking_valid_pct"],
            "fps_flagged_pct": card["fps_flagged_pct"],
            "visibility_flagged_pct": (
                round(100.0 * vis_flagged_samples / total_smp, 4) if total_smp > 0 else None
            ),
            "qc_flagged_pct": (
                round(100.0 * qc_flagged_samples / total_smp, 4) if total_smp > 0 else None
            ),
            "confirmed_pct": (
                round(100.0 * card["confirmed_samples"] / total_smp, 4) if total_smp > 0 else None
            ),
            "discarded_pct": (
                round(100.0 * card["discarded_samples"] / total_smp, 4) if total_smp > 0 else None
            ),
            "flag_breakdown": dict(sorted(flag_breakdown.items())),
        },
        "sample_qc": qc_reports,
    }
