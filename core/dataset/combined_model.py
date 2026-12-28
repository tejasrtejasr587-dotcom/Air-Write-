"""Dual-stream letter-by-letter predictor: Hand Kinematics (DTW) + Whiteboard Ink Geometry.

Combines:
- Branch A (Hand Movement Kinematics): causal 7D sequence [x, y, cos(theta), sin(theta),
  norm_speed, palm_scale_delta, active_finger_flexion] matched via Sakoe-Chiba banded DTW
  (gracefully degrades in CAP_ONLY frames when skeleton landmarks are absent).
- Branch B (Whiteboard Ink Geometry): 4x4x4 spatial-directional orientation histogram +
  4x4 soft occupancy grid over cleaned_strokes (order-invariant across multi-stroke letters).
- Honest validation gate: cross-session split when >=2 overlapping sessions exist, else
  explicit SINGLE_SESSION_ESTIMATE, before-vs-after accuracy, versioned checkpoints, and
  1-click rollback. Returns NOT_ENOUGH_DATA when classes/samples are insufficient.

All numeric fusion weights and scaling constants are UNVALIDATED defaults.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from core.dataset.qc import FINGER_LANDMARK_MAP, effective_target_text
from core.dataset.schema import DatasetSample, DatasetSession, PenStateLabel, validate_safe_id
from core.dataset.storage import DatasetStorage
from core.dataset.stroke_cleaner import StrokeCleanerConfig, clean_strokes
from core.recognition.allographs import (
    LookalikeFamilyRouter,
    cluster_allographs,
    extract_kinematic_dna,
    extract_topology_fingerprint,
    find_bucket_for_pair,
)

KIN_RESAMPLE_LEN = 24  # UNVALIDATED
DTW_BAND_RADIUS = 4  # UNVALIDATED Sakoe-Chiba window half-width
DEFAULT_FUSION_ALPHA = 0.55  # UNVALIDATED default weight on kinematic branch


@dataclass(frozen=True)
class ModelSampleFeatures:
    """Extracted dual-stream features for one labeled attempt."""

    sample_id: str
    session_id: str
    target_text: str
    attempt_index: int
    fps_flag: bool
    visibility_flag: bool
    kinematic_seq: list[list[float]]  # (K, 7) or empty if no tracking frames
    ink_vec: list[float]  # (80,) L2-normalized spatial-directional + occupancy or empty


def _resample_points_and_scalars(
    pts: np.ndarray,
    scales: np.ndarray,
    flex: np.ndarray,
    target_len: int = KIN_RESAMPLE_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(pts.shape[0])
    if n == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    if n == 1:
        return (
            np.repeat(pts[:1], target_len, axis=0),
            np.repeat(scales[:1], target_len),
            np.repeat(flex[:1], target_len),
        )
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if total <= 1e-8:
        t_src = np.linspace(0.0, 1.0, n)
    else:
        t_src = cum / total
    t_dst = np.linspace(0.0, 1.0, target_len)
    rx = np.interp(t_dst, t_src, pts[:, 0])
    ry = np.interp(t_dst, t_src, pts[:, 1])
    rs = np.interp(t_dst, t_src, scales)
    rf = np.interp(t_dst, t_src, flex)
    return np.stack([rx, ry], axis=1), rs, rf


def extract_kinematic_sequence(
    landmarks: np.ndarray | None,
    tracking_valid: np.ndarray | None,
    pen_state: np.ndarray | None,
    cap_xy: np.ndarray | None = None,
    *,
    finger: str = "index",
    target_len: int = KIN_RESAMPLE_LEN,
) -> list[list[float]]:
    """Extract normalized 7D causal kinematic sequence from landmark/cap frame slices."""
    tip_idx = FINGER_LANDMARK_MAP.get(finger, 8)
    n = len(tracking_valid) if tracking_valid is not None else (len(landmarks) if landmarks is not None else 0)
    if n == 0:
        return []

    pts_list: list[list[float]] = []
    scale_list: list[float] = []
    flex_list: list[float] = []

    def _collect(require_ink: bool) -> None:
        pts_list.clear()
        scale_list.clear()
        flex_list.clear()
        for i in range(n):
            if tracking_valid is not None and not bool(tracking_valid[i]):
                continue
            if require_ink and pen_state is not None and str(pen_state[i]) != PenStateLabel.INK.value:
                continue
            px, py = math.nan, math.nan
            palm = 0.20
            flex = 0.0
            if landmarks is not None and i < len(landmarks):
                tip = landmarks[i, tip_idx, :2]
                if np.isfinite(tip).all():
                    px, py = float(tip[0]), float(tip[1])
                wrist = landmarks[i, 0, :2]
                mid_mcp = landmarks[i, 9, :2]
                if np.isfinite(wrist).all() and np.isfinite(mid_mcp).all():
                    p_dist = float(np.linalg.norm(mid_mcp - wrist))
                    if p_dist > 1e-5:
                        palm = p_dist
                        if np.isfinite(px) and np.isfinite(py):
                            flex = float(math.hypot(px - float(wrist[0]), py - float(wrist[1])) / palm)
            if (not math.isfinite(px) or not math.isfinite(py)) and cap_xy is not None and i < len(cap_xy):
                cxy = cap_xy[i]
                if np.isfinite(cxy).all():
                    px, py = float(cxy[0]), float(cxy[1])
            if math.isfinite(px) and math.isfinite(py):
                pts_list.append([px, py])
                scale_list.append(palm)
                flex_list.append(flex)

    _collect(require_ink=True)
    if len(pts_list) < 2:
        _collect(require_ink=False)
    if not pts_list:
        return []

    pts = np.asarray(pts_list, dtype=np.float64)
    scales = np.asarray(scale_list, dtype=np.float64)
    flex_arr = np.asarray(flex_list, dtype=np.float64)

    r_pts, r_scales, r_flex = _resample_points_and_scalars(pts, scales, flex_arr, target_len=target_len)
    mean_xy = np.mean(r_pts, axis=0)
    centered = r_pts - mean_xy
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    norm_xy = centered / max(rms, 1e-4)

    # Causal direction/speed along sequence
    diffs = np.zeros_like(norm_xy)
    diffs[1:] = norm_xy[1:] - norm_xy[:-1]
    if target_len > 1:
        diffs[0] = diffs[1]
    speeds = np.linalg.norm(diffs, axis=1)
    cos_t = np.where(speeds > 1e-6, diffs[:, 0] / np.maximum(speeds, 1e-6), 0.0)
    sin_t = np.where(speeds > 1e-6, diffs[:, 1] / np.maximum(speeds, 1e-6), 0.0)
    mean_sp = float(np.mean(speeds)) if np.mean(speeds) > 1e-6 else 1.0
    norm_sp = speeds / mean_sp

    palm_base = float(r_scales[0]) if r_scales[0] > 1e-6 else 0.20
    palm_delta = (r_scales - palm_base) / palm_base
    flex_centered = r_flex - float(np.mean(r_flex))

    feat = np.stack(
        [norm_xy[:, 0], norm_xy[:, 1], cos_t, sin_t, norm_sp, palm_delta, flex_centered],
        axis=1,
    )
    return [[round(float(v), 4) for v in row] for row in feat]


def extract_ink_features(strokes: list[Any] | None) -> list[float]:
    """Extract L2-normalized 80D multi-stroke geometry vector (4x4x4 orientations + 4x4 density)."""
    clean_sts: list[np.ndarray] = []
    for st in strokes or []:
        pts_raw = st.get("display_points") or st.get("raw_points") if isinstance(st, dict) else st
        if not pts_raw:
            continue
        arr = np.asarray([[float(p[0]), float(p[1])] for p in pts_raw if len(p) >= 2], dtype=np.float64)
        if arr.size > 0 and np.isfinite(arr).all():
            clean_sts.append(arr)
    if not clean_sts:
        return []

    all_pts = np.concatenate(clean_sts, axis=0)
    mins = np.min(all_pts, axis=0)
    maxs = np.max(all_pts, axis=0)
    span = float(max(maxs[0] - mins[0], maxs[1] - mins[1]))
    center = 0.5 * (mins + maxs)

    hist_dir = np.zeros((4, 4, 4), dtype=np.float64)
    occ = np.zeros((4, 4), dtype=np.float64)

    if span <= 1e-5:
        # Single-point dot ('.', isolated blip): center peak + isotropic orientation
        occ[1:3, 1:3] = 0.25
        hist_dir[1:3, 1:3, :] = 0.0625
    else:
        scale = span * 1.05
        for st in clean_sts:
            norm_st = np.clip((st - center) / scale + 0.5, 0.0, 0.9999)
            for p in norm_st:
                gx = min(3, int(p[0] * 4.0))
                gy = min(3, int(p[1] * 4.0))
                occ[gy, gx] += 1.0
            for k in range(len(norm_st) - 1):
                p0, p1 = norm_st[k], norm_st[k + 1]
                dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
                seg_l = math.hypot(dx, dy)
                if seg_l <= 1e-6:
                    continue
                mx = 0.5 * (p0[0] + p1[0])
                my = 0.5 * (p0[1] + p1[1])
                gx = min(3, int(mx * 4.0))
                gy = min(3, int(my * 4.0))
                ang = (math.degrees(math.atan2(dy, dx)) + 180.0) % 180.0
                ebin = int(round(ang / 45.0)) % 4
                hist_dir[gy, gx, ebin] += seg_l

    vec = np.concatenate([hist_dir.reshape(-1) * 1.4, occ.reshape(-1) * 0.8])
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return [round(float(x), 5) for x in vec]


def banded_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray, *, radius: int = DTW_BAND_RADIUS) -> float:
    """Fast Sakoe-Chiba banded DTW per-step Euclidean cost between two (K, D) sequences."""
    n = int(seq_a.shape[0])
    m = int(seq_b.shape[0])
    if n == 0 or m == 0:
        return math.inf
    # Weighted feature importance: emphasize spatial & direction (cos, sin) over palm scale delta
    weights = np.array([1.0, 1.0, 1.35, 1.35, 0.45, 0.25, 0.35], dtype=np.float64)[: seq_a.shape[1]]
    a = seq_a * weights
    b = seq_b * weights
    # Vectorized cost matrix
    diff = a[:, None, :] - b[None, :, :]
    cost_mat = np.sqrt(np.sum(diff * diff, axis=2))

    band = max(radius, abs(n - m))
    dp = np.full((n + 1, m + 1), math.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        row_cost = cost_mat[i - 1]
        for j in range(j_start, j_end + 1):
            dp[i, j] = row_cost[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(n, m))


def _feature_from_session_sample(
    session: DatasetSession,
    sample: DatasetSample,
    *,
    cleaner_strength: str = "balanced",
) -> ModelSampleFeatures:
    s0, s1 = sample.start_frame, min(sample.end_frame, session.num_frames)
    lm_slice = session.landmarks_raw[s0:s1]
    val_slice = session.tracking_valid[s0:s1]
    pen_slice = session.pen_state[s0:s1]
    cap_slice = session.cap_xy[s0:s1] if session.cap_xy is not None else None

    kin_seq = extract_kinematic_sequence(
        lm_slice,
        val_slice,
        pen_slice,
        cap_slice,
        finger=getattr(sample, "finger", "index") or "index",
    )

    if sample.cleaned_strokes:
        ink_strokes = sample.cleaned_strokes
    elif sample.raw_strokes:
        ink_strokes = clean_strokes(
            sample.raw_strokes,
            config=StrokeCleanerConfig(strength=cleaner_strength),
        )["cleaned_strokes"]
    elif sample.strokes_2d:
        raw_from_2d = [s.get("display_points") or s.get("raw_points") or [] for s in sample.strokes_2d]
        ink_strokes = clean_strokes(
            raw_from_2d,
            config=StrokeCleanerConfig(strength=cleaner_strength),
        )["cleaned_strokes"]
    else:
        # Derive 2D ink directly from kinematic XY trace in landmarks/cap
        ink_strokes = []
        tip_idx = FINGER_LANDMARK_MAP.get(getattr(sample, "finger", "index") or "index", 8)
        cur: list[list[float]] = []
        for idx in range(s0, s1):
            is_ink = bool(session.tracking_valid[idx]) and str(session.pen_state[idx]) == PenStateLabel.INK.value
            if is_ink:
                pt = session.landmarks_raw[idx, tip_idx, :2]
                if np.isfinite(pt).all():
                    cur.append([float(pt[0]), float(pt[1])])
                elif session.cap_xy is not None and np.isfinite(session.cap_xy[idx]).all():
                    cur.append([float(session.cap_xy[idx, 0]), float(session.cap_xy[idx, 1])])
            elif cur:
                ink_strokes.append(cur)
                cur = []
        if cur:
            ink_strokes.append(cur)

    ink_vec = extract_ink_features(ink_strokes)
    eff_label = effective_target_text(sample)
    return ModelSampleFeatures(
        sample_id=sample.sample_id,
        session_id=session.metadata.session_id,
        target_text=eff_label,
        attempt_index=int(getattr(sample, "attempt_index", 1)),
        fps_flag=bool(sample.fps_flag),
        visibility_flag=bool(sample.visibility_flag),
        kinematic_seq=kin_seq,
        ink_vec=ink_vec,
    )


class DualStreamLetterModel:
    """Trained per-writer dual-stream prototype/k-NN classifier."""

    def __init__(
        self,
        *,
        version: int = 1,
        alpha: float = DEFAULT_FUSION_ALPHA,
        classes: list[str] | None = None,
        kinematic_templates: dict[str, list[list[list[float]]]] | None = None,
        ink_prototypes: dict[str, list[float]] | None = None,
        ink_templates: dict[str, list[list[float]]] | None = None,
        metrics: dict[str, Any] | None = None,
        created_at: float = 0.0,
        trained_targets: list[str] | None = None,
        train_sample_counts: dict[str, int] | None = None,
        per_target_metrics: dict[str, dict[str, Any]] | None = None,
        trained_at: str | None = None,
        sub_prototypes: dict[str, list[dict[str, Any]]] | None = None,
        bucket_weights: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.version = int(version)
        self.alpha = max(0.0, min(1.0, float(alpha)))
        self.classes = sorted(set(classes or []))
        self.kinematic_templates: dict[str, list[np.ndarray]] = {
            k: [np.asarray(seq, dtype=np.float64) for seq in seqs]
            for k, seqs in (kinematic_templates or {}).items()
        }
        self.ink_prototypes: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (ink_prototypes or {}).items()
        }
        self.ink_templates: dict[str, list[np.ndarray]] = {
            k: [np.asarray(v, dtype=np.float64) for v in vecs]
            for k, vecs in (ink_templates or {}).items()
        }
        self.metrics = dict(metrics or {})
        self.created_at = float(created_at)
        self.trained_targets = sorted(set(trained_targets if trained_targets is not None else self.classes))
        raw_tsc = (
            train_sample_counts
            if train_sample_counts is not None
            else (self.metrics.get("train_sample_counts") or self.metrics.get("class_counts") or {})
        )
        self.train_sample_counts: dict[str, int] = {str(k): int(v) for k, v in raw_tsc.items()} if isinstance(raw_tsc, dict) else {}
        raw_ptm = (
            per_target_metrics
            if per_target_metrics is not None
            else (self.metrics.get("per_target_metrics") or {})
        )
        self.per_target_metrics: dict[str, dict[str, Any]] = dict(raw_ptm) if isinstance(raw_ptm, dict) else {}
        if trained_at:
            self.trained_at = str(trained_at)
        elif self.created_at > 0:
            self.trained_at = datetime.fromtimestamp(self.created_at, tz=timezone.utc).isoformat()
        else:
            self.trained_at = ""
        self.sub_prototypes: dict[str, list[dict[str, Any]]] = dict(sub_prototypes) if isinstance(sub_prototypes, dict) else {}
        self.bucket_weights: dict[str, dict[str, float]] = (
            {str(k): {str(fk): float(fv) for fk, fv in v.items()} for k, v in bucket_weights.items() if isinstance(v, dict)}
            if isinstance(bucket_weights, dict)
            else {}
        )

    @classmethod
    def fit(
        cls,
        samples: list[ModelSampleFeatures],
        *,
        version: int = 1,
        alpha: float = DEFAULT_FUSION_ALPHA,
        metrics: dict[str, Any] | None = None,
        created_at: float | None = None,
        max_templates_per_class: int = 8,
    ) -> "DualStreamLetterModel":
        by_cls_kin: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cls_ink: dict[str, list[np.ndarray]] = defaultdict(list)

        for smp in samples:
            lbl = smp.target_text
            if not lbl:
                continue
            if smp.kinematic_seq:
                by_cls_kin[lbl].append(np.asarray(smp.kinematic_seq, dtype=np.float64))
            if smp.ink_vec:
                by_cls_ink[lbl].append(np.asarray(smp.ink_vec, dtype=np.float64))

        classes = sorted(set(by_cls_kin.keys()) | set(by_cls_ink.keys()))
        kin_out: dict[str, list[list[list[float]]]] = {}
        ink_proto_out: dict[str, list[float]] = {}
        ink_tmpl_out: dict[str, list[list[float]]] = {}
        sub_proto_out: dict[str, list[dict[str, Any]]] = {}

        for lbl in classes:
            k_seqs = by_cls_kin.get(lbl, [])
            if k_seqs:
                mean_seq = np.mean(np.stack(k_seqs, axis=0), axis=0)
                chosen = [mean_seq] + k_seqs[-max(0, max_templates_per_class - 1) :]
                kin_out[lbl] = [[[round(float(x), 4) for x in r] for r in s] for s in chosen]
            i_vecs = by_cls_ink.get(lbl, [])
            if i_vecs:
                clusters = cluster_allographs(i_vecs, max_k=3, spread_threshold=0.55)
                sub_proto_out[lbl] = [
                    {
                        "sub_label": f"{lbl}__c{cl['cluster_id']}",
                        "count": int(cl["count"]),
                        "centroid": [round(float(x), 5) for x in cl["centroid"]],
                    }
                    for cl in clusters
                ]
                mean_v = np.mean(np.stack(i_vecs, axis=0), axis=0)
                n_v = float(np.linalg.norm(mean_v))
                if n_v > 1e-8:
                    mean_v = mean_v / n_v
                ink_proto_out[lbl] = [round(float(x), 5) for x in mean_v]
                ink_tmpl_out[lbl] = [[round(float(x), 5) for x in v] for v in i_vecs[-max_templates_per_class:]]

        return cls(
            version=version,
            alpha=alpha,
            classes=classes,
            kinematic_templates=kin_out,
            ink_prototypes=ink_proto_out,
            ink_templates=ink_tmpl_out,
            metrics=metrics,
            created_at=float(created_at if created_at is not None else time.time()),
            sub_prototypes=sub_proto_out,
        )

    def predict(
        self,
        kinematic_seq: list[list[float]] | np.ndarray | None,
        ink_vec: list[float] | np.ndarray | None,
        *,
        alpha_override: float | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Predict top-K letters with branch scores and calibrated margin."""
        if not self.classes:
            return {
                "status": "NOT_ENOUGH_DATA",
                "reason": "No trained model available yet. Record samples and run Train / Improve Model.",
                "predictions": [],
                "margin": 0.0,
            }

        k_arr = np.asarray(kinematic_seq, dtype=np.float64) if kinematic_seq is not None and len(kinematic_seq) > 0 else None
        i_arr = np.asarray(ink_vec, dtype=np.float64) if ink_vec is not None and len(ink_vec) > 0 else None
        if k_arr is None and i_arr is None:
            return {
                "status": "NO_FEATURES",
                "reason": "Draw at least one stroke to generate a prediction.",
                "predictions": [],
                "margin": 0.0,
            }

        alpha = self.alpha if alpha_override is None else max(0.0, min(1.0, float(alpha_override)))
        has_kin = k_arr is not None and bool(self.kinematic_templates)
        has_ink = i_arr is not None and bool(self.ink_prototypes)
        if has_kin and has_ink:
            w_kin, w_ink = alpha, 1.0 - alpha
        elif has_kin:
            w_kin, w_ink = 1.0, 0.0
        elif has_ink:
            w_kin, w_ink = 0.0, 1.0
        else:
            return {"status": "NOT_ENOUGH_DATA", "reason": "Incompatible model features.", "predictions": [], "margin": 0.0}

        scored: list[dict[str, Any]] = []
        raw_logits: list[float] = []
        for lbl in self.classes:
            kin_score = 0.0
            if has_kin and lbl in self.kinematic_templates:
                dists = [banded_dtw_distance(k_arr, tmpl) for tmpl in self.kinematic_templates[lbl]]
                best_k = min(dists) if dists else 10.0
                kin_score = math.exp(-best_k / 1.8)

            ink_score = 0.0
            if has_ink and lbl in self.ink_prototypes:
                proto = self.ink_prototypes[lbl]
                d_proto = float(np.linalg.norm(i_arr - proto))
                d_best = d_proto
                if lbl in self.ink_templates:
                    d_tmpl = min(float(np.linalg.norm(i_arr - t)) for t in self.ink_templates[lbl])
                    d_best = 0.45 * d_proto + 0.55 * d_tmpl
                ink_score = math.exp(-d_best / 0.70)

            fused = w_kin * kin_score + w_ink * ink_score
            raw_logits.append(fused)
            scored.append({
                "label": lbl,
                "fused_affinity": round(fused, 4),
                "kinematic_score": round(kin_score, 4),
                "ink_score": round(ink_score, 4),
                "finger_match_pct": round(kin_score * 100.0, 1),
                "board_shape_pct": round(ink_score * 100.0, 1),
            })

        # Temperature-scaled softmax across class affinities
        temp = 0.22
        max_l = max(raw_logits)
        exps = [math.exp((v - max_l) / temp) for v in raw_logits]
        denom = max(1e-12, sum(exps))
        for item, e_val in zip(scored, exps):
            item["confidence"] = round(e_val / denom, 4)

        scored.sort(key=lambda d: (-d["confidence"], -d["fused_affinity"], d["label"]))
        top = scored[: max(1, int(top_k))]
        margin = round(top[0]["confidence"] - (top[1]["confidence"] if len(top) > 1 else 0.0), 4)
        return {
            "status": "OK",
            "model_version": self.version,
            "alpha": round(w_kin, 3),
            "predictions": top,
            "top_label": top[0]["label"],
            "confidence": top[0]["confidence"],
            "margin": margin,
            "finger_match_pct": top[0]["finger_match_pct"],
            "board_shape_pct": top[0]["board_shape_pct"],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "version": self.version,
            "alpha": self.alpha,
            "classes": list(self.classes),
            "kinematic_templates": {
                k: [[[float(x) for x in r] for r in s.tolist()] for s in seqs]
                for k, seqs in self.kinematic_templates.items()
            },
            "ink_prototypes": {k: [float(x) for x in v.tolist()] for k, v in self.ink_prototypes.items()},
            "ink_templates": {
                k: [[float(x) for x in v.tolist()] for v in vecs]
                for k, vecs in self.ink_templates.items()
            },
            "metrics": dict(self.metrics),
            "created_at": self.created_at,
            "trained_targets": list(self.trained_targets),
            "train_sample_counts": dict(self.train_sample_counts),
            "per_target_metrics": dict(self.per_target_metrics),
            "trained_at": self.trained_at,
            "sub_prototypes": dict(self.sub_prototypes),
            "bucket_weights": dict(self.bucket_weights),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualStreamLetterModel":
        return cls(
            version=int(data.get("version", 1)),
            alpha=float(data.get("alpha", DEFAULT_FUSION_ALPHA)),
            classes=list(data.get("classes", [])),
            kinematic_templates=data.get("kinematic_templates"),
            ink_prototypes=data.get("ink_prototypes"),
            ink_templates=data.get("ink_templates"),
            metrics=data.get("metrics"),
            created_at=float(data.get("created_at", 0.0)),
            trained_targets=data.get("trained_targets"),
            train_sample_counts=data.get("train_sample_counts"),
            per_target_metrics=data.get("per_target_metrics"),
            trained_at=data.get("trained_at"),
            sub_prototypes=data.get("sub_prototypes"),
            bucket_weights=data.get("bucket_weights"),
        )


def _evaluate_split(
    model: DualStreamLetterModel,
    val_samples: list[ModelSampleFeatures],
) -> dict[str, Any]:
    if not val_samples:
        return {
            "val_count": 0,
            "top1_accuracy": None,
            "top3_accuracy": None,
            "confusion_matrix": {},
            "confusion_pairs": [],
            "per_class_accuracy": {},
            "weak_letters": [],
        }

    top1_hits = 0
    top3_hits = 0
    per_cls_total: Counter[str] = Counter()
    per_cls_hit: Counter[str] = Counter()
    cm: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for smp in val_samples:
        res = model.predict(smp.kinematic_seq, smp.ink_vec, top_k=3)
        preds = [p["label"] for p in res.get("predictions", [])]
        truth = smp.target_text
        pred1 = preds[0] if preds else ""
        per_cls_total[truth] += 1
        cm[truth][pred1] += 1
        if pred1 == truth:
            top1_hits += 1
            per_cls_hit[truth] += 1
        if truth in preds:
            top3_hits += 1

    n_val = len(val_samples)
    per_cls_acc = {
        lbl: round(per_cls_hit[lbl] / per_cls_total[lbl], 4)
        for lbl in sorted(per_cls_total)
    }
    pair_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for t_lbl, row in cm.items():
        for p_lbl, cnt in row.items():
            if t_lbl == p_lbl or not p_lbl or cnt <= 0:
                continue
            key = tuple(sorted((t_lbl, p_lbl)))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            both_err = cm.get(key[0], {}).get(key[1], 0) + cm.get(key[1], {}).get(key[0], 0)
            total_pair = per_cls_total[key[0]] + per_cls_total[key[1]]
            pair_rows.append({
                "pair": [key[0], key[1]],
                "errors": both_err,
                "error_rate": round(both_err / max(1, total_pair), 4),
            })
    pair_rows.sort(key=lambda r: (-r["errors"], -r["error_rate"], r["pair"]))
    weak = [lbl for lbl, acc in per_cls_acc.items() if acc < 0.75]
    return {
        "val_count": n_val,
        "top1_accuracy": round(top1_hits / n_val, 4),
        "top3_accuracy": round(top3_hits / n_val, 4),
        "confusion_matrix": {k: dict(v) for k, v in sorted(cm.items())},
        "confusion_pairs": pair_rows[:5],
        "per_class_accuracy": per_cls_acc,
        "weak_letters": weak,
    }


def _split_train_validation(samples: list[ModelSampleFeatures]) -> tuple[list[ModelSampleFeatures], list[ModelSampleFeatures], str]:
    sessions_by_cls: dict[str, set[str]] = defaultdict(set)
    for smp in samples:
        sessions_by_cls[smp.target_text].add(smp.session_id)

    all_sessions = sorted({s.session_id for s in samples}, key=str)
    if len(all_sessions) >= 2:
        # Hold out newest session(s) while checking overlap on >= 2 classes
        val_sess = {all_sessions[-1]}
        train = [s for s in samples if s.session_id not in val_sess]
        val = [s for s in samples if s.session_id in val_sess]
        train_cls = {s.target_text for s in train}
        overlap_val = [s for s in val if s.target_text in train_cls]
        if len({s.target_text for s in overlap_val}) >= 2 and len(overlap_val) >= 2:
            return train, overlap_val, "CROSS_SESSION"

    # Single-session or non-overlapping fallback: deterministic stratified holdout per class (>= 2 samples)
    by_cls: dict[str, list[ModelSampleFeatures]] = defaultdict(list)
    for smp in samples:
        by_cls[smp.target_text].append(smp)

    train_out: list[ModelSampleFeatures] = []
    val_out: list[ModelSampleFeatures] = []
    for lbl, group in sorted(by_cls.items()):
        if len(group) == 1:
            train_out.append(group[0])
        else:
            # Deterministic last/stride-3 validation split
            split_idx = [i for i in range(len(group)) if (i % 3 == 2)] or [len(group) - 1]
            val_set = set(split_idx)
            for idx, item in enumerate(group):
                if idx in val_set and len(group) - len(val_set) >= 1:
                    val_out.append(item)
                else:
                    train_out.append(item)
    return train_out, val_out, "SINGLE_SESSION_ESTIMATE"


class ModelCheckpointStore:
    """Versioned checkpoint store under <data_root>/models/<writer_id>/."""

    def __init__(self, data_root: str | Path) -> None:
        self.models_root = Path(data_root) / "models"

    def _writer_dir(self, writer_id: str) -> Path:
        wid = validate_safe_id(writer_id, "writer_id")
        return self.models_root / wid

    def _registry_path(self, writer_id: str) -> Path:
        return self._writer_dir(writer_id) / "registry.json"

    def load_registry(self, writer_id: str) -> dict[str, Any]:
        rpath = self._registry_path(writer_id)
        if not rpath.is_file():
            return {"active_version": None, "history": []}
        try:
            data = json.loads(rpath.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {"active_version": data.get("active_version"), "history": list(data.get("history", []))}
        except (OSError, ValueError):
            pass
        return {"active_version": None, "history": []}

    def save_registry(self, writer_id: str, registry: dict[str, Any]) -> None:
        wdir = self._writer_dir(writer_id)
        wdir.mkdir(parents=True, exist_ok=True)
        rpath = self._registry_path(writer_id)
        tmp = rpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        tmp.replace(rpath)

    def load_version(self, writer_id: str, version: int) -> DualStreamLetterModel | None:
        cpath = self._writer_dir(writer_id) / f"model_v{int(version)}.json"
        if not cpath.is_file():
            return None
        return DualStreamLetterModel.from_dict(json.loads(cpath.read_text(encoding="utf-8")))

    def load_active(self, writer_id: str) -> DualStreamLetterModel | None:
        reg = self.load_registry(writer_id)
        ver = reg.get("active_version")
        if ver is None:
            return None
        return self.load_version(writer_id, int(ver))

    def save_checkpoint(self, writer_id: str, model: DualStreamLetterModel, *, promote: bool = True) -> dict[str, Any]:
        wdir = self._writer_dir(writer_id)
        wdir.mkdir(parents=True, exist_ok=True)
        reg = self.load_registry(writer_id)
        existing_vers = [int(h.get("version", 0)) for h in reg["history"]]
        next_ver = max([0, *existing_vers]) + 1
        model.version = next_ver

        cpath = wdir / f"model_v{next_ver}.json"
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(model.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(cpath)

        prev_active = reg.get("active_version")
        if promote or prev_active is None:
            reg["active_version"] = next_ver
        reg["history"].append({
            "version": next_ver,
            "promoted": bool(promote or prev_active is None),
            "top1_accuracy": model.metrics.get("after_top1"),
            "top3_accuracy": model.metrics.get("after_top3"),
            "evaluation_mode": model.metrics.get("evaluation_mode"),
            "classes": len(model.classes),
            "created_at": model.created_at,
        })
        self.save_registry(writer_id, reg)
        return reg

    def rollback(self, writer_id: str, target_version: int | None = None) -> dict[str, Any]:
        reg = self.load_registry(writer_id)
        cur = reg.get("active_version")
        promoted_versions = [int(h["version"]) for h in reg["history"] if h.get("promoted") or int(h["version"]) == cur]
        if target_version is not None:
            cand = int(target_version)
            if not (self._writer_dir(writer_id) / f"model_v{cand}.json").is_file():
                raise KeyError(f"Model version v{cand} not found")
            reg["active_version"] = cand
        else:
            prior = [v for v in promoted_versions if v != cur]
            if not prior:
                raise ValueError("NO_PRIOR_MODEL: No earlier promoted model version available to roll back to.")
            reg["active_version"] = prior[-1]
        self.save_registry(writer_id, reg)
        return reg


def collect_writer_training_features(
    storage: DatasetStorage,
    writer_id: str,
    *,
    cleaner_strength: str = "balanced",
    exclude_flagged: bool = False,
    target_filter: set[str] | None = None,
) -> tuple[list[ModelSampleFeatures], dict[str, Any]]:
    """Load non-discarded writer sessions and extract dual-stream features cleanly."""
    wid = validate_safe_id(writer_id, "writer_id")
    sparent = storage.writers_dir / wid / "sessions"
    features: list[ModelSampleFeatures] = []
    total_samples = 0
    flagged_count = 0
    discarded_count = 0
    discarded_total = 0
    sessions_seen = 0
    allowed = {str(t).strip() for t in target_filter if str(t).strip()} if target_filter else None

    if sparent.is_dir():
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            if not sdir.is_dir() or not (sdir / "manifest.json").is_file():
                continue
            sess = storage.load_session(wid, sdir.name)
            sessions_seen += 1
            for smp in sess.samples:
                eff_lbl = effective_target_text(smp)
                in_filter = allowed is None or eff_lbl in allowed
                if smp.discarded:
                    discarded_total += 1
                    if in_filter:
                        discarded_count += 1
                    continue
                if not in_filter:
                    continue
                total_samples += 1
                is_flagged = bool(smp.fps_flag or smp.visibility_flag)
                if is_flagged:
                    flagged_count += 1
                    if exclude_flagged:
                        continue
                feat = _feature_from_session_sample(sess, smp, cleaner_strength=cleaner_strength)
                if feat.kinematic_seq or feat.ink_vec:
                    features.append(feat)

    stats = {
        "sessions_seen": sessions_seen,
        "total_non_discarded": total_samples,
        "flagged_samples": flagged_count,
        "flagged_pct": round(100.0 * flagged_count / total_samples, 1) if total_samples > 0 else 0.0,
        "discarded_samples": discarded_count,
        "discarded_total": discarded_total,
        "usable_samples": len(features),
    }
    return features, stats


def _build_per_target_metrics(
    cand_eval: dict[str, Any],
    class_counts: Counter[str],
    split_mode: str = "SINGLE_SESSION_ESTIMATE",
) -> dict[str, dict[str, Any]]:
    cm = cand_eval.get("confusion_matrix") or {}
    per_cls_acc = cand_eval.get("per_class_accuracy") or {}
    out: dict[str, dict[str, Any]] = {}
    for lbl in sorted(set(class_counts.keys()) | set(cm.keys()) | set(per_cls_acc.keys())):
        row = cm.get(lbl) or {}
        val_total = sum(int(v) for v in row.values())
        val_correct = int(row.get(lbl, 0)) if val_total > 0 else 0
        acc_val = per_cls_acc.get(lbl)
        if acc_val is None and val_total > 0:
            acc_val = round(val_correct / val_total, 4)
        confused = [
            {"target": p_lbl, "label": p_lbl, "count": int(cnt)}
            for p_lbl, cnt in row.items()
            if p_lbl and p_lbl != lbl and int(cnt) > 0
        ]
        confused.sort(key=lambda r: (-r["count"], r["target"]))
        out[lbl] = {
            "acc": acc_val,
            "accuracy": acc_val,
            "sample_count": int(class_counts.get(lbl, 0)),
            "val_count": val_total,
            "eval_correct": val_correct,
            "eval_total": val_total,
            "split_mode": split_mode if val_total > 0 else "NONE",
            "confused_with": confused[:5],
        }
    return out


def train_and_evaluate_writer_model(
    storage: DatasetStorage,
    writer_id: str,
    *,
    alpha: float = DEFAULT_FUSION_ALPHA,
    cleaner_strength: str = "balanced",
    exclude_flagged: bool = False,
    force_promote: bool = False,
    now_ts: float | None = None,
    checkpoint_root: str | Path | None = None,
    target_filter: list[str] | set[str] | tuple[str, ...] | None = None,
    focus_target: str | None = None,
    subset_only: bool | None = None,
    allow_single_session: bool = True,
) -> dict[str, Any]:
    """Train dual-stream model on writer's saved dataset with honest validation gate."""
    ts = float(now_ts if now_ts is not None else time.time())
    clean_targets: list[str] = []
    for t in (target_filter or []):
        s = str(t or "").strip()
        if s and s not in clean_targets:
            clean_targets.append(s)

    eff_focus = str(focus_target or "").strip() or None
    if eff_focus is None and len(clean_targets) == 1:
        eff_focus = clean_targets[0]
        eff_subset = bool(subset_only) if subset_only is not None else False
    elif len(clean_targets) >= 2:
        eff_subset = True if subset_only is None else bool(subset_only)
    else:
        eff_subset = bool(subset_only) if (subset_only is not None and clean_targets) else False

    active_filter = set(clean_targets) if (eff_subset and clean_targets) else None
    features, stats = collect_writer_training_features(
        storage,
        writer_id,
        cleaner_strength=cleaner_strength,
        exclude_flagged=exclude_flagged,
        target_filter=active_filter,
    )
    class_counts = Counter(f.target_text for f in features if f.target_text)
    discarded_excluded = int(stats.get("discarded_samples", 0))

    if eff_focus is not None and class_counts.get(eff_focus, 0) < 2:
        have = int(class_counts.get(eff_focus, 0))
        need = max(1, 2 - have)
        return {
            "status": "NOT_ENOUGH_DATA",
            "reason": (
                f"Need at least 2 clean samples of '{eff_focus}' — record {need} more "
                f"(currently {have} usable, {discarded_excluded} discarded excluded)."
            ),
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
            "targets_trained": clean_targets or ([eff_focus] if eff_focus else []),
            "samples_used": len(features),
            "samples_discarded_excluded": discarded_excluded,
            "focus_metrics": {
                "target": eff_focus,
                "acc": None,
                "sample_count": have,
                "val_count": 0,
                "confused_with": [],
            },
            "per_target_metrics": {},
        }

    if len(class_counts) < 2 or sum(1 for c in class_counts.values() if c >= 2) < 2:
        return {
            "status": "NOT_ENOUGH_DATA",
            "reason": (
                "Need at least 2 distinct characters with at least 2 non-discarded attempts each "
                f"(currently {len(class_counts)} classes, {len(features)} usable attempts, "
                f"{discarded_excluded} discarded excluded)."
            ),
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
            "targets_trained": sorted(class_counts.keys()) if not active_filter else clean_targets,
            "samples_used": len(features),
            "samples_discarded_excluded": discarded_excluded,
            "focus_metrics": None,
            "per_target_metrics": {},
        }

    train_feats, val_feats, eval_mode = _split_train_validation(features)
    split_mode = "MULTI_SESSION" if eval_mode == "CROSS_SESSION" else "SINGLE_SESSION_ESTIMATE"
    if not val_feats:
        return {
            "status": "NOT_ENOUGH_DATA",
            "reason": "Insufficient attempts to form a non-empty validation split.",
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
            "targets_trained": sorted(class_counts.keys()),
            "samples_used": len(features),
            "samples_discarded_excluded": discarded_excluded,
            "focus_metrics": None,
            "per_target_metrics": {},
        }
    if not allow_single_session and eval_mode != "CROSS_SESSION":
        return {
            "status": "NOT_ENOUGH_DATA",
            "reason": "Need at least 2 overlapping sessions for MULTI_SESSION evaluation.",
            "split_mode": split_mode,
            "class_counts": dict(class_counts),
            "dataset_stats": stats,
            "targets_trained": sorted(class_counts.keys()),
            "samples_used": len(features),
            "samples_discarded_excluded": discarded_excluded,
            "focus_metrics": None,
            "per_target_metrics": {},
        }

    ckpt_store = ModelCheckpointStore(checkpoint_root if checkpoint_root is not None else storage.root)
    prev_model = ckpt_store.load_active(writer_id)
    prev_eval = _evaluate_split(prev_model, val_feats) if prev_model is not None else None
    before_top1 = prev_eval["top1_accuracy"] if prev_eval is not None else None
    before_top3 = prev_eval["top3_accuracy"] if prev_eval is not None else None

    val_candidate = DualStreamLetterModel.fit(train_feats, alpha=alpha, created_at=ts)
    cand_eval = _evaluate_split(val_candidate, val_feats)
    after_top1 = cand_eval["top1_accuracy"]
    after_top3 = cand_eval["top3_accuracy"]
    per_target_metrics = _build_per_target_metrics(cand_eval, class_counts, split_mode=split_mode)
    focus_metrics = None
    if eff_focus is not None:
        fm = per_target_metrics.get(eff_focus) or {
            "acc": None,
            "accuracy": None,
            "sample_count": int(class_counts.get(eff_focus, 0)),
            "val_count": 0,
            "eval_correct": 0,
            "eval_total": 0,
            "split_mode": "NONE",
            "confused_with": [],
        }
        focus_metrics = {"target": eff_focus, **fm}

    should_promote = (
        force_promote
        or before_top1 is None
        or (after_top1 is not None and after_top1 >= before_top1 - 1e-9)
    )
    targets_trained = sorted(class_counts.keys())
    train_sample_counts = {lbl: int(class_counts[lbl]) for lbl in targets_trained}
    trained_at_iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    eval_metrics = {
        "evaluation_mode": eval_mode,
        "split_mode": split_mode,
        "targets_trained": targets_trained,
        "trained_targets": targets_trained,
        "train_sample_counts": train_sample_counts,
        "trained_at": trained_at_iso,
        "focus_target": eff_focus,
        "subset_only": eff_subset,
        "train_count": len(train_feats),
        "val_count": cand_eval["val_count"],
        "total_usable": len(features),
        "samples_used": len(features),
        "samples_discarded_excluded": discarded_excluded,
        "before_top1": before_top1,
        "before_top3": before_top3,
        "after_top1": after_top1,
        "after_top3": after_top3,
        "before_acc": before_top1,
        "after_acc": after_top1,
        "per_class_accuracy": cand_eval["per_class_accuracy"],
        "per_target_metrics": per_target_metrics,
        "focus_metrics": focus_metrics,
        "confusion_matrix": cand_eval["confusion_matrix"],
        "confusion_pairs": cand_eval["confusion_pairs"],
        "weak_letters": cand_eval["weak_letters"],
        "class_counts": dict(class_counts),
        "cleaner_strength": cleaner_strength,
        "exclude_flagged": bool(exclude_flagged),
        "promotion_status": "PROMOTED" if should_promote else "REJECTED_REGRESSION",
        "dataset_stats": stats,
    }

    # Refit final model across all usable samples cleanly while storing the validated metrics
    final_model = DualStreamLetterModel.fit(features, alpha=alpha, metrics=eval_metrics, created_at=ts)
    final_model.trained_targets = list(targets_trained)
    final_model.train_sample_counts = dict(train_sample_counts)
    final_model.per_target_metrics = dict(per_target_metrics)
    final_model.trained_at = trained_at_iso
    reg = ckpt_store.save_checkpoint(writer_id, final_model, promote=should_promote)

    return {
        "status": "OK",
        "version": final_model.version,
        "active_version": reg.get("active_version"),
        "promoted": should_promote,
        "promotion_status": eval_metrics["promotion_status"],
        **eval_metrics,
    }


def train_fight_twin_bucket(
    storage: DatasetStorage,
    writer_id: str,
    target_a: str,
    target_b: str,
    *,
    exclude_flagged: bool = True,
    allow_single_session: bool = True,
    now_ts: float | None = None,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """Contrastive hard-negative training isolated to one lookalike bucket pair."""
    a, b = str(target_a or "").strip(), str(target_b or "").strip()
    if not a or not b or a == b:
        return {"status": "NOT_ENOUGH_DATA", "reason": "Select two distinct targets for a Fight-Twin drill."}
    bucket = find_bucket_for_pair(a, b) or "loop_stem"
    wid = validate_safe_id(writer_id, "writer_id")
    sparent = storage.writers_dir / wid / "sessions"
    items: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []  # (session_id, label, topo, kin)

    if sparent.is_dir():
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            if not (sdir.is_dir() and (sdir / "manifest.json").is_file()):
                continue
            sess = storage.load_session(wid, sdir.name)
            for smp in sess.samples:
                if smp.discarded:
                    continue
                if exclude_flagged and (smp.fps_flag or smp.visibility_flag):
                    continue
                lbl = effective_target_text(smp)
                if lbl not in (a, b):
                    continue
                strokes = (
                    smp.cleaned_strokes
                    or smp.raw_strokes
                    or ([s.get("display_points") or s.get("raw_points") or [] for s in smp.strokes_2d] if smp.strokes_2d else [])
                )
                if not strokes:
                    continue
                topo = extract_topology_fingerprint(strokes)
                kin = extract_kinematic_dna(strokes)
                items.append((sess.metadata.session_id, lbl, topo, kin))

    cnt_a = sum(1 for _, l, _, _ in items if l == a)
    cnt_b = sum(1 for _, l, _, _ in items if l == b)
    if cnt_a < 2 or cnt_b < 2:
        return {
            "status": "NOT_ENOUGH_DATA",
            "pair": [a, b],
            "bucket": bucket,
            "reason": f"Need >= 2 clean samples of '{a}' (have {cnt_a}) and '{b}' (have {cnt_b}) for Fight-Twin training.",
            "samples_used": len(items),
        }

    sids = sorted({sid for sid, _, _, _ in items})
    if len(sids) >= 2:
        val_sid = sids[-1]
        train_rows = [(t, k, l) for sid, l, t, k in items if sid != val_sid]
        val_rows = [(t, k, l) for sid, l, t, k in items if sid == val_sid]
        if len({l for _, _, l in val_rows}) == 2 and len({l for _, _, l in train_rows}) == 2:
            split_mode = "MULTI_SESSION"
        else:
            train_rows = []
            val_rows = []
            split_mode = "SINGLE_SESSION_ESTIMATE"
    else:
        train_rows = []
        val_rows = []
        split_mode = "SINGLE_SESSION_ESTIMATE"

    if not val_rows:
        for lbl in (a, b):
            grp = [(t, k, l) for _, l, t, k in items if l == lbl]
            val_rows.append(grp[-1])
            train_rows.extend(grp[:-1])

    if not allow_single_session and split_mode != "MULTI_SESSION":
        return {
            "status": "NOT_ENOUGH_DATA",
            "pair": [a, b],
            "bucket": bucket,
            "split_mode": split_mode,
            "reason": "Need at least 2 overlapping sessions for MULTI_SESSION Fight-Twin evaluation.",
        }

    ckpt_store = ModelCheckpointStore(checkpoint_root if checkpoint_root is not None else storage.root)
    active = ckpt_store.load_active(wid)
    base_weights = active.bucket_weights if active is not None else None
    prev_router = LookalikeFamilyRouter(base_weights)
    cand_router = LookalikeFamilyRouter(base_weights)

    def _eval_pair(router: LookalikeFamilyRouter, rows: list[tuple[dict[str, Any], dict[str, Any], str]]) -> tuple[float, int]:
        hits = 0
        confs = 0
        for topo, kin, truth in rows:
            res = router.score_bucket(bucket, topo, kin, allowed_labels=[a, b])
            if res["best_label"] == truth:
                hits += 1
            else:
                confs += 1
        return hits / max(1, len(rows)), confs

    before_acc, before_conf = _eval_pair(prev_router, val_rows)
    upd = cand_router.train_bucket_hard_negative(bucket, train_rows, lr=0.25, epochs=12)
    after_acc, after_conf = _eval_pair(cand_router, val_rows)
    promoted = bool(after_acc >= before_acc - 1e-9)

    if promoted and active is not None:
        ts = float(now_ts if now_ts is not None else time.time())
        new_model = DualStreamLetterModel.from_dict(active.to_dict())
        new_model.bucket_weights = cand_router.export_weights()
        new_model.created_at = ts
        new_model.trained_at = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        ckpt_store.save_checkpoint(wid, new_model, promote=True)

    return {
        "status": "OK",
        "pair": [a, b],
        "bucket": bucket,
        "split_mode": split_mode,
        "samples_used": len(items),
        "val_count": len(val_rows),
        "updates": int(upd.get("updates", 0)),
        "before_acc": round(before_acc, 4),
        "after_acc": round(after_acc, 4),
        "pair_accuracy_before": round(before_acc, 4),
        "pair_accuracy_after": round(after_acc, 4),
        "confusion_count_before": before_conf,
        "confusion_count_after": after_conf,
        "promoted": promoted,
        "promotion_status": "PROMOTED" if promoted else "REJECTED_REGRESSION",
        "bucket_weights": cand_router.export_weights() if promoted else prev_router.export_weights(),
    }
