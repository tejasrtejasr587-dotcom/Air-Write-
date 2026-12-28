"""Dual-stream personal character predictor (< 10 ms CPU, pure NumPy).

Combines:
- Stream 1: User-adapted Sakoe-Chiba banded DTW over aspect-preserving (48, 9)
  kinematic sequences (exact user direction + direction-invariant fallback).
- Stream 2: 32x32 antialiased ink raster cosine + global geometric descriptors
  (closure ratio, circularity, angular sweep, crossings, aspect ratio).

Supports 1-click ``correct_and_learn()`` with persistent personal prototypes,
held-out validation promotion gating, and rollback. Zero images/video stored.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from core.recognition.allographs import (
    LookalikeFamilyRouter,
    canonical_label,
    extract_kinematic_dna,
    extract_topology_fingerprint,
)
from core.recognition.features import (
    DEFAULT_RESAMPLE_N,
    CharacterFeatures,
    extract_character_features,
    geometry_vector,
)


def _arc(cx: float, cy: float, rx: float, ry: float, start_deg: float, end_deg: float, steps: int = 24) -> list[tuple[float, float]]:
    ang = np.linspace(math.radians(start_deg), math.radians(end_deg), steps)
    return [(cx + rx * math.cos(float(a)), cy + ry * math.sin(float(a))) for a in ang]


def _line(x0: float, y0: float, x1: float, y1: float, steps: int = 12) -> list[tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, steps)
    return [(x0 + (x1 - x0) * float(t), y0 + (y1 - y0) * float(t)) for t in ts]


def build_default_templates() -> dict[str, list[list[list[tuple[float, float]]]]]:
    """Canonical single-stroke & multi-stroke templates (y-down screen coordinates)."""
    t: dict[str, list[list[list[tuple[float, float]]]]] = {
        "o": [[_arc(0.5, 0.5, 0.34, 0.38, -90, -450, 40)], [_arc(0.5, 0.5, 0.34, 0.38, -90, 270, 40)]],
        "c": [[_arc(0.5, 0.5, 0.34, 0.38, -45, -315, 30)]],
        "e": [[_line(0.18, 0.52, 0.82, 0.48, 10) + _arc(0.5, 0.5, 0.32, 0.36, -10, -320, 28)]],
        "a__single_storey": [[_arc(0.45, 0.52, 0.28, 0.30, -30, -380, 28) + _line(0.73, 0.26, 0.76, 0.82, 10)]],
        "a__double_storey": [[_line(0.26, 0.28, 0.64, 0.26, 8) + _line(0.64, 0.26, 0.68, 0.82, 10), _arc(0.46, 0.64, 0.22, 0.18, 0, 360, 22)]],
        "a__cursive_open": [[_arc(0.46, 0.52, 0.26, 0.28, -40, -340, 26) + _line(0.72, 0.28, 0.78, 0.80, 10) + _line(0.78, 0.80, 0.88, 0.72, 5)]],
        "d": [[_arc(0.42, 0.58, 0.26, 0.26, -20, -380, 26) + _line(0.68, 0.82, 0.68, 0.14, 14)]],
        "b": [[_line(0.28, 0.14, 0.28, 0.84, 14) + _arc(0.52, 0.58, 0.24, 0.26, 180, -180, 26)]],
        "g__single_storey": [[_arc(0.46, 0.36, 0.26, 0.24, -20, -380, 26) + _line(0.72, 0.36, 0.72, 0.78, 10) + _arc(0.48, 0.78, 0.24, 0.16, 0, 175, 14)]],
        "g__double_storey": [[_arc(0.48, 0.28, 0.22, 0.16, -20, -380, 22) + _line(0.32, 0.40, 0.36, 0.58, 6) + _arc(0.50, 0.74, 0.26, 0.16, -150, 210, 22)]],
        "u": [[_line(0.22, 0.24, 0.22, 0.62, 10) + _arc(0.5, 0.62, 0.28, 0.24, 180, 0, 18) + _line(0.78, 0.62, 0.78, 0.24, 10)]],
        "v": [[_line(0.18, 0.22, 0.50, 0.82, 14) + _line(0.50, 0.82, 0.82, 0.22, 14)]],
        "w": [[_line(0.10, 0.22, 0.28, 0.82, 10) + _line(0.28, 0.82, 0.50, 0.36, 10) + _line(0.50, 0.36, 0.72, 0.82, 10) + _line(0.72, 0.82, 0.90, 0.22, 10)]],
        "m": [[_line(0.12, 0.82, 0.12, 0.22, 10) + _line(0.12, 0.22, 0.50, 0.64, 10) + _line(0.50, 0.64, 0.88, 0.22, 10) + _line(0.88, 0.22, 0.88, 0.82, 10)]],
        "n": [[_line(0.22, 0.82, 0.22, 0.22, 12) + _line(0.22, 0.22, 0.78, 0.82, 12) + _line(0.78, 0.82, 0.78, 0.22, 12)]],
        "l": [[_line(0.50, 0.14, 0.50, 0.86, 18)]],
        "I__stick": [[_line(0.50, 0.14, 0.50, 0.86, 18)]],
        "I__serif": [[_line(0.50, 0.16, 0.50, 0.84, 14), _line(0.28, 0.16, 0.72, 0.16, 8), _line(0.28, 0.84, 0.72, 0.84, 8)]],
        "i": [[_line(0.50, 0.34, 0.50, 0.86, 14), [(0.50, 0.16)]]],
        "j": [[_line(0.62, 0.24, 0.62, 0.72, 12) + _arc(0.42, 0.72, 0.20, 0.18, 0, 180, 14)]],
        "J": [[_line(0.62, 0.18, 0.62, 0.70, 12) + _arc(0.42, 0.70, 0.20, 0.18, 0, 180, 14)]],
        "s": [[_arc(0.50, 0.33, 0.24, 0.18, -20, -240, 16) + _arc(0.50, 0.68, 0.25, 0.19, -100, 145, 16)]],
        "S": [[_arc(0.50, 0.31, 0.26, 0.19, -20, -240, 16) + _arc(0.50, 0.69, 0.27, 0.20, -100, 145, 16)]],
        "z__plain": [[_line(0.20, 0.22, 0.80, 0.22, 10) + _line(0.80, 0.22, 0.20, 0.82, 14) + _line(0.20, 0.82, 0.80, 0.82, 10)]],
        "z__crossed": [[_line(0.20, 0.22, 0.80, 0.22, 10) + _line(0.80, 0.22, 0.20, 0.82, 14) + _line(0.20, 0.82, 0.80, 0.82, 10), _line(0.32, 0.52, 0.68, 0.52, 6)]],
        "Z": [[_line(0.20, 0.18, 0.80, 0.18, 10) + _line(0.80, 0.18, 0.20, 0.84, 14) + _line(0.20, 0.84, 0.80, 0.84, 10)]],
        "t": [[_line(0.50, 0.14, 0.50, 0.84, 14), _line(0.28, 0.34, 0.72, 0.34, 8)]],
        "r": [[_line(0.28, 0.82, 0.28, 0.28, 12) + _arc(0.52, 0.42, 0.24, 0.16, 180, 290, 12)]],
        "h": [[_line(0.24, 0.14, 0.24, 0.84, 14) + _arc(0.50, 0.54, 0.26, 0.20, 180, 360, 14) + _line(0.76, 0.54, 0.76, 0.84, 8)]],
        "p": [[_line(0.28, 0.90, 0.28, 0.22, 14) + _arc(0.52, 0.42, 0.24, 0.20, 180, 540, 24)]],
        "q": [[_arc(0.46, 0.40, 0.26, 0.24, -20, -380, 26) + _line(0.72, 0.24, 0.72, 0.90, 14)]],
        "y": [[_line(0.20, 0.24, 0.50, 0.58, 10) + _line(0.80, 0.24, 0.36, 0.90, 14)]],
        "x": [[_line(0.20, 0.22, 0.80, 0.82, 12), _line(0.80, 0.22, 0.20, 0.82, 12)]],
        "k": [[_line(0.26, 0.14, 0.26, 0.86, 14), _line(0.76, 0.32, 0.26, 0.56, 10) + _line(0.26, 0.56, 0.78, 0.86, 10)]],
        "f": [[_arc(0.60, 0.26, 0.18, 0.14, -10, -180, 12) + _line(0.42, 0.26, 0.42, 0.86, 14), _line(0.26, 0.46, 0.66, 0.46, 8)]],
        "A": [[_line(0.18, 0.86, 0.50, 0.14, 14) + _line(0.50, 0.14, 0.82, 0.86, 14), _line(0.30, 0.60, 0.70, 0.60, 8)]],
        "L": [[_line(0.26, 0.14, 0.26, 0.84, 14) + _line(0.26, 0.84, 0.78, 0.84, 12)]],
        "C": [[_arc(0.52, 0.50, 0.34, 0.40, -45, -315, 30)]],
        "U": [[_line(0.22, 0.18, 0.22, 0.62, 10) + _arc(0.50, 0.62, 0.28, 0.24, 180, 0, 18) + _line(0.78, 0.62, 0.78, 0.18, 10)]],
        "V": [[_line(0.18, 0.16, 0.50, 0.84, 14) + _line(0.50, 0.84, 0.82, 0.16, 14)]],
        "M": [[_line(0.12, 0.86, 0.12, 0.16, 12) + _line(0.12, 0.16, 0.50, 0.64, 10) + _line(0.50, 0.64, 0.88, 0.16, 10) + _line(0.88, 0.16, 0.88, 0.86, 12)]],
        "N": [[_line(0.22, 0.86, 0.22, 0.16, 12) + _line(0.22, 0.16, 0.78, 0.86, 14) + _line(0.78, 0.86, 0.78, 0.16, 12)]],
        "0__plain": [[_arc(0.50, 0.50, 0.22, 0.40, -90, -450, 36)]],
        "0__slashed": [[_arc(0.50, 0.50, 0.22, 0.40, -90, -450, 36), _line(0.30, 0.78, 0.70, 0.22, 8)]],
        "1": [[_line(0.34, 0.28, 0.52, 0.14, 6) + _line(0.52, 0.14, 0.52, 0.86, 14)]],
        "2": [[_arc(0.48, 0.34, 0.26, 0.18, -160, 20, 16) + _line(0.74, 0.38, 0.20, 0.84, 14) + _line(0.20, 0.84, 0.82, 0.84, 10)]],
        "3": [[_arc(0.44, 0.32, 0.26, 0.17, -150, 90, 16) + _arc(0.44, 0.68, 0.28, 0.18, -90, 150, 16)]],
        "5": [[_line(0.74, 0.20, 0.28, 0.20, 8) + _line(0.28, 0.20, 0.26, 0.48, 8) + _arc(0.48, 0.66, 0.26, 0.20, -135, 160, 20)]],
        "6": [[_arc(0.52, 0.36, 0.24, 0.22, -40, -180, 12) + _line(0.28, 0.36, 0.28, 0.68, 8) + _arc(0.50, 0.68, 0.22, 0.18, 180, -180, 22)]],
        "7__plain": [[_line(0.20, 0.18, 0.80, 0.18, 10) + _line(0.80, 0.18, 0.36, 0.86, 16)]],
        "7__crossed": [[_line(0.20, 0.18, 0.80, 0.18, 10) + _line(0.80, 0.18, 0.36, 0.86, 16), _line(0.34, 0.52, 0.68, 0.52, 6)]],
        "8": [[_arc(0.50, 0.32, 0.19, 0.16, -90, -450, 20) + _arc(0.50, 0.68, 0.23, 0.18, -90, 270, 22)]],
        "9": [[_arc(0.48, 0.32, 0.22, 0.18, -20, -380, 24) + _line(0.70, 0.32, 0.70, 0.86, 14)]],
    }
    return t


_GEOM_WEIGHTS = np.asarray(
    [
        1.1,   # aspect_ratio
        1.2,   # stroke_count
        2.6,   # loop_closure_ratio (critical for o vs c/u/v/j)
        1.2,   # enclosed_area_norm
        2.8,   # circularity (critical for o vs v/j/l/u)
        2.0,   # angular_sweep_abs
        0.0,   # net_winding (excluded from geom distance so CW/CCW both score well)
        0.6,   # h_crossings
        0.6,   # v_crossings
        0.25,  # start_quad_x
        0.25,  # start_quad_y
        0.25,  # end_quad_x
        0.25,  # end_quad_y
        1.1,   # max_sharp_turn
    ],
    dtype=np.float32,
)


def banded_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray, band: int = 6) -> float:
    """Sakoe-Chiba banded DTW over (N, 9) kinematic sequences (fast CPU loop)."""
    na, nb = int(seq_a.shape[0]), int(seq_b.shape[0])
    if na == 0 or nb == 0:
        return 10.0
    # Weighted pointwise squared Euclidean cost matrix (position + direction + turn).
    # Precomputing cost matrix via NumPy takes ~0.02 ms.
    a_xy = seq_a[:, 0:2]
    b_xy = seq_b[:, 0:2]
    a_dir = seq_a[:, 4:6]
    b_dir = seq_b[:, 4:6]
    a_t = seq_a[:, 6:7]
    b_t = seq_b[:, 6:7]

    d_xy = ((a_xy[:, None, :] - b_xy[None, :, :]) ** 2).sum(axis=2)
    d_dir = ((a_dir[:, None, :] - b_dir[None, :, :]) ** 2).sum(axis=2)
    d_turn = (a_t - b_t.T) ** 2
    cost = (1.3 * d_xy + 0.35 * d_dir + 0.25 * d_turn).astype(np.float64)

    inf = 1e9
    prev = np.full(nb + 1, inf, dtype=np.float64)
    prev[0] = 0.0
    w = max(band, abs(na - nb))
    for i in range(1, na + 1):
        curr = np.full(nb + 1, inf, dtype=np.float64)
        j_lo = max(1, i - w)
        j_hi = min(nb, i + w)
        row_c = cost[i - 1]
        best_prev = inf
        for j in range(j_lo, j_hi + 1):
            p_diag = prev[j - 1]
            p_up = prev[j]
            p_left = curr[j - 1]
            m = p_diag if p_diag <= p_up else p_up
            if p_left < m:
                m = p_left
            curr[j] = row_c[j - 1] + m
        prev = curr
    return float(math.sqrt(max(0.0, prev[nb] / max(1, na))))


def _geom_distance(va: np.ndarray, vb: np.ndarray) -> float:
    diff = (va - vb) * _GEOM_WEIGHTS
    return float(np.sqrt(np.mean(diff * diff)))


class _Prototype:
    __slots__ = ("label", "sub_label", "features", "is_user", "raster_flat", "raster_norm", "raw_strokes")

    def __init__(self, label: str, features: CharacterFeatures, *, is_user: bool, sub_label: str | None = None) -> None:
        self.sub_label = str(sub_label or label)
        self.label = canonical_label(label)
        self.features = features
        self.is_user = bool(is_user)
        rf = features.raster.ravel().astype(np.float32)
        self.raster_flat = rf
        nrm = float(np.linalg.norm(rf))
        self.raster_norm = rf / max(nrm, 1e-6)
        self.raw_strokes = features.raw_strokes


class PersonalPredictor:
    """Fast dual-stream personal recognizer with 1-click Correct & Learn + validation gate."""

    def __init__(
        self,
        *,
        uncertain_threshold: float = 0.42,
        uncertain_margin: float = 0.03,
        storage_path: Path | str | None = None,
    ) -> None:
        self.uncertain_threshold = float(uncertain_threshold)
        self.uncertain_margin = float(uncertain_margin)
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._base_protos: list[_Prototype] = []
        self._user_protos: list[_Prototype] = []
        self._history: list[list[dict[str, Any]]] = []
        self._active_val_acc: float | None = None
        self.preferred_allograph: dict[str, dict[str, int]] = {}
        self.router = LookalikeFamilyRouter()
        self._build_templates()
        if self.storage_path is not None and self.storage_path.is_file():
            self.load(self.storage_path)

    def _build_templates(self) -> None:
        templates = build_default_templates()
        for sub_label, variants in templates.items():
            for strokes in variants:
                feats = extract_character_features(strokes, n=DEFAULT_RESAMPLE_N, trim_hooks=False)
                self._base_protos.append(_Prototype(sub_label, feats, is_user=False, sub_label=sub_label))
        self._rebuild_matrices()

    def record_allograph_preference(self, canonical: str, sub_label: str) -> None:
        c = canonical_label(canonical)
        if not c or not sub_label:
            return
        bucket = self.preferred_allograph.setdefault(c, {})
        bucket[sub_label] = int(bucket.get(sub_label, 0)) + 1

    def _allograph_bonus(self, label: str, sub_label: str) -> float:
        prefs = self.preferred_allograph.get(label)
        if not prefs:
            return 0.0
        total = sum(prefs.values())
        if total <= 0:
            return 0.0
        return 0.025 * (float(prefs.get(sub_label, 0)) / float(total))

    def _rebuild_matrices(self) -> None:
        all_p = self._base_protos + self._user_protos
        self._all_protos = all_p
        if all_p:
            self._raster_mat = np.vstack([p.raster_norm for p in all_p]).astype(np.float32)
            self._geom_mat = np.vstack([p.features.geom_vec for p in all_p]).astype(np.float32)
        else:
            self._raster_mat = np.zeros((0, 1024), dtype=np.float32)
            self._geom_mat = np.zeros((0, 14), dtype=np.float32)

    def predict(
        self,
        raw_strokes: Sequence[Any],
        *,
        top_k: int = 3,
        trim_hooks: bool = True,
        cap_only: bool = False,
    ) -> dict[str, Any]:
        """Predict top-k characters with calibrated confidences in < 10 ms CPU."""
        t0 = time.perf_counter()
        feats = extract_character_features(raw_strokes, n=DEFAULT_RESAMPLE_N, trim_hooks=trim_hooks)
        if not feats.cleaned_strokes or not self._all_protos:
            return {
                "status": "UNCERTAIN",
                "uncertain": True,
                "top_label": None,
                "confidence": 0.0,
                "predictions": [],
                "margin": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "geometry": feats.geometry,
                "removed_hooks": len(feats.removed_hooks),
            }

        # Stream 2 vectorized shortlist across ALL base + user prototypes (~0.05 ms).
        rf = feats.raster.ravel().astype(np.float32)
        r_norm = rf / max(float(np.linalg.norm(rf)), 1e-6)
        raster_cos = np.clip(self._raster_mat @ r_norm, 0.0, 1.0)
        geom_diff = (self._geom_mat - feats.geom_vec[None, :]) * _GEOM_WEIGHTS[None, :]
        geom_dist = np.sqrt(np.mean(geom_diff * geom_diff, axis=1))
        geom_sim = np.exp(-1.7 * geom_dist)
        stream2 = 0.52 * raster_cos + 0.48 * geom_sim

        # Always evaluate exact DTW for top-6 Stream-2 candidates AND all user prototypes.
        n_base = len(self._base_protos)
        top_idx = list(np.argsort(-stream2)[:6])
        eval_indices = set(int(i) for i in top_idx)
        for i in range(n_base, len(self._all_protos)):
            eval_indices.add(i)

        # Compute Stream 1 + Stream 2 fused scores per canonical label (sub-classes compete cleanly, never blur).
        best_by_label: dict[str, dict[str, Any]] = {}
        # Subsample to 16 steps for fast CPU banded DTW (band=3 -> ~110 ops/proto, <3 ms total).
        q_kin = feats.kinematics[::3]
        q_rev = feats.kinematics_reversed[::3]

        for idx in eval_indices:
            p = self._all_protos[idx]
            p_kin = p.features.kinematics[::3]
            d_exact = banded_dtw_distance(q_kin, p_kin, band=3)
            d_inv = banded_dtw_distance(q_rev, p_kin, band=3)
            # Favor user-direction exact match, allow direction-invariant fallback cleanly.
            d_kin = min(d_exact, d_inv * (1.03 if p.is_user else 1.01))
            s_kin = math.exp(-2.8 * d_kin)
            s_ink = float(stream2[idx])

            # Slightly boost personal prototypes & gentle tie-break on writer's habitual allograph.
            user_bonus = 0.14 if p.is_user else 0.0
            pref_bonus = self._allograph_bonus(p.label, p.sub_label)
            raw_score = 0.55 * s_kin + 0.45 * s_ink + user_bonus + pref_bonus

            # Explicit closed-loop sanity prior: strongly separates 'o' from open J/V/U/l.
            if p.label in ("o", "0") and feats.geometry["loop_closure_ratio"] <= 0.24 and feats.geometry["circularity"] >= 0.68:
                raw_score += 0.10
                if p.label == "o" and 0.68 <= feats.geometry["aspect_ratio"] <= 1.32:
                    raw_score += 0.06
            elif p.label in ("J", "j", "V", "v", "U", "u", "l", "1") and feats.geometry["loop_closure_ratio"] <= 0.22 and feats.geometry["circularity"] >= 0.72:
                raw_score -= 0.18

            prev = best_by_label.get(p.label)
            if prev is None or raw_score > prev["score"]:
                best_by_label[p.label] = {
                    "score": raw_score,
                    "s_kin": s_kin,
                    "s_ink": s_ink,
                    "is_user": 1.0 if p.is_user else 0.0,
                    "sub_label": p.sub_label,
                }

        # Softmax calibration into honest probabilities.
        items = sorted(best_by_label.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
        scores = np.asarray([kv[1]["score"] for kv in items], dtype=np.float64)
        scaled = (scores - scores.max()) * 8.5
        exps = np.exp(np.clip(scaled, -40.0, 0.0))
        probs = exps / max(float(exps.sum()), 1e-12)

        preds = []
        for (lbl, info), prob in list(zip(items, probs))[:top_k]:
            preds.append(
                {
                    "label": lbl,
                    "sub_label": info["sub_label"],
                    "confidence": round(float(prob), 4),
                    "score": round(float(info["score"]), 4),
                    "finger_match_pct": int(round(max(0.0, min(1.0, info["s_kin"])) * 100)),
                    "board_shape_pct": int(round(max(0.0, min(1.0, info["s_ink"])) * 100)),
                    "personal": bool(info["is_user"] > 0.5),
                }
            )

        topo = extract_topology_fingerprint(feats.cleaned_strokes)
        kin_dna = extract_kinematic_dna(feats.cleaned_strokes, cap_only=cap_only)
        route_out = self.router.route(topo, kin_dna, [p["label"] for p in preds[:3]])

        top1 = preds[0]["confidence"] if preds else 0.0
        top2 = preds[1]["confidence"] if len(preds) > 1 else 0.0
        margin = top1 - top2
        is_uncertain = (top1 < self.uncertain_threshold) or (len(preds) > 1 and margin < self.uncertain_margin)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "UNCERTAIN" if is_uncertain else "OK",
            "uncertain": is_uncertain,
            "top_label": preds[0]["label"] if preds else None,
            "top_sub_label": preds[0]["sub_label"] if preds else None,
            "confidence": round(float(top1), 4),
            "predictions": preds,
            "margin": round(float(margin), 4),
            "bucket": route_out["bucket"],
            "topology": topo,
            "kinematics": kin_dna,
            "latency_ms": round(float(latency_ms), 2),
            "geometry": feats.geometry,
            "removed_hooks": len(feats.removed_hooks),
            "user_proto_count": len(self._user_protos),
        }

    def _evaluate_protos(self, user_protos: list[_Prototype], val_set: Sequence[tuple[str, Any]]) -> float:
        if not val_set:
            return 0.0
        saved = self._user_protos
        self._user_protos = user_protos
        self._rebuild_matrices()
        try:
            correct = 0
            for lbl, strokes in val_set:
                res = self.predict(strokes, top_k=1)
                if res.get("top_label") == lbl:
                    correct += 1
            return correct / len(val_set)
        finally:
            self._user_protos = saved
            self._rebuild_matrices()

    def correct_and_learn(
        self,
        label: str,
        raw_strokes: Sequence[Any],
        *,
        val_set: Sequence[tuple[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Add a user-confirmed sample with validation gating & rollback snapshot."""
        lbl = str(label or "").strip()
        if not lbl:
            raise ValueError("Correction label must be non-empty")
        feats = extract_character_features(raw_strokes, n=DEFAULT_RESAMPLE_N, trim_hooks=True)
        if not feats.cleaned_strokes:
            return {"ok": False, "promoted": False, "reason": "Empty stroke"}

        cand_proto = _Prototype(lbl, feats, is_user=True)
        cand_protos = [*self._user_protos, cand_proto]

        if val_set:
            before_acc = self._evaluate_protos(self._user_protos, val_set)
            after_acc = self._evaluate_protos(cand_protos, val_set)
            if after_acc + 1e-9 < before_acc:
                return {
                    "ok": True,
                    "promoted": False,
                    "gate_status": "REJECTED_REGRESSION",
                    "before_acc": round(before_acc, 4),
                    "after_acc": round(after_acc, 4),
                    "user_proto_count": len(self._user_protos),
                }
            gate_status = "PROMOTED_VALIDATED"
            self._active_val_acc = after_acc
        else:
            before_acc = None
            after_acc = None
            gate_status = "BOOTSTRAP_ACCEPTED"

        self._history.append(self._serialize_protos(self._user_protos))
        self._user_protos = cand_protos
        self._rebuild_matrices()
        if self.storage_path is not None:
            self.save(self.storage_path)
        return {
            "ok": True,
            "promoted": True,
            "gate_status": gate_status,
            "before_acc": round(before_acc, 4) if before_acc is not None else None,
            "after_acc": round(after_acc, 4) if after_acc is not None else None,
            "user_proto_count": len(self._user_protos),
        }

    def rollback(self) -> bool:
        """Roll back the most recent personal prototype promotion."""
        if not self._history:
            return False
        prev_entries = self._history.pop()
        self._user_protos = self._deserialize_protos(prev_entries)
        self._rebuild_matrices()
        if self.storage_path is not None:
            self.save(self.storage_path)
        return True

    @staticmethod
    def _serialize_protos(protos: list[_Prototype]) -> list[dict[str, Any]]:
        return [
            {
                "label": p.label,
                "strokes": [[[round(float(x), 3), round(float(y), 3)] for x, y in s] for s in p.raw_strokes],
            }
            for p in protos
        ]

    @staticmethod
    def _deserialize_protos(entries: Sequence[dict[str, Any]]) -> list[_Prototype]:
        out: list[_Prototype] = []
        for e in entries:
            lbl = str(e.get("label") or "").strip()
            strokes = e.get("strokes") or []
            if not lbl or not strokes:
                continue
            feats = extract_character_features(strokes, n=DEFAULT_RESAMPLE_N, trim_hooks=True)
            if feats.cleaned_strokes:
                out.append(_Prototype(lbl, feats, is_user=True))
        return out

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "kind": "personal_predictor_prototypes_no_video",
            "active_val_acc": self._active_val_acc,
            "preferred_allograph": self.preferred_allograph,
            "bucket_weights": self.router.export_weights(),
            "prototypes": self._serialize_protos(self._user_protos),
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)

    def load(self, path: Path | str) -> None:
        target = Path(path)
        if not target.is_file():
            return
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        self._active_val_acc = raw.get("active_val_acc")
        if isinstance(raw.get("preferred_allograph"), dict):
            self.preferred_allograph = {
                str(k): {str(sk): int(sv) for sk, sv in v.items()}
                for k, v in raw["preferred_allograph"].items()
                if isinstance(v, dict)
            }
        if isinstance(raw.get("bucket_weights"), dict):
            self.router = LookalikeFamilyRouter(raw["bucket_weights"])
        self._user_protos = self._deserialize_protos(raw.get("prototypes") or [])
        self._rebuild_matrices()
