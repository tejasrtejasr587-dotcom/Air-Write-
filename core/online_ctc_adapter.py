"""Stage 2 Multi-Writer Online CTC Adapter (optional ONNX Runtime slot).

Extracts arc-length resampled (N=48) 6D scale- and speed-invariant kinematic features
``[dx, dy, sin(theta), cos(theta), norm_speed, pen_up]`` and runs an optional local
``.onnx`` model via ``onnxruntime`` when configured and present on disk.

Zero PyTorch dependency at startup. Honestly returns ``MODEL_NOT_LOADED`` when absent.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DEFAULT_CTC_RESAMPLE_N = 48
DEFAULT_CTC_ALPHABET = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?'-"


def extract_ctc_kinematics_6d(
    strokes: Sequence[Sequence[Sequence[float]]],
    *,
    n: int = DEFAULT_CTC_RESAMPLE_N,
) -> np.ndarray:
    """Return (n, 6) float32 features: [dx, dy, sin(theta), cos(theta), norm_speed, pen_up]."""
    clean_strokes: list[np.ndarray] = []
    for st in strokes or []:
        pts = [(float(p[0]), float(p[1])) for p in st if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))]
        if pts:
            clean_strokes.append(np.asarray(pts, dtype=np.float64))
    if not clean_strokes:
        return np.zeros((n, 6), dtype=np.float32)

    all_pts = np.vstack(clean_strokes)
    span = float(max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]), 1e-6))
    lengths = [float(np.sum(np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1])))) if len(s) > 1 else 0.0 for s in clean_strokes]
    total_len = sum(lengths)
    if total_len <= 1e-8:
        out = np.zeros((n, 6), dtype=np.float32)
        out[:, 5] = 0.0
        return out

    # Allocate arc-length samples proportionally across strokes.
    k = len(clean_strokes)
    alloc = [max(2 if n >= 2 * k else 1, int(round(n * (ln / total_len)))) for ln in lengths]
    while sum(alloc) > n:
        idx = int(np.argmax(alloc))
        if alloc[idx] <= 1:
            break
        alloc[idx] -= 1
    while sum(alloc) < n:
        alloc[int(np.argmax(lengths))] += 1

    res_pts: list[np.ndarray] = []
    pen_up: list[np.ndarray] = []
    for s_idx, (s, m) in enumerate(zip(clean_strokes, alloc)):
        if len(s) == 1 or m == 1:
            r = np.repeat(s[:1], m, axis=0)
        else:
            d = np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1]))
            cum = np.concatenate(([0.0], np.cumsum(d)))
            tot = float(cum[-1])
            if tot <= 1e-8:
                r = np.repeat(s[:1], m, axis=0)
            else:
                ts = np.linspace(0.0, tot, m)
                r = np.column_stack((np.interp(ts, cum, s[:, 0]), np.interp(ts, cum, s[:, 1])))
        res_pts.append(r / span)
        pu = np.zeros(m, dtype=np.float64)
        if s_idx > 0 and m > 0:
            pu[0] = 1.0
        pen_up.append(pu)

    pts = np.vstack(res_pts)[:n]
    pu_arr = np.concatenate(pen_up)[:n]
    diffs = np.zeros_like(pts)
    if n > 1:
        diffs[1:] = pts[1:] - pts[:-1]
        diffs[0] = diffs[1]
    diffs[pu_arr > 0.5] = 0.0
    speeds = np.hypot(diffs[:, 0], diffs[:, 1])
    max_spd = max(float(np.max(speeds)), 1e-6)
    safe = np.where(speeds > 1e-8, speeds, 1.0)
    cos_t = np.where(speeds > 1e-8, diffs[:, 0] / safe, 0.0)
    sin_t = np.where(speeds > 1e-8, diffs[:, 1] / safe, 0.0)

    out = np.zeros((n, 6), dtype=np.float32)
    out[:, 0] = diffs[:, 0].astype(np.float32)
    out[:, 1] = diffs[:, 1].astype(np.float32)
    out[:, 2] = sin_t.astype(np.float32)
    out[:, 3] = cos_t.astype(np.float32)
    out[:, 4] = (speeds / max_spd).astype(np.float32)
    out[:, 5] = pu_arr.astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _ctc_prefix_beam_decode(
    log_probs: np.ndarray,
    alphabet: str = DEFAULT_CTC_ALPHABET,
    *,
    beam_width: int = 8,
    top_k: int = 5,
    blank_idx: int = 0,
) -> list[dict[str, Any]]:
    """Lightweight CTC prefix beam search returning top-k decoded strings & confidences."""
    beams: dict[str, tuple[float, float]] = {"": (0.0, -1e9)}  # (p_blank, p_nonblank)

    def _logadd(a: float, b: float) -> float:
        if a <= -1e8:
            return b
        if b <= -1e8:
            return a
        m = a if a >= b else b
        return m + math.log1p(math.exp(-abs(a - b)))

    t_steps, c_dim = log_probs.shape
    for t in range(t_steps):
        row = log_probs[t]
        next_beams: dict[str, tuple[float, float]] = {}
        top_chars = np.argsort(-row)[: min(c_dim, beam_width + 2)]
        for prefix, (pb, pnb) in beams.items():
            ptot = _logadd(pb, pnb)
            for c_idx in top_chars:
                lp = float(row[int(c_idx)])
                if int(c_idx) == blank_idx:
                    npb, npnb = next_beams.get(prefix, (-1e9, -1e9))
                    next_beams[prefix] = (_logadd(npb, ptot + lp), npnb)
                    continue
                if int(c_idx) - 1 >= len(alphabet):
                    continue
                ch = alphabet[int(c_idx) - 1]
                n_pref = prefix + ch
                if prefix and prefix[-1] == ch:
                    npb, npnb = next_beams.get(n_pref, (-1e9, -1e9))
                    next_beams[n_pref] = (npb, _logadd(npnb, pb + lp))
                    npb2, npnb2 = next_beams.get(prefix, (-1e9, -1e9))
                    next_beams[prefix] = (npb2, _logadd(npnb2, pnb + lp))
                else:
                    npb, npnb = next_beams.get(n_pref, (-1e9, -1e9))
                    next_beams[n_pref] = (npb, _logadd(npnb, ptot + lp))
        beams = dict(
            sorted(next_beams.items(), key=lambda kv: -_logadd(kv[1][0], kv[1][1]))[:beam_width]
        )

    scored = sorted(
        ((pref.strip(), _logadd(pb, pnb)) for pref, (pb, pnb) in beams.items() if pref.strip()),
        key=lambda kv: -kv[1],
    )[:top_k]
    if not scored:
        return []
    max_lp = scored[0][1]
    exps = [math.exp(max(-40.0, lp - max_lp)) for _, lp in scored]
    denom = max(sum(exps), 1e-12)
    return [{"text": txt, "confidence": round(e / denom, 4)} for (txt, _), e in zip(scored, exps)]


class OnlineCTCAdapter:
    """Optional ONNX Runtime inference wrapper for Stage 2 1D-TCN/BiGRU CTC checkpoints."""

    def __init__(self, model_path: str | Path | None = None, alphabet: str = DEFAULT_CTC_ALPHABET) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.alphabet = alphabet
        self._session: Any = None
        self._load_attempted = False
        self._load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self._session is not None
        self._load_attempted = True
        if self.model_path is None or not self.model_path.is_file():
            self._load_error = "No ONNX CTC checkpoint configured"
            return False
        try:
            import onnxruntime as ort  # Lazy import; zero PyTorch required.

            self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            return True
        except Exception as exc:
            self._load_error = f"ONNX load failed: {exc}"
            self._session = None
            return False

    def status(self) -> dict[str, Any]:
        if self.model_path is None or not self.model_path.is_file():
            return {"status": "MODEL_NOT_LOADED", "reason": "No ONNX CTC checkpoint configured"}
        if self._load_attempted and self._session is None:
            return {"status": "MODEL_NOT_LOADED", "reason": self._load_error or "ONNX load failed"}
        if self._session is not None:
            return {"status": "READY", "model_path": str(self.model_path)}
        return {"status": "ONNX_NOT_LOADED", "reason": "Checkpoint configured; lazy load pending"}

    def predict(self, strokes: Sequence[Sequence[Sequence[float]]], *, top_k: int = 5) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {
                "status": "MODEL_NOT_LOADED",
                "reason": self._load_error or "No ONNX CTC checkpoint configured",
                "candidates": [],
            }
        feats = extract_ctc_kinematics_6d(strokes, n=DEFAULT_CTC_RESAMPLE_N)[None, :, :]
        inp_name = self._session.get_inputs()[0].name
        logits = np.asarray(self._session.run(None, {inp_name: feats})[0], dtype=np.float64)
        if logits.ndim == 3:
            logits = logits[0]
        # Log-softmax across vocabulary axis.
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + 1e-12)
        cands = _ctc_prefix_beam_decode(log_probs, self.alphabet, top_k=top_k)
        return {"status": "READY", "reason": "OK", "candidates": cands}
