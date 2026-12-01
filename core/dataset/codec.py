"""Compact binary session codec (schema_version=2) and vectorized kinematics.

Implements:
- Fixed-point int16 landmark quantization (scale=10000.0, max coord error <= 5e-5)
- Modular uint16 temporal deltas + ZigZag encoding + 2-plane byte splitting
- Monotonic timestamp packing (t0_monotonic float64 + dt_us uint64)
- Packed validity and finite-coordinate bitmasks
- Vectorized landmark velocity with strict 0.0 masking across invalid frames/breaks
"""
from __future__ import annotations

from typing import Any

import numpy as np

COORD_QUANT_SCALE = 10000.0
WORLD_QUANT_SCALE = 10000.0
PEN_INK_CODE = np.uint8(1)
PEN_TRANSIT_CODE = np.uint8(0)


def zigzag_encode_int16(diff_s: np.ndarray) -> np.ndarray:
    """Bijectively map signed int16 values into unsigned uint16 (small magnitudes near 0)."""
    d32 = np.asarray(diff_s, dtype=np.int16).astype(np.int32)
    return ((d32 << 1) ^ (d32 >> 15)).astype(np.uint16)


def zigzag_decode_uint16(zz: np.ndarray) -> np.ndarray:
    """Invert zigzag_encode_int16 bit-for-bit back to signed int16."""
    z32 = np.asarray(zz, dtype=np.uint16).astype(np.int32)
    return ((z32 >> 1) ^ (-(z32 & 1))).astype(np.int16)


def choose_quant_scale(arr: np.ndarray, default_scale: float = COORD_QUANT_SCALE) -> float:
    """Choose a fixed-point int16 scale that avoids clipping on out-of-range coordinates."""
    vals = np.asarray(arr, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return float(default_scale)
    max_abs = float(np.max(np.abs(finite)))
    if max_abs * float(default_scale) > 32767.0 and max_abs > 0.0:
        return 32767.0 / max_abs
    return float(default_scale)


def encode_landmarks_v2(
    landmarks: np.ndarray,
    *,
    scale: float = COORD_QUANT_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize (T, 21, 3) float landmarks into byte-split temporal ZigZag planes."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (21, 3):
        raise ValueError(f"Expected landmarks shape (T, 21, 3), got {arr.shape}")
    t_len = int(arr.shape[0])
    if t_len == 0:
        return np.zeros((2, 0, 21, 3), dtype=np.uint8), np.zeros((0,), dtype=np.uint8)

    finite_mask = np.isfinite(arr)
    finite_bits = np.packbits(finite_mask.reshape(-1))
    safe = np.where(finite_mask, arr, np.float32(0.0)).astype(np.float64)
    q = np.clip(np.rint(safe * float(scale)), -32768.0, 32767.0).astype(np.int16)

    u = q.view(np.uint16)
    du = np.empty_like(u)
    du[0] = u[0]
    if t_len > 1:
        du[1:] = u[1:] - u[:-1]

    zz = zigzag_encode_int16(du.view(np.int16))
    hi = (zz >> 8).astype(np.uint8)
    lo = (zz & np.uint16(0x00FF)).astype(np.uint8)
    bp = np.stack([hi, lo], axis=0)
    return bp, finite_bits


def decode_landmarks_v2(
    bp: np.ndarray,
    finite_bits: np.ndarray,
    *,
    scale: float = COORD_QUANT_SCALE,
) -> np.ndarray:
    """Invert encode_landmarks_v2 back into (T, 21, 3) float32 landmarks with exact NaNs."""
    bp_arr = np.asarray(bp, dtype=np.uint8)
    if bp_arr.ndim != 4 or bp_arr.shape[0] != 2 or bp_arr.shape[2:] != (21, 3):
        raise ValueError(f"Invalid landmarks byte-plane shape: {bp_arr.shape}")
    t_len = int(bp_arr.shape[1])
    if t_len == 0:
        return np.zeros((0, 21, 3), dtype=np.float32)

    zz = (bp_arr[0].astype(np.uint16) << np.uint16(8)) | bp_arr[1].astype(np.uint16)
    diff_s = zigzag_decode_uint16(zz)
    du = diff_s.view(np.uint16)
    u = np.cumsum(du.astype(np.uint32), axis=0).astype(np.uint16)
    q = u.view(np.int16)
    out = (q.astype(np.float64) / float(scale)).astype(np.float32)

    bits_arr = np.asarray(finite_bits, dtype=np.uint8)
    finite_mask = np.unpackbits(bits_arr, count=out.size).astype(np.bool_).reshape(out.shape)
    return np.where(finite_mask, out, np.float32(np.nan))


def encode_timestamps_v2(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode monotonic float64 seconds into t0_monotonic (float64) + dt_us (uint64)."""
    t64 = np.asarray(t, dtype=np.float64)
    if t64.size == 0:
        return np.array([0.0], dtype=np.float64), np.zeros((0,), dtype=np.uint64)
    t0 = float(t64[0])
    dt_us = np.rint(np.maximum(0.0, (t64 - t0) * 1_000_000.0)).astype(np.uint64)
    return np.array([t0], dtype=np.float64), dt_us


def decode_timestamps_v2(t0_arr: np.ndarray, dt_us: np.ndarray) -> np.ndarray:
    """Reconstruct float64 timestamps from t0_monotonic + dt_us."""
    dt = np.asarray(dt_us, dtype=np.uint64)
    if dt.size == 0:
        return np.zeros((0,), dtype=np.float64)
    t0 = float(np.asarray(t0_arr, dtype=np.float64).reshape(-1)[0])
    return t0 + dt.astype(np.float64) * 1e-6


def _encode_string_table(values: np.ndarray, *, sep_vocab: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """Pack low-cardinality per-frame string vector into vocab + uint8/uint16 indices."""
    strs = [str(v) for v in values]
    vocab: list[str] = list(sep_vocab) if sep_vocab is not None else []
    idx_map: dict[str, int] = {s: i for i, s in enumerate(vocab)}
    codes = np.empty(len(strs), dtype=np.uint16)
    for i, s in enumerate(strs):
        code = idx_map.get(s)
        if code is None:
            code = len(vocab)
            vocab.append(s)
            idx_map[s] = code
        codes[i] = code
    return vocab, (codes.astype(np.uint8) if len(vocab) <= 255 else codes)


def _decode_string_table(vocab: list[str] | np.ndarray, codes: np.ndarray, *, dtype: str) -> np.ndarray:
    c = np.asarray(codes)
    if c.size == 0:
        return np.zeros((0,), dtype=dtype)
    v = [str(x) for x in vocab]
    return np.asarray([v[int(i)] for i in c], dtype=dtype)


def encode_session_v2(session: Any) -> dict[str, np.ndarray]:
    """Encode a normalized DatasetSession into compact schema_version=2 NPZ arrays."""
    t0_arr, dt_us = encode_timestamps_v2(session.t)
    coord_scale = choose_quant_scale(session.landmarks_raw, COORD_QUANT_SCALE)
    lm_bp, lm_fin = encode_landmarks_v2(session.landmarks_raw, scale=coord_scale)
    n = int(session.num_frames)

    hand_vocab, hand_codes = _encode_string_table(session.handedness)
    reason_vocab, reason_codes = _encode_string_table(session.invalid_reason)
    flag_bits = (
        np.asarray(session.tracking_valid, dtype=np.uint16)
        | ((np.asarray(session.pen_state) == "INK").astype(np.uint16) << np.uint16(1))
    )
    meta_codes = np.stack(
        [flag_bits, hand_codes.astype(np.uint16), reason_codes.astype(np.uint16)],
        axis=0,
    )
    max_code = int(meta_codes.max()) if meta_codes.size else 0
    if max_code <= 255:
        meta_codes = meta_codes.astype(np.uint8)

    conf_q = np.clip(
        np.rint(np.where(np.isfinite(session.confidence), session.confidence, 0.0) * 10000.0),
        0.0,
        10000.0,
    ).astype(np.uint16)
    scalars = (
        np.stack([
            np.asarray(session.frame_age_ms, dtype=np.float32),
            np.asarray(session.measured_fps, dtype=np.float32),
            np.asarray(session.seconds_since_rest, dtype=np.float32),
            np.asarray(session.trigger_signal, dtype=np.float32),
        ], axis=0)
        if n > 0 else np.zeros((4, 0), dtype=np.float32)
    )
    world_scale = (
        choose_quant_scale(session.world_landmarks, WORLD_QUANT_SCALE)
        if session.world_landmarks is not None
        else float(WORLD_QUANT_SCALE)
    )
    vocab_packed = np.asarray([*hand_vocab, *reason_vocab], dtype="U32") if (hand_vocab or reason_vocab) else np.zeros((0,), dtype="U32")
    header = np.array([
        2.0,
        float(n),
        float(coord_scale),
        float(world_scale),
        float(t0_arr[0]),
        float(len(hand_vocab)),
    ], dtype=np.float64)

    arrays: dict[str, np.ndarray] = {
        "v2_header": header,
        "v2_dt_us": dt_us,
        "v2_scalars": scalars,
        "v2_landmarks_bp": lm_bp,
        "v2_landmarks_finite_bits": lm_fin,
        "v2_meta_codes": meta_codes,
        "v2_vocab": vocab_packed,
        "v2_confidence_q": conf_q,
    }
    if session.world_landmarks is not None:
        wl_bp, wl_fin = encode_landmarks_v2(session.world_landmarks, scale=world_scale)
        arrays["v2_world_bp"] = wl_bp
        arrays["v2_world_finite_bits"] = wl_fin
    if session.cap_xy is not None and session.cap_conf is not None:
        arrays["v2_cap_xy"] = np.asarray(session.cap_xy, dtype=np.float32)
        c_arr = np.asarray(session.cap_conf, dtype=np.float32)
        c_clean = np.where(np.isfinite(c_arr), c_arr, np.float32(0.0))
        arrays["v2_cap_conf_q"] = np.clip(np.rint(c_clean * 255.0), 0.0, 255.0).astype(np.uint8)
    if getattr(session, "tracking_mode_frame", None) is not None:
        tm_vocab, tm_codes = _encode_string_table(session.tracking_mode_frame)
        arrays["v2_track_mode_vocab"] = np.asarray(tm_vocab, dtype="U20") if tm_vocab else np.zeros((0,), dtype="U20")
        arrays["v2_track_mode_codes"] = tm_codes
    if getattr(session, "tracking_source", None) is not None:
        ts_vocab, ts_codes = _encode_string_table(session.tracking_source)
        arrays["v2_track_src_vocab"] = np.asarray(ts_vocab, dtype="U20") if ts_vocab else np.zeros((0,), dtype="U20")
        arrays["v2_track_src_codes"] = ts_codes
    return arrays


def decode_session_v2(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray | None]:
    """Decode compact v2 NPZ arrays back into canonical session array dict."""
    if "v2_header" in arrays:
        hdr = np.asarray(arrays["v2_header"], dtype=np.float64)
        n = int(hdr[1])
        coord_scale = float(hdr[2])
        world_scale = float(hdr[3])
        t0_arr = np.array([float(hdr[4])], dtype=np.float64)
        hand_vocab_len = int(hdr[5])
        t = decode_timestamps_v2(t0_arr, arrays["v2_dt_us"])
        landmarks_raw = decode_landmarks_v2(
            arrays["v2_landmarks_bp"], arrays["v2_landmarks_finite_bits"], scale=coord_scale
        )
        mc = np.asarray(arrays["v2_meta_codes"])
        vocab_all = [str(x) for x in arrays["v2_vocab"]]
        hand_vocab = vocab_all[:hand_vocab_len]
        reason_vocab = vocab_all[hand_vocab_len:]
        if n > 0:
            flags = mc[0].astype(np.uint16)
            tracking_valid = (flags & np.uint16(1)) != 0
            pen_is_ink = (flags & np.uint16(2)) != 0
            pen_state = np.where(pen_is_ink, "INK", "TRANSIT").astype("U8")
            handedness = _decode_string_table(hand_vocab, mc[1], dtype="U8")
            invalid_reason = _decode_string_table(reason_vocab, mc[2], dtype="U20")
        else:
            tracking_valid = np.zeros((0,), dtype=np.bool_)
            pen_state = np.zeros((0,), dtype="U8")
            handedness = np.zeros((0,), dtype="U8")
            invalid_reason = np.zeros((0,), dtype="U20")
        sc = np.asarray(arrays["v2_scalars"], dtype=np.float32)
        frame_age_ms = sc[0] if sc.shape[1] else np.zeros((0,), dtype=np.float32)
        measured_fps = sc[1] if sc.shape[1] else np.zeros((0,), dtype=np.float32)
        seconds_since_rest = sc[2] if sc.shape[1] else np.zeros((0,), dtype=np.float32)
        trigger_signal = sc[3] if sc.shape[1] else np.zeros((0,), dtype=np.float32)
        confidence = (np.asarray(arrays["v2_confidence_q"], dtype=np.float32) / np.float32(10000.0)).astype(np.float32)
        world_landmarks = (
            decode_landmarks_v2(arrays["v2_world_bp"], arrays["v2_world_finite_bits"], scale=world_scale)
            if ("v2_world_bp" in arrays and "v2_world_finite_bits" in arrays) else None
        )
        return {
            "t": t,
            "frame_age_ms": frame_age_ms,
            "measured_fps": measured_fps,
            "seconds_since_rest": seconds_since_rest,
            "landmarks_raw": landmarks_raw,
            "world_landmarks": world_landmarks,
            "handedness": handedness,
            "confidence": confidence,
            "tracking_valid": tracking_valid,
            "invalid_reason": invalid_reason,
            "trigger_signal": trigger_signal,
            "pen_state": pen_state,
            "cap_xy": arrays.get("v2_cap_xy"),
            "cap_conf": (
                (np.asarray(arrays["v2_cap_conf_q"], dtype=np.float32) / np.float32(255.0)).astype(np.float32)
                if "v2_cap_conf_q" in arrays else arrays.get("v2_cap_conf")
            ),
            "tracking_mode_frame": (
                _decode_string_table(arrays["v2_track_mode_vocab"], arrays["v2_track_mode_codes"], dtype="U20")
                if ("v2_track_mode_vocab" in arrays and "v2_track_mode_codes" in arrays) else None
            ),
            "tracking_source": (
                _decode_string_table(arrays["v2_track_src_vocab"], arrays["v2_track_src_codes"], dtype="U20")
                if ("v2_track_src_vocab" in arrays and "v2_track_src_codes" in arrays) else None
            ),
        }

    # Legacy earlier v2 key layout fallback
    n = int(np.asarray(arrays["v2_n_frames"]).reshape(-1)[0])
    coord_scale = float(np.asarray(arrays.get("v2_coord_scale", [COORD_QUANT_SCALE])).reshape(-1)[0])
    world_scale = float(np.asarray(arrays.get("v2_world_scale", [WORLD_QUANT_SCALE])).reshape(-1)[0])
    t = decode_timestamps_v2(arrays["v2_t0_monotonic"], arrays["v2_dt_us"])
    landmarks_raw = decode_landmarks_v2(
        arrays["v2_landmarks_bp"], arrays["v2_landmarks_finite_bits"], scale=coord_scale
    )
    tracking_valid = (
        np.unpackbits(np.asarray(arrays["v2_tracking_valid_bits"], dtype=np.uint8), count=n).astype(np.bool_)
        if n > 0 else np.zeros((0,), dtype=np.bool_)
    )
    pen_is_ink = (
        np.unpackbits(np.asarray(arrays["v2_pen_bits"], dtype=np.uint8), count=n).astype(np.bool_)
        if n > 0 else np.zeros((0,), dtype=np.bool_)
    )
    pen_state = (
        np.where(pen_is_ink, "INK", "TRANSIT").astype("U8")
        if n > 0 else np.zeros((0,), dtype="U8")
    )
    handedness = _decode_string_table(
        arrays["v2_handedness_vocab"], arrays["v2_handedness_codes"], dtype="U8"
    )
    invalid_reason = _decode_string_table(
        arrays["v2_reason_vocab"], arrays["v2_reason_codes"], dtype="U20"
    )
    confidence = (np.asarray(arrays["v2_confidence_q"], dtype=np.float32) / np.float32(10000.0)).astype(np.float32)

    world_landmarks = None
    if "v2_world_bp" in arrays and "v2_world_finite_bits" in arrays:
        world_landmarks = decode_landmarks_v2(
            arrays["v2_world_bp"], arrays["v2_world_finite_bits"], scale=world_scale
        )

    return {
        "t": t,
        "frame_age_ms": np.asarray(arrays["v2_frame_age_ms"], dtype=np.float32),
        "measured_fps": np.asarray(arrays["v2_measured_fps"], dtype=np.float32),
        "seconds_since_rest": np.asarray(arrays["v2_seconds_since_rest"], dtype=np.float32),
        "landmarks_raw": landmarks_raw,
        "world_landmarks": world_landmarks,
        "handedness": handedness,
        "confidence": confidence,
        "tracking_valid": tracking_valid,
        "invalid_reason": invalid_reason,
        "trigger_signal": np.asarray(arrays["v2_trigger_signal"], dtype=np.float32),
        "pen_state": pen_state,
        "cap_xy": arrays.get("v2_cap_xy"),
        "cap_conf": arrays.get("v2_cap_conf"),
    }


def extract_npz_summary(npz_obj: Any) -> tuple[int, int, float]:
    """Read (num_frames, valid_frames, duration_s) from either v1 or v2 NPZ without decoding landmarks."""
    files = set(getattr(npz_obj, "files", ()))
    if "v2_header" in files:
        hdr = np.asarray(npz_obj["v2_header"], dtype=np.float64)
        n = int(hdr[1])
        if n == 0:
            return 0, 0, 0.0
        dt_us = np.asarray(npz_obj["v2_dt_us"], dtype=np.uint64)
        duration_s = float(dt_us[-1] - dt_us[0]) * 1e-6 if dt_us.size >= 2 else 0.0
        mc = np.asarray(npz_obj["v2_meta_codes"])
        valid_arr = (mc[0] & 1) != 0
        return n, int(np.count_nonzero(valid_arr)), duration_s
    if "v2_n_frames" in files:
        n = int(np.asarray(npz_obj["v2_n_frames"]).reshape(-1)[0])
        if n == 0:
            return 0, 0, 0.0
        dt_us = np.asarray(npz_obj["v2_dt_us"], dtype=np.uint64)
        duration_s = float(dt_us[-1] - dt_us[0]) * 1e-6 if dt_us.size >= 2 else 0.0
        valid_bits = np.asarray(npz_obj["v2_tracking_valid_bits"], dtype=np.uint8)
        valid_arr = np.unpackbits(valid_bits, count=n).astype(np.bool_)
        return n, int(np.count_nonzero(valid_arr)), duration_s

    t_arr = npz_obj["t"]
    valid_arr = npz_obj["tracking_valid"]
    duration_s = float(t_arr[-1] - t_arr[0]) if t_arr.size >= 2 else 0.0
    return int(t_arr.shape[0]), int(np.count_nonzero(valid_arr)), duration_s


def compute_landmark_velocity(
    landmarks: np.ndarray,
    t: np.ndarray,
    tracking_valid: np.ndarray,
    *,
    segment_ids: np.ndarray | None = None,
    break_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute vectorized (T, 21, 3) landmark velocity, strictly 0.0 across invalid frames/breaks."""
    lm = np.asarray(landmarks, dtype=np.float64)
    t64 = np.asarray(t, dtype=np.float64)
    valid = np.asarray(tracking_valid, dtype=np.bool_)
    if lm.ndim != 3:
        raise ValueError(f"Expected landmarks rank 3 (T, K, 3), got {lm.shape}")
    t_len = int(lm.shape[0])
    vel = np.zeros_like(lm, dtype=np.float32)
    if t_len <= 1:
        return vel

    dt = np.diff(t64)
    pair_ok = (valid[1:] & valid[:-1]) & np.isfinite(dt) & (dt > 1e-9)
    if segment_ids is not None:
        seg = np.asarray(segment_ids)
        pair_ok = pair_ok & (seg[1:] == seg[:-1])
    if break_mask is not None:
        brk = np.asarray(break_mask, dtype=np.bool_)
        pair_ok = pair_ok & (~brk[1:])

    safe_dt = np.where(pair_ok, dt, 1.0)[:, None, None]
    finite_pair = np.isfinite(lm[1:]) & np.isfinite(lm[:-1]) & pair_ok[:, None, None]
    diff = np.where(finite_pair, lm[1:] - lm[:-1], 0.0)
    step_vel = np.where(finite_pair, diff / safe_dt, 0.0)
    vel[1:] = step_vel.astype(np.float32)
    return vel
