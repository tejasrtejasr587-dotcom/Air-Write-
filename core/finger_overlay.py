"""Finger-only custom color overlay, pointing-finger detection & colored-cap ROI assist.

Keeps full 21-landmark detection intact internally while isolating visual feedback
onto the active finger's 4-joint bone chain (or tip/multi-color/skeleton modes), and
optionally detects a colored cap inside a palm-scaled ROI centered on the fingertip.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import re
from typing import Any

import numpy as np

from core.dataset.qc import FINGER_LANDMARK_MAP


class OverlayMode(str, Enum):
    FINGER_ONLY = "FINGER_ONLY"
    TIP_ONLY = "TIP_ONLY"
    MULTI_COLOR_FINGERS = "MULTI_COLOR_FINGERS"
    FULL_SKELETON = "FULL_SKELETON"


FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "little": (17, 18, 19, 20),
}

FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

PALM_CHAINS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 5),
    (5, 9),
    (9, 13),
    (13, 17),
    (0, 17),
)

DEFAULT_MULTI_FINGER_COLORS: dict[str, str] = {
    "thumb": "#f97316",
    "index": "#38bdf8",
    "middle": "#22c55e",
    "ring": "#a855f7",
    "little": "#ec4899",
}

PRESET_COLORS: tuple[str, ...] = (
    "#38bdf8",
    "#22c55e",
    "#f97316",
    "#a855f7",
    "#ec4899",
    "#facc15",
    "#ef4444",
    "#14b8a6",
)

HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def validate_hex_color(value: str, default: str = "#38bdf8") -> str:
    txt = str(value or "").strip()
    if HEX_COLOR_RE.fullmatch(txt):
        return txt.lower()
    if value is not None and txt != "":
        raise ValueError(f"Color must be a 6-digit hex code like '#38bdf8', got {value!r}")
    return default


@dataclass(frozen=True)
class FingerStyleConfig:
    """Visual styling and cap-assist settings (numeric bounds UNVALIDATED)."""

    overlay_mode: str = OverlayMode.FINGER_ONLY.value
    finger_color: str = "#38bdf8"
    multi_finger_colors: tuple[str, ...] = tuple(DEFAULT_MULTI_FINGER_COLORS[k] for k in FINGER_ORDER)
    tip_radius: int = 10  # UNVALIDATED
    bone_thickness: int = 3  # UNVALIDATED
    trail_length: int = 16  # UNVALIDATED
    non_active_opacity: float = 0.0  # 0% = hidden by default
    cap_mode: bool = False
    cap_conf_threshold: float = 0.55  # UNVALIDATED
    cap_roi_base_px: int = 48  # UNVALIDATED

    def validate(self) -> "FingerStyleConfig":
        valid_modes = {m.value for m in OverlayMode}
        if self.overlay_mode not in valid_modes:
            raise ValueError(f"overlay_mode must be one of {sorted(valid_modes)}, got {self.overlay_mode!r}")
        validate_hex_color(self.finger_color)
        if len(self.multi_finger_colors) != 5:
            raise ValueError("multi_finger_colors must have exactly 5 hex colors")
        for col in self.multi_finger_colors:
            validate_hex_color(col)
        if not 4 <= int(self.tip_radius) <= 24:
            raise ValueError("tip_radius must be in [4, 24]")
        if not 1 <= int(self.bone_thickness) <= 12:
            raise ValueError("bone_thickness must be in [1, 12]")
        if not 0 <= int(self.trail_length) <= 60:
            raise ValueError("trail_length must be in [0, 60]")
        if not 0.0 <= float(self.non_active_opacity) <= 1.0:
            raise ValueError("non_active_opacity must be in [0.0, 1.0]")
        if not 0.0 < float(self.cap_conf_threshold) <= 1.0:
            raise ValueError("cap_conf_threshold must be in (0.0, 1.0]")
        return self

    def multi_color_map(self) -> dict[str, str]:
        return {name: col for name, col in zip(FINGER_ORDER, self.multi_finger_colors)}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def indicator_style_for_state(pen_state: str, custom_color: str) -> dict[str, Any]:
    """Map pen/tracking state to dynamic ring indicator around fingertip."""
    st = str(pen_state or "HOVER").upper()
    if st == "TRACKING_LOST":
        return {"state": "TRACKING_LOST", "color": "#ef4444", "dash": [], "line_width": 2.5, "halo": False, "show_x": True}
    if st in ("PAUSED", "TRANSIT", "SUSPENDED"):
        return {"state": st, "color": "#f59e0b", "dash": [5, 4], "line_width": 2.5, "halo": False, "show_x": False}
    if st == "WRITING":
        return {"state": "WRITING", "color": custom_color, "dash": [], "line_width": 4.0, "halo": True, "show_x": False}
    return {"state": "HOVER", "color": custom_color, "dash": [], "line_width": 2.0, "halo": False, "show_x": False}


def infer_pointing_finger(detection_or_landmarks: Any) -> dict[str, Any]:
    """Identify which finger is most clearly extended ('Point with Finger to Select')."""
    lm = getattr(detection_or_landmarks, "landmarks", detection_or_landmarks)
    if lm is None:
        return {"status": "unavailable", "finger": None, "reason": "No hand landmarks available."}
    arr = np.asarray(lm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 21 or arr.shape[1] < 2 or not np.isfinite(arr[:, :2]).all():
        return {"status": "invalid", "finger": None, "reason": "Invalid 21-point landmark array."}

    xy = arr[:, :2]
    wrist = xy[0]
    palm = float(np.linalg.norm(xy[9] - wrist))
    if palm <= 1e-6:
        return {"status": "invalid", "finger": None, "reason": "Degenerate palm scale."}

    scores: dict[str, float] = {}
    # Thumb: compare tip-to-index_mcp against base/IP span normalized by palm
    thumb_ext = float(np.linalg.norm(xy[4] - xy[5]) / palm) - 0.15 * float(np.linalg.norm(xy[2] - xy[0]) / palm)
    scores["thumb"] = round(thumb_ext + (0.6 if np.linalg.norm(xy[4] - xy[0]) > np.linalg.norm(xy[3] - xy[0]) else 0.0), 4)
    for finger in ("index", "middle", "ring", "little"):
        mcp, pip, dip, tip = FINGER_CHAINS[finger]
        d_tip = float(np.linalg.norm(xy[tip] - wrist))
        d_pip = float(np.linalg.norm(xy[pip] - wrist))
        d_mcp = float(np.linalg.norm(xy[mcp] - wrist))
        straightness = d_tip / max(d_pip, 1e-6)
        reach = (d_tip - d_mcp) / palm
        scores[finger] = round(straightness + 0.5 * reach, 4)

    best = max(scores, key=lambda k: scores[k])
    sorted_vals = sorted(scores.values(), reverse=True)
    margin = (sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else sorted_vals[0]
    if scores[best] < 0.85:
        return {"status": "ambiguous", "finger": None, "scores": scores, "reason": "No clearly extended pointing finger detected."}
    return {"status": "ok", "finger": best, "confidence": round(min(1.0, max(0.0, margin + 0.5)), 3), "scores": scores}


def _circular_hue_diff(hue_arr: np.ndarray, target_h: float) -> np.ndarray:
    diff = np.abs(hue_arr - target_h)
    return np.minimum(diff, 180.0 - diff)


def calibrate_cap_color(
    bgr_frame: np.ndarray | None,
    tip_xy: tuple[float, float] | None,
    palm_scale: float = 0.20,
) -> dict[str, Any]:
    """Sample local HSV & Lab statistics around the active fingertip for Colored Cap Assist."""
    if bgr_frame is None or tip_xy is None:
        return {"status": "invalid", "reason": "Live camera frame and fingertip required."}
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] < 3:
        return {"status": "invalid", "reason": "Expected 3-channel BGR image."}
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    if not (math.isfinite(tx) and math.isfinite(ty) and 0.0 <= tx <= 1.0 and 0.0 <= ty <= 1.0):
        return {"status": "invalid", "reason": "Fingertip coordinates outside normalized frame."}

    import cv2

    h_img, w_img = bgr_frame.shape[:2]
    cx = int(round(tx * (w_img - 1)))
    cy = int(round(ty * (h_img - 1)))
    half = max(5, min(20, int(round(10.0 * max(palm_scale, 0.08) / 0.20))))
    x0, x1 = max(0, cx - half), min(w_img, cx + half + 1)
    y0, y1 = max(0, cy - half), min(h_img, cy + half + 1)
    patch = bgr_frame[y0:y1, x0:x1]
    if patch.size == 0:
        return {"status": "invalid", "reason": "Empty calibration patch."}

    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    hsv_med = [float(np.median(hsv_patch[:, :, i])) for i in range(3)]
    lab_med = [float(np.median(lab_patch[:, :, i])) for i in range(3)]
    bgr_med = [int(round(float(np.median(patch[:, :, i])))) for i in range(3)]

    h_mad = float(np.median(_circular_hue_diff(hsv_patch[:, :, 0], hsv_med[0])))
    s_mad = float(np.median(np.abs(hsv_patch[:, :, 1] - hsv_med[1])))
    v_mad = float(np.median(np.abs(hsv_patch[:, :, 2] - hsv_med[2])))
    ab_mad = max(
        float(np.median(np.abs(lab_patch[:, :, 1] - lab_med[1]))),
        float(np.median(np.abs(lab_patch[:, :, 2] - lab_med[2]))),
    )

    return {
        "status": "ok",
        "hsv_center": [round(x, 2) for x in hsv_med],
        "lab_center": [round(x, 2) for x in lab_med],
        "hsv_tol": [
            round(max(12.0, min(30.0, 3.0 * h_mad + 12.0)), 2),
            round(max(45.0, min(110.0, 3.0 * s_mad + 45.0)), 2),
            round(max(55.0, min(120.0, 3.0 * v_mad + 55.0)), 2),
        ],
        "lab_tol": round(max(22.0, min(55.0, 3.0 * ab_mad + 22.0)), 2),
        "hex_preview": f"#{bgr_med[2]:02x}{bgr_med[1]:02x}{bgr_med[0]:02x}",
    }


def detect_colored_cap_roi(
    bgr_frame: np.ndarray | None,
    tip_xy: tuple[float, float] | None,
    palm_scale: float,
    target_color: dict[str, Any] | None,
    *,
    base_roi_px: int = 48,
) -> tuple[tuple[float, float] | None, float, list[float] | None]:
    """Detect colored cap blob inside a palm-scaled ROI centered on tip_xy.

    Returns (cap_xy_norm, cap_conf, roi_box_norm). Never raises on empty ROI.
    """
    if bgr_frame is None or tip_xy is None or not target_color or target_color.get("status") != "ok":
        return None, 0.0, None
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    if not (math.isfinite(tx) and math.isfinite(ty)):
        return None, 0.0, None

    import cv2

    h_img, w_img = bgr_frame.shape[:2]
    side = max(24, min(96, int(round(base_roi_px * max(palm_scale, 0.08) / 0.20))))
    half = side // 2
    cx = int(round(max(0.0, min(1.0, tx)) * (w_img - 1)))
    cy = int(round(max(0.0, min(1.0, ty)) * (h_img - 1)))
    x0, x1 = max(0, cx - half), min(w_img, cx + half)
    y0, y1 = max(0, cy - half), min(h_img, cy + half)
    roi_box = [x0 / max(1, w_img), y0 / max(1, h_img), x1 / max(1, w_img), y1 / max(1, h_img)]
    patch = bgr_frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None, 0.0, roi_box

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    hc, sc, vc = [float(v) for v in target_color["hsv_center"]]
    ht, st, vt = [float(v) for v in target_color["hsv_tol"]]
    _, ac, bc = [float(v) for v in target_color["lab_center"]]
    lab_tol = float(target_color.get("lab_tol", 28.0))

    h_ok = _circular_hue_diff(hsv[:, :, 0], hc) <= ht
    s_ok = np.abs(hsv[:, :, 1] - sc) <= st
    v_ok = np.abs(hsv[:, :, 2] - vc) <= vt
    ab_dist = np.sqrt((lab[:, :, 1] - ac) ** 2 + (lab[:, :, 2] - bc) ** 2)
    lab_ok = ab_dist <= lab_tol

    mask = (h_ok & s_ok & v_ok & lab_ok).astype(np.uint8)
    count = int(np.count_nonzero(mask))
    if count < 6:
        return None, 0.0, roi_box

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None, 0.0, roi_box
    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[best_idx, cv2.CC_STAT_AREA])
    if area < 6:
        return None, 0.0, roi_box

    bx_roi, by_roi = float(centroids[best_idx][0]), float(centroids[best_idx][1])
    gx = (x0 + bx_roi) / max(1.0, float(w_img - 1))
    gy = (y0 + by_roi) / max(1.0, float(h_img - 1))
    bw = max(1, int(stats[best_idx, cv2.CC_STAT_WIDTH]))
    bh = max(1, int(stats[best_idx, cv2.CC_STAT_HEIGHT]))
    fill_ratio = float(area / (bw * bh))
    area_ratio = float(area / max(1, patch.shape[0] * patch.shape[1]))
    mean_ab = float(np.mean(ab_dist[labels == best_idx]))
    color_score = max(0.0, 1.0 - mean_ab / max(lab_tol, 1e-6))
    size_score = min(1.0, area_ratio / 0.06)
    conf = round(max(0.0, min(1.0, 0.55 * color_score + 0.30 * size_score + 0.15 * fill_ratio)), 4)
    return (round(float(gx), 6), round(float(gy), 6)), conf, roi_box


def fuse_tip_with_cap(
    mp_tip_xy: tuple[float, float] | None,
    cap_xy: tuple[float, float] | None,
    cap_conf: float,
    *,
    cap_mode: bool = False,
    conf_threshold: float = 0.55,
) -> tuple[tuple[float, float] | None, str]:
    """Use colored-cap centroid when enabled and confident, else fallback cleanly to MediaPipe."""
    if cap_mode and cap_xy is not None and math.isfinite(cap_conf) and cap_conf >= conf_threshold:
        return cap_xy, "cap"
    return mp_tip_xy, "mediapipe"


def build_finger_overlay(
    landmarks: np.ndarray | None,
    *,
    valid: bool,
    pen_state: str,
    active_finger: str = "index",
    style: FingerStyleConfig | None = None,
    trail: list[tuple[float, float]] | None = None,
    tip_xy_override: tuple[float, float] | None = None,
    cap_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic JSON-serializable overlay primitives for UI and tests."""
    st_cfg = (style or FingerStyleConfig()).validate()
    finger = active_finger if active_finger in FINGER_CHAINS else "index"
    active_chain = FINGER_CHAINS[finger]
    active_tip_idx = FINGER_LANDMARK_MAP[finger]

    multi_map = st_cfg.multi_color_map()
    active_color = multi_map[finger] if st_cfg.overlay_mode == OverlayMode.MULTI_COLOR_FINGERS.value else st_cfg.finger_color
    ring = indicator_style_for_state(pen_state if valid else "TRACKING_LOST", active_color)

    bone_segments: list[dict[str, Any]] = []
    joints: list[dict[str, Any]] = []
    resolved_tip: list[float] | None = list(tip_xy_override) if tip_xy_override is not None else None

    if valid and landmarks is not None:
        arr = np.asarray(landmarks, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 21 and arr.shape[1] >= 2 and np.isfinite(arr[:, :2]).all():
            xy = arr[:, :2]
            if resolved_tip is None:
                resolved_tip = [round(float(xy[active_tip_idx, 0]), 5), round(float(xy[active_tip_idx, 1]), 5)]

            mode = st_cfg.overlay_mode
            if mode == OverlayMode.TIP_ONLY.value:
                pass
            elif mode == OverlayMode.FINGER_ONLY.value:
                for a, b in zip(active_chain, active_chain[1:]):
                    bone_segments.append({
                        "finger": finger,
                        "indices": [a, b],
                        "p0": [round(float(xy[a, 0]), 5), round(float(xy[a, 1]), 5)],
                        "p1": [round(float(xy[b, 0]), 5), round(float(xy[b, 1]), 5)],
                        "color": active_color,
                        "opacity": 1.0,
                        "width": int(st_cfg.bone_thickness),
                        "is_active": True,
                    })
                for j_idx in active_chain:
                    joints.append({
                        "index": j_idx,
                        "finger": finger,
                        "xy": [round(float(xy[j_idx, 0]), 5), round(float(xy[j_idx, 1]), 5)],
                        "color": active_color,
                        "opacity": 1.0,
                        "is_tip": j_idx == active_tip_idx,
                    })
                if st_cfg.non_active_opacity > 0.0:
                    op = round(float(st_cfg.non_active_opacity), 3)
                    for fname, chain in FINGER_CHAINS.items():
                        if fname == finger:
                            continue
                        for a, b in zip(chain, chain[1:]):
                            bone_segments.append({
                                "finger": fname,
                                "indices": [a, b],
                                "p0": [round(float(xy[a, 0]), 5), round(float(xy[a, 1]), 5)],
                                "p1": [round(float(xy[b, 0]), 5), round(float(xy[b, 1]), 5)],
                                "color": "#94a3b8",
                                "opacity": op,
                                "width": max(1, int(st_cfg.bone_thickness) - 1),
                                "is_active": False,
                            })
                    for a, b in PALM_CHAINS:
                        bone_segments.append({
                            "finger": "palm",
                            "indices": [a, b],
                            "p0": [round(float(xy[a, 0]), 5), round(float(xy[a, 1]), 5)],
                            "p1": [round(float(xy[b, 0]), 5), round(float(xy[b, 1]), 5)],
                            "color": "#94a3b8",
                            "opacity": op,
                            "width": max(1, int(st_cfg.bone_thickness) - 1),
                            "is_active": False,
                        })
            else:
                # MULTI_COLOR_FINGERS or FULL_SKELETON
                for a, b in PALM_CHAINS:
                    bone_segments.append({
                        "finger": "palm",
                        "indices": [a, b],
                        "p0": [round(float(xy[a, 0]), 5), round(float(xy[a, 1]), 5)],
                        "p1": [round(float(xy[b, 0]), 5), round(float(xy[b, 1]), 5)],
                        "color": "#64748b",
                        "opacity": 0.65 if mode == OverlayMode.FULL_SKELETON.value else max(0.35, float(st_cfg.non_active_opacity)),
                        "width": max(1, int(st_cfg.bone_thickness) - 1),
                        "is_active": False,
                    })
                for fname, chain in FINGER_CHAINS.items():
                    is_act = fname == finger
                    fcol = multi_map[fname] if mode == OverlayMode.MULTI_COLOR_FINGERS.value else (active_color if is_act else "#64748b")
                    for a, b in zip(chain, chain[1:]):
                        bone_segments.append({
                            "finger": fname,
                            "indices": [a, b],
                            "p0": [round(float(xy[a, 0]), 5), round(float(xy[a, 1]), 5)],
                            "p1": [round(float(xy[b, 0]), 5), round(float(xy[b, 1]), 5)],
                            "color": fcol,
                            "opacity": 1.0 if (is_act or mode == OverlayMode.MULTI_COLOR_FINGERS.value) else max(0.45, float(st_cfg.non_active_opacity)),
                            "width": int(st_cfg.bone_thickness) + (1 if is_act else 0),
                            "is_active": is_act,
                        })
                    for j_idx in chain:
                        joints.append({
                            "index": j_idx,
                            "finger": fname,
                            "xy": [round(float(xy[j_idx, 0]), 5), round(float(xy[j_idx, 1]), 5)],
                            "color": fcol,
                            "opacity": 1.0 if (is_act or mode == OverlayMode.MULTI_COLOR_FINGERS.value) else 0.7,
                            "is_tip": j_idx == FINGER_LANDMARK_MAP[fname],
                        })

    trimmed_trail = (
        [[round(float(x), 5), round(float(y), 5)] for x, y in trail[-int(st_cfg.trail_length):]]
        if trail and st_cfg.trail_length > 0 else []
    )
    return {
        "mode": st_cfg.overlay_mode,
        "valid": bool(valid),
        "active_finger": finger,
        "active_tip_index": active_tip_idx,
        "active_chain_indices": list(active_chain),
        "active_color": active_color,
        "tip_radius": int(st_cfg.tip_radius),
        "bone_thickness": int(st_cfg.bone_thickness),
        "non_active_opacity": float(st_cfg.non_active_opacity),
        "ring_style": ring,
        "tip_xy": resolved_tip,
        "bone_segments": bone_segments,
        "joints": joints,
        "trail": trimmed_trail,
        "cap": cap_info or {"enabled": st_cfg.cap_mode, "xy": None, "conf": 0.0, "source": "mediapipe", "roi_box": None},
    }
