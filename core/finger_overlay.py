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

    overlay_mode: str = OverlayMode.FULL_SKELETON.value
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
    from core.cap_tracker import circular_hue_diff

    return circular_hue_diff(hue_arr, target_h)


def calibrate_cap_color(
    bgr_frame: np.ndarray | None,
    tip_xy: tuple[float, float] | None,
    palm_scale: float = 0.20,
) -> dict[str, Any]:
    """Sample local HSV & Lab statistics around the active fingertip for Colored Cap Assist."""
    from core.cap_tracker import calibrate_cap_color_patch

    return calibrate_cap_color_patch(bgr_frame, tip_xy, palm_scale=palm_scale)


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
    from core.cap_tracker import detect_colored_cap_roi as _detect_roi

    return _detect_roi(
        bgr_frame,
        tip_xy,
        palm_scale,
        target_color,
        base_roi_px=base_roi_px,
    )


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
    tracking_anchor: str = "stabilized_tip",
    palm_anchor_xy: tuple[float, float] | None = None,
    stabilized_carry: bool = False,
    handedness: str | None = None,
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
                            "is_anchor": is_act and ((j_idx == chain[0]) if tracking_anchor == "whole_hand" else (j_idx == FINGER_LANDMARK_MAP[fname])),
                        })

    anchor_pt = (
        [round(float(palm_anchor_xy[0]), 5), round(float(palm_anchor_xy[1]), 5)]
        if palm_anchor_xy is not None else None
    )
    trimmed_trail = (
        [[round(float(x), 5), round(float(y), 5)] for x, y in trail[-int(st_cfg.trail_length):]]
        if trail and st_cfg.trail_length > 0 else []
    )
    return {
        "mode": st_cfg.overlay_mode,
        "valid": bool(valid),
        "handedness": handedness,
        "active_finger": finger,
        "active_tip_index": active_tip_idx,
        "active_chain_indices": list(active_chain),
        "active_color": active_color,
        "tracking_anchor": str(tracking_anchor or "stabilized_tip"),
        "palm_anchor_xy": anchor_pt,
        "stabilized_carry": bool(stabilized_carry),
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
