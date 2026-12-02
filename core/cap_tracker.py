"""3-mode tracking definitions and colored marker-cap detector/tracker.

Supports:
- Tracking modes: LOCKED_HAND (default, alias HAND), ANYONE_HAND, COLOR_CAP_FINGER
- Cap strategies: CAP_HYBRID (hand skeleton + palm-scaled cap ROI fusion) and
  CAP_ONLY (HSV+Lab connected-components cap tracking without requiring hand skeleton)
- Preset targets (green/blue/red/yellow/orange/magenta) and trimmed 15x15 click calibration
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from airwrite.config import (
    CAP_ASSIST_STRATEGIES,
    TRACKING_MODES,
    normalize_cap_strategy,
    normalize_tracking_mode,
)
from airwrite.tracker import Detection, Reason, TrackResult

# Heuristic HSV (OpenCV H:[0..179], S,V:[0..255]) & Lab defaults for colored marker caps.
# Numeric tolerances are UNVALIDATED starting defaults for indoor lighting variation.
_RAW_CAP_PRESETS: dict[str, dict[str, Any]] = {
    "green_cap": {
        "preset_id": "green_cap",
        "label": "Green Cap",
        "hex_preview": "#22c55e",
        "hsv_center": [60.0, 209.0, 220.0],
        "lab_center": [197.0, 55.0, 197.0],
        "hsv_tol": [20.0, 130.0, 145.0],
        "lab_tol": 56.0,
    },
    "blue_cap": {
        "preset_id": "blue_cap",
        "label": "Blue Cap",
        "hex_preview": "#2563eb",
        "hsv_center": [108.0, 222.0, 235.0],
        "lab_center": [124.0, 152.0, 59.0],
        "hsv_tol": [18.0, 130.0, 145.0],
        "lab_tol": 56.0,
    },
    "red_cap": {
        "preset_id": "red_cap",
        "label": "Red Cap",
        "hex_preview": "#ef4444",
        "hsv_center": [0.0, 222.0, 235.0],
        "lab_center": [128.0, 200.0, 182.0],
        "hsv_tol": [14.0, 130.0, 145.0],
        "lab_tol": 56.0,
    },
    "yellow_cap": {
        "preset_id": "yellow_cap",
        "label": "Yellow Cap",
        "hex_preview": "#eab308",
        "hsv_center": [29.0, 233.0, 235.0],
        "lab_center": [227.0, 110.0, 214.0],
        "hsv_tol": [14.0, 125.0, 135.0],
        "lab_tol": 52.0,
    },
    "orange_cap": {
        "preset_id": "orange_cap",
        "label": "Orange Cap",
        "hex_preview": "#f97316",
        "hsv_center": [16.0, 234.0, 245.0],
        "lab_center": [174.0, 161.0, 199.0],
        "hsv_tol": [12.0, 125.0, 140.0],
        "lab_tol": 52.0,
    },
    "magenta_cap": {
        "preset_id": "magenta_cap",
        "label": "Magenta Cap",
        "hex_preview": "#ec4899",
        "hsv_center": [152.0, 201.0, 235.0],
        "lab_center": [146.0, 212.0, 82.0],
        "hsv_tol": [16.0, 130.0, 145.0],
        "lab_tol": 56.0,
    },
}

CAP_COLOR_PRESETS: dict[str, dict[str, Any]] = {
    k: {
        "status": "ok",
        "min_area_px": 25,
        "max_area_px": 12000,
        "min_solidity": 0.45,
        **v,
    }
    for k, v in _RAW_CAP_PRESETS.items()
}


def preset_cap_target(preset_id: str) -> dict[str, Any]:
    """Return a validated cap target payload for a named preset."""
    key = str(preset_id or "").strip().lower()
    if key not in CAP_COLOR_PRESETS:
        raise ValueError(f"Unknown cap_color_preset: {preset_id!r}")
    return deepcopy(CAP_COLOR_PRESETS[key])


def list_cap_presets() -> list[dict[str, str]]:
    """Lightweight JSON-serializable summary of cap color presets for UI."""
    return [
        {
            "id": p["preset_id"],
            "label": p["label"],
            "hex": p["hex_preview"],
        }
        for p in CAP_COLOR_PRESETS.values()
    ]


@dataclass
class CapColorProfile:
    """Structured colored-cap calibration profile."""

    hsv_center: list[float]
    lab_center: list[float]
    hsv_tol: list[float]
    lab_tol: float
    hex_preview: str
    status: str = "ok"
    preset_id: str | None = None
    strategy: str = "CAP_HYBRID"
    conf_threshold: float = 0.55
    min_area_px: int = 25
    max_area_px: int = 12000
    min_solidity: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CapColorProfile":
        return cls(
            hsv_center=[float(x) for x in data["hsv_center"]],
            lab_center=[float(x) for x in data["lab_center"]],
            hsv_tol=[float(x) for x in data["hsv_tol"]],
            lab_tol=float(data.get("lab_tol", 32.0)),
            hex_preview=str(data.get("hex_preview", "#22c55e")),
            status=str(data.get("status", "ok")),
            preset_id=data.get("preset_id"),
            strategy=normalize_cap_strategy(data.get("strategy", "CAP_HYBRID")),
            conf_threshold=float(data.get("conf_threshold", 0.55)),
            min_area_px=int(data.get("min_area_px", 25)),
            max_area_px=int(data.get("max_area_px", 12000)),
            min_solidity=float(data.get("min_solidity", 0.45)),
        )


def circular_hue_diff(hue_arr: np.ndarray, target_h: float) -> np.ndarray:
    """Shortest distance around the OpenCV [0, 180) hue circle."""
    diff = np.abs(hue_arr - target_h)
    return np.minimum(diff, 180.0 - diff)


def calibrate_cap_color_patch(
    bgr_frame: np.ndarray | None,
    tip_xy: tuple[float, float] | None,
    palm_scale: float = 0.20,
    *,
    patch_half: int | None = None,
) -> dict[str, Any]:
    """Sample trimmed HSV & Lab statistics around a normalized point (default ~15x15 or palm-scaled)."""
    if bgr_frame is None or tip_xy is None:
        return {"status": "invalid", "reason": "Live camera frame and target point required."}
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] < 3:
        return {"status": "invalid", "reason": "Expected 3-channel BGR image."}
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    if not (math.isfinite(tx) and math.isfinite(ty) and 0.0 <= tx <= 1.0 and 0.0 <= ty <= 1.0):
        return {"status": "invalid", "reason": "Calibration point outside normalized frame."}

    import cv2

    h_img, w_img = bgr_frame.shape[:2]
    cx = int(round(tx * (w_img - 1)))
    cy = int(round(ty * (h_img - 1)))
    half = int(patch_half) if patch_half is not None else max(5, min(20, int(round(10.0 * max(palm_scale, 0.08) / 0.20))))
    x0, x1 = max(0, cx - half), min(w_img, cx + half + 1)
    y0, y1 = max(0, cy - half), min(h_img, cy + half + 1)
    patch = bgr_frame[y0:y1, x0:x1]
    if patch.size == 0:
        return {"status": "invalid", "reason": "Empty calibration patch."}

    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Trim edge/specular pixels when patch has chroma contrast by selecting IQR around median S
    s_flat = hsv_patch[:, :, 1].reshape(-1)
    v_flat = hsv_patch[:, :, 2].reshape(-1)
    q25_s, q75_s = np.percentile(s_flat, [25, 75])
    q25_v, q75_v = np.percentile(v_flat, [25, 75])
    inliers = (s_flat >= q25_s) & (s_flat <= q75_s) & (v_flat >= q25_v) & (v_flat <= q75_v)
    if int(np.count_nonzero(inliers)) < 4:
        inliers = np.ones_like(s_flat, dtype=bool)

    hsv_flat = hsv_patch.reshape(-1, 3)[inliers]
    lab_flat = lab_patch.reshape(-1, 3)[inliers]
    bgr_flat = patch.reshape(-1, 3)[inliers]

    hsv_med = [float(np.median(hsv_flat[:, i])) for i in range(3)]
    lab_med = [float(np.median(lab_flat[:, i])) for i in range(3)]
    bgr_med = [int(round(float(np.median(bgr_flat[:, i])))) for i in range(3)]

    chroma = math.hypot(lab_med[1] - 128.0, lab_med[2] - 128.0)
    if hsv_med[1] < 24.0 and chroma < 12.0:
        return {
            "status": "invalid",
            "reason": "Sampled area has low color saturation; click directly on a colored cap.",
        }

    h_mad = float(np.median(circular_hue_diff(hsv_flat[:, 0], hsv_med[0])))
    s_mad = float(np.median(np.abs(hsv_flat[:, 1] - hsv_med[1])))
    v_mad = float(np.median(np.abs(hsv_flat[:, 2] - hsv_med[2])))
    ab_mad = max(
        float(np.median(np.abs(lab_flat[:, 1] - lab_med[1]))),
        float(np.median(np.abs(lab_flat[:, 2] - lab_med[2]))),
    )

    return {
        "status": "ok",
        "preset_id": None,
        "hsv_center": [round(x, 2) for x in hsv_med],
        "lab_center": [round(x, 2) for x in lab_med],
        "hsv_tol": [
            round(max(12.0, min(30.0, 3.0 * h_mad + 12.0)), 2),
            round(max(95.0, min(140.0, 3.0 * s_mad + 95.0)), 2),
            round(max(115.0, min(160.0, 3.0 * v_mad + 115.0)), 2),
        ],
        "lab_tol": round(max(48.0, min(68.0, 3.0 * ab_mad + 48.0)), 2),
        "hex_preview": f"#{bgr_med[2]:02x}{bgr_med[1]:02x}{bgr_med[0]:02x}",
        "min_area_px": 25,
        "max_area_px": 12000,
        "min_solidity": 0.45,
    }


def _find_best_cap_component(
    patch: np.ndarray,
    target_color: dict[str, Any],
    *,
    apply_morphology: bool = True,
    min_area: int = 6,
    max_area: int = 12000,
    min_solidity: float = 0.0,
    anchor_local: tuple[float, float] | None = None,
) -> tuple[tuple[float, float] | None, float]:
    """Segment colored cap inside BGR patch; return ((local_x, local_y), conf)."""
    import cv2

    if patch.size == 0:
        return None, 0.0

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    hc, sc, vc = [float(v) for v in target_color["hsv_center"]]
    ht, st, vt = [float(v) for v in target_color["hsv_tol"]]
    _, ac, bc = [float(v) for v in target_color["lab_center"]]
    lab_tol = float(target_color.get("lab_tol", 28.0))

    h_ok = circular_hue_diff(hsv[:, :, 0], hc) <= ht
    s_ok = np.abs(hsv[:, :, 1] - sc) <= st
    v_ok = np.abs(hsv[:, :, 2] - vc) <= vt
    if sc >= 60.0:
        s_ok = s_ok & (hsv[:, :, 1] >= 35.0)
    ab_dist = np.sqrt((lab[:, :, 1] - ac) ** 2 + (lab[:, :, 2] - bc) ** 2)
    lab_ok = ab_dist <= lab_tol

    mask = (h_ok & s_ok & v_ok & lab_ok).astype(np.uint8)
    if apply_morphology and min(patch.shape[:2]) >= 16:
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if int(np.count_nonzero(mask)) < min_area:
        return None, 0.0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None, 0.0

    best_score = -1.0
    best_xy: tuple[float, float] | None = None
    best_conf = 0.0
    patch_area = max(1, patch.shape[0] * patch.shape[1])
    patch_diag = max(1.0, math.hypot(patch.shape[1], patch.shape[0]))

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        bw = max(1, int(stats[idx, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[idx, cv2.CC_STAT_HEIGHT]))
        aspect = max(bw / bh, bh / bw)
        if aspect > 4.5:
            continue
        comp_mask = labels == idx
        if min_solidity > 0.0 and area >= 16:
            contours, _ = cv2.findContours(comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                main_c = max(contours, key=cv2.contourArea)
                c_area = float(cv2.contourArea(main_c))
                h_area = float(cv2.contourArea(cv2.convexHull(main_c)))
                if h_area > 4.0 and (c_area / h_area) < min_solidity:
                    continue
        fill_ratio = float(area / (bw * bh))
        area_ratio = float(area / patch_area)
        mean_ab = float(np.mean(ab_dist[comp_mask]))
        mean_h_diff = float(np.mean(circular_hue_diff(hsv[:, :, 0][comp_mask], hc)))
        ab_score = max(0.0, 1.0 - mean_ab / max(lab_tol, 1e-6))
        hue_score = max(0.0, 1.0 - mean_h_diff / max(ht, 1e-6))
        color_score = 0.55 * hue_score + 0.45 * ab_score
        size_score = min(1.0, area_ratio / 0.06) if patch_area <= 16000 else min(1.0, area / 120.0)
        conf = max(0.0, min(1.0, 0.55 * color_score + 0.30 * size_score + 0.15 * fill_ratio))

        score = conf
        if anchor_local is not None:
            cx_i, cy_i = float(centroids[idx][0]), float(centroids[idx][1])
            dist_norm = math.hypot(cx_i - anchor_local[0], cy_i - anchor_local[1]) / patch_diag
            score = conf - 0.18 * dist_norm

        if score > best_score:
            best_score = score
            best_xy = (float(centroids[idx][0]), float(centroids[idx][1]))
            best_conf = round(conf, 4)

    return best_xy, best_conf


def detect_colored_cap_roi(
    bgr_frame: np.ndarray | None,
    tip_xy: tuple[float, float] | None,
    palm_scale: float,
    target_color: dict[str, Any] | None,
    *,
    base_roi_px: int = 48,
) -> tuple[tuple[float, float] | None, float, list[float] | None]:
    """Detect colored cap blob inside a palm-scaled ROI centered on tip_xy."""
    if bgr_frame is None or tip_xy is None or not target_color or target_color.get("status") != "ok":
        return None, 0.0, None
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    if not (math.isfinite(tx) and math.isfinite(ty)):
        return None, 0.0, None

    h_img, w_img = bgr_frame.shape[:2]
    side = max(24, min(96, int(round(base_roi_px * max(palm_scale, 0.08) / 0.20))))
    half = side // 2
    cx = int(round(max(0.0, min(1.0, tx)) * (w_img - 1)))
    cy = int(round(max(0.0, min(1.0, ty)) * (h_img - 1)))
    x0, x1 = max(0, cx - half), min(w_img, cx + half)
    y0, y1 = max(0, cy - half), min(h_img, cy + half)
    roi_box = [x0 / max(1, w_img), y0 / max(1, h_img), x1 / max(1, w_img), y1 / max(1, h_img)]

    patch = bgr_frame[y0:y1, x0:x1]
    best_xy, conf = _find_best_cap_component(
        patch,
        target_color,
        apply_morphology=False,
        min_area=6,
        max_area=int(target_color.get("max_area_px", 12000)),
        min_solidity=float(target_color.get("min_solidity", 0.45)),
    )
    if best_xy is None:
        return None, 0.0, roi_box
    gx = (x0 + best_xy[0]) / max(1.0, float(w_img - 1))
    gy = (y0 + best_xy[1]) / max(1.0, float(h_img - 1))
    return (round(float(gx), 6), round(float(gy), 6)), conf, roi_box


class CapTracker:
    """Stateful colored-cap tracker supporting CAP_HYBRID and standalone CAP_ONLY modes."""

    def __init__(self) -> None:
        self.prev_xy: tuple[float, float] | None = None
        self.prev_ts: float | None = None
        self.invalid_since: float | None = None

    def reset(self) -> None:
        self.prev_xy = None
        self.prev_ts = None
        self.invalid_since = None

    def update_hybrid(
        self,
        bgr_frame: np.ndarray | None,
        mp_tip_xy: tuple[float, float] | None,
        palm_scale: float,
        target_color: dict[str, Any] | None,
        *,
        conf_threshold: float = 0.55,
        timestamp: float | None = None,
        max_jump: float = 0.35,
        reference_fps: float = 30.0,
    ) -> tuple[tuple[float, float] | None, float, str, list[float] | None]:
        """Search palm-scaled ROI around fingertip; fall back to velocity-gated local ROI if skeleton drops."""
        anchor_xy = mp_tip_xy if mp_tip_xy is not None else self.prev_xy
        if anchor_xy is None:
            return None, 0.0, "mediapipe", None
        roi_scale = palm_scale if mp_tip_xy is not None else max(palm_scale, 0.20)
        base_px = 48 if mp_tip_xy is not None else 76
        cap_xy, cap_conf, roi_box = detect_colored_cap_roi(
            bgr_frame,
            anchor_xy,
            roi_scale,
            target_color,
            base_roi_px=base_px,
        )
        if cap_xy is not None and cap_conf >= conf_threshold:
            if mp_tip_xy is None and self.prev_xy is not None:
                dt = (
                    (timestamp - self.prev_ts)
                    if (timestamp is not None and self.prev_ts is not None and timestamp > self.prev_ts)
                    else (1.0 / max(1.0, reference_fps))
                )
                if math.hypot(cap_xy[0] - self.prev_xy[0], cap_xy[1] - self.prev_xy[1]) > max_jump * max(1.0, dt * reference_fps):
                    self.prev_xy = None
                    return None, 0.0, "mediapipe", roi_box
            self.prev_xy = cap_xy
            if timestamp is not None:
                self.prev_ts = timestamp
            return cap_xy, cap_conf, "cap", roi_box
        if mp_tip_xy is None:
            self.prev_xy = None
            return None, 0.0, "mediapipe", roi_box
        self.prev_xy = mp_tip_xy
        if timestamp is not None:
            self.prev_ts = timestamp
        return mp_tip_xy, cap_conf, "mediapipe", roi_box

    def update_cap_only(
        self,
        bgr_frame: np.ndarray | None,
        timestamp: float,
        now: float,
        target_color: dict[str, Any] | None,
        *,
        conf_threshold: float = 0.55,
        stale_ms: float = 200.0,
        max_jump: float = 0.35,
        reference_fps: float = 30.0,
        lock_release_ms: float = 350.0,
    ) -> tuple[TrackResult, dict[str, Any]]:
        """Track calibrated colored cap directly without MediaPipe hand skeleton."""
        if not math.isfinite(timestamp) or not math.isfinite(now):
            return self._invalid(Reason.STALE, timestamp, now, lock_release_ms, source="none")
        if self.prev_ts is not None and timestamp <= self.prev_ts:
            return self._invalid(Reason.STALE, timestamp, now, lock_release_ms, source="none")
        if now < timestamp or (now - timestamp) * 1000.0 > stale_ms:
            return self._invalid(Reason.STALE, timestamp, now, lock_release_ms, source="none")

        if not target_color or target_color.get("status") != "ok":
            self.reset()
            tr = TrackResult(
                valid=False,
                reason=Reason.LOW_CONFIDENCE,
                point_xy=None,
                palm_scale=0.20,
                pinch_ratio=math.inf,
                timestamp=timestamp,
                tracking_mode="COLOR_CAP_FINGER",
                tracking_source="cap_uncalibrated",
                cap_xy=None,
                cap_conf=0.0,
                cap_bbox=None,
            )
            return tr, {
                "enabled": True,
                "strategy": "CAP_ONLY",
                "xy": None,
                "conf": 0.0,
                "source": "cap_uncalibrated",
                "roi_box": None,
            }

        if bgr_frame is None or bgr_frame.ndim != 3:
            return self._invalid(Reason.NO_HAND, timestamp, now, lock_release_ms, source="none")

        import cv2

        h_img, w_img = bgr_frame.shape[:2]
        cap_xy: tuple[float, float] | None = None
        cap_conf = 0.0
        roi_box: list[float] | None = None

        # Fast path: local ROI around previous cap location on Core i3 CPU
        cfg_min_area = max(6, int(target_color.get("min_area_px", 25)))
        cfg_max_area = max(cfg_min_area, int(target_color.get("max_area_px", 12000)))
        cfg_min_solidity = float(target_color.get("min_solidity", 0.45))
        roi_min_area = cfg_min_area if min(w_img, h_img) >= 200 else min(cfg_min_area, 12)
        if self.prev_xy is not None:
            side = max(84, min(180, int(round(0.24 * max(w_img, h_img)))))
            half = side // 2
            cx = int(round(max(0.0, min(1.0, self.prev_xy[0])) * (w_img - 1)))
            cy = int(round(max(0.0, min(1.0, self.prev_xy[1])) * (h_img - 1)))
            x0, x1 = max(0, cx - half), min(w_img, cx + half)
            y0, y1 = max(0, cy - half), min(h_img, cy + half)
            patch = bgr_frame[y0:y1, x0:x1]
            local_xy, local_conf = _find_best_cap_component(
                patch,
                target_color,
                apply_morphology=True,
                min_area=roi_min_area,
                max_area=cfg_max_area,
                min_solidity=cfg_min_solidity,
                anchor_local=(cx - x0, cy - y0),
            )
            if local_xy is not None and local_conf >= conf_threshold:
                gx = (x0 + local_xy[0]) / max(1.0, float(w_img - 1))
                gy = (y0 + local_xy[1]) / max(1.0, float(h_img - 1))
                cap_xy = (round(float(gx), 6), round(float(gy), 6))
                cap_conf = local_conf
                roi_box = [x0 / max(1, w_img), y0 / max(1, h_img), x1 / max(1, w_img), y1 / max(1, h_img)]

        # Full-frame coarse scan when no prior lock or local search missed
        if cap_xy is None:
            scale = 0.5 if max(w_img, h_img) > 360 else 1.0
            scan = cv2.resize(bgr_frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_frame
            sh, sw = scan.shape[:2]
            anchor = (self.prev_xy[0] * (sw - 1), self.prev_xy[1] * (sh - 1)) if self.prev_xy is not None else None
            scan_min_area = max(6, int(round(roi_min_area * (scale ** 2))))
            scan_max_area = max(scan_min_area, int(round(cfg_max_area * (scale ** 2))))
            scan_xy, scan_conf = _find_best_cap_component(
                scan,
                target_color,
                apply_morphology=True,
                min_area=scan_min_area,
                max_area=scan_max_area,
                min_solidity=cfg_min_solidity,
                anchor_local=anchor,
            )
            if scan_xy is not None and scan_conf >= conf_threshold:
                gx = scan_xy[0] / max(1.0, float(sw - 1))
                gy = scan_xy[1] / max(1.0, float(sh - 1))
                cap_xy = (round(float(gx), 6), round(float(gy), 6))
                cap_conf = scan_conf
                roi_box = [
                    max(0.0, gx - 0.08),
                    max(0.0, gy - 0.08),
                    min(1.0, gx + 0.08),
                    min(1.0, gy + 0.08),
                ]

        if cap_xy is None:
            return self._invalid(Reason.NO_HAND, timestamp, now, lock_release_ms, source="none")

        # Anti-bridge velocity jump gate: reject teleporting distractor blobs and reset lock cleanly
        if self.prev_xy is not None:
            dt = (timestamp - self.prev_ts) if self.prev_ts is not None else (1.0 / max(1.0, reference_fps))
            allowed = max_jump * max(1.0, dt * reference_fps)
            if math.hypot(cap_xy[0] - self.prev_xy[0], cap_xy[1] - self.prev_xy[1]) > allowed:
                self.prev_xy = None
                self.prev_ts = timestamp
                self.invalid_since = now
                tr = TrackResult(
                    valid=False,
                    reason=Reason.JUMP,
                    point_xy=None,
                    palm_scale=0.20,
                    pinch_ratio=math.inf,
                    timestamp=timestamp,
                    tracking_mode="COLOR_CAP_FINGER",
                    tracking_source="cap",
                    cap_xy=None,
                    cap_conf=round(float(cap_conf), 4),
                    cap_bbox=tuple(roi_box) if roi_box else None,
                    hard_break=True,
                )
                return tr, {
                    "enabled": True,
                    "strategy": "CAP_ONLY",
                    "xy": None,
                    "conf": round(float(cap_conf), 4),
                    "source": "cap",
                    "roi_box": roi_box,
                }

        self.prev_xy = cap_xy
        self.prev_ts = timestamp
        self.invalid_since = None
        cap_bbox_tuple = tuple(round(float(v), 4) for v in roi_box) if roi_box else None
        tr = TrackResult(
            valid=True,
            reason=Reason.OK,
            point_xy=cap_xy,
            palm_scale=0.20,
            pinch_ratio=math.inf,
            timestamp=timestamp,
            tracking_mode="COLOR_CAP_FINGER",
            tracking_source="cap",
            cap_xy=cap_xy,
            cap_conf=round(float(cap_conf), 4),
            cap_bbox=cap_bbox_tuple,
        )
        return tr, {
            "enabled": True,
            "strategy": "CAP_ONLY",
            "xy": list(cap_xy),
            "conf": round(float(cap_conf), 4),
            "source": "cap",
            "roi_box": roi_box,
        }

    def _invalid(
        self,
        reason: Reason,
        timestamp: float,
        now: float,
        lock_release_ms: float,
        *,
        source: str,
    ) -> tuple[TrackResult, dict[str, Any]]:
        if self.invalid_since is None:
            self.invalid_since = now
        if reason in (Reason.NO_HAND, Reason.STALE, Reason.JUMP) or (now - self.invalid_since) * 1000.0 >= lock_release_ms:
            self.prev_xy = None
        self.prev_ts = timestamp if math.isfinite(timestamp) else self.prev_ts
        tr = TrackResult(
            valid=False,
            reason=reason,
            point_xy=None,
            palm_scale=0.0,
            pinch_ratio=math.inf,
            timestamp=timestamp,
            tracking_mode="COLOR_CAP_FINGER",
            tracking_source=source,
            cap_xy=None,
            cap_conf=0.0,
            cap_bbox=None,
        )
        return tr, {
            "enabled": True,
            "strategy": "CAP_ONLY",
            "xy": None,
            "conf": 0.0,
            "source": source,
            "roi_box": None,
        }


def canonical_tracking_source(tracking_mode: str, cap_strategy: str, cap_source: str, valid: bool) -> str:
    """Return canonical frame tracking_source tag ('MEDIAPIPE' | 'CAP_HYBRID' | 'CAP_ONLY' | 'NONE')."""
    if not valid:
        return "NONE"
    t_mode = normalize_tracking_mode(tracking_mode)
    c_strat = normalize_cap_strategy(cap_strategy)
    if t_mode == "COLOR_CAP_FINGER" and c_strat == "CAP_ONLY":
        return "CAP_ONLY"
    if cap_source == "cap":
        return "CAP_HYBRID"
    return "MEDIAPIPE"
