"""Pure geometric hand-pose classifier for the two-finger AirWrite eraser (Step 6B-1).

Computes rotation-, scale-, handedness-, and horizontal-mirror-invariant 2D features
from image-plane landmarks after aspect-ratio correction ``(x * W/H, y)`` normalized
by palm scale ``||lm[9] - lm[0]||``. Monocular Z depth and handedness are never used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from core.finger_overlay import FINGER_CHAINS

VALID_POSE_VARIANTS: tuple[str, ...] = ("TOGETHER", "SPREAD", "EITHER")
POSE_FINGERS: tuple[str, ...] = ("index", "middle", "ring", "little")
_WRIST_IDX = 0
_MIDDLE_MCP_IDX = 9
_EPS = 1e-6


@dataclass(frozen=True)
class EraserPoseConfig:
    """Thresholds for eraser pose classification (ALL numeric bounds UNVALIDATED until 6B-6)."""

    pose_variant: str = "TOGETHER"  # TOGETHER | SPREAD | EITHER
    ext_tip_pip_margin: float = 0.25  # UNVALIDATED
    ext_pip_angle_deg: float = 145.0  # UNVALIDATED
    curl_tip_pip_margin: float = 0.12  # UNVALIDATED
    curl_pip_angle_deg: float = 135.0  # UNVALIDATED
    together_max_tip_dist: float = 0.35  # UNVALIDATED
    together_max_angle_deg: float = 22.0  # UNVALIDATED
    spread_min_tip_dist: float = 0.38  # UNVALIDATED
    spread_min_angle_deg: float = 18.0  # UNVALIDATED
    either_max_angle_deg: float = 80.0  # UNVALIDATED

    def validate(self) -> "EraserPoseConfig":
        variant = str(self.pose_variant or "").strip().upper()
        if variant not in VALID_POSE_VARIANTS:
            raise ValueError(f"pose_variant must be one of {VALID_POSE_VARIANTS}, got {self.pose_variant!r}")
        for name, val in asdict(self).items():
            if name == "pose_variant":
                continue
            if not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.ext_tip_pip_margin):
            raise ValueError("ext_tip_pip_margin must be >= 0")
        if not 0.0 < float(self.ext_pip_angle_deg) <= 180.0:
            raise ValueError("ext_pip_angle_deg must be in (0, 180]")
        if not 0.0 < float(self.curl_pip_angle_deg) <= 180.0:
            raise ValueError("curl_pip_angle_deg must be in (0, 180]")
        if float(self.curl_tip_pip_margin) > float(self.ext_tip_pip_margin):
            raise ValueError("curl_tip_pip_margin cannot exceed ext_tip_pip_margin")
        if float(self.together_max_tip_dist) <= 0.0 or float(self.spread_min_tip_dist) <= 0.0:
            raise ValueError("tip distance thresholds must be positive")
        if not (0.0 < float(self.together_max_angle_deg) <= 180.0 and 0.0 < float(self.spread_min_angle_deg) <= 180.0 and 0.0 < float(self.either_max_angle_deg) <= 180.0):
            raise ValueError("finger separation angle thresholds must be in (0, 180]")
        return self


@dataclass(frozen=True)
class PoseResult:
    """Output of ``classify_eraser_pose``."""

    is_eraser: bool
    confidence: float
    features: dict[str, Any]
    reason: str


def eraser_pose_config_from_config(cfg: Any) -> EraserPoseConfig:
    """Build an ``EraserPoseConfig`` from an ``airwrite.config.Config`` or mapping."""
    if cfg is None:
        return EraserPoseConfig().validate()
    if isinstance(cfg, EraserPoseConfig):
        return cfg.validate()
    if isinstance(cfg, Mapping):
        getter = cfg.get
    else:
        getter = lambda key, default=None: getattr(cfg, key, default)
    return EraserPoseConfig(
        pose_variant=str(getter("eraser_pose_variant", getter("pose_variant", "TOGETHER"))).strip().upper(),
        ext_tip_pip_margin=float(getter("eraser_ext_tip_pip_margin", getter("ext_tip_pip_margin", 0.25))),
        ext_pip_angle_deg=float(getter("eraser_ext_pip_angle_deg", getter("ext_pip_angle_deg", 145.0))),
        curl_tip_pip_margin=float(getter("eraser_curl_tip_pip_margin", getter("curl_tip_pip_margin", 0.12))),
        curl_pip_angle_deg=float(getter("eraser_curl_pip_angle_deg", getter("curl_pip_angle_deg", 135.0))),
        together_max_tip_dist=float(getter("eraser_together_max_tip_dist", getter("together_max_tip_dist", 0.35))),
        together_max_angle_deg=float(getter("eraser_together_max_angle_deg", getter("together_max_angle_deg", 22.0))),
        spread_min_tip_dist=float(getter("eraser_spread_min_tip_dist", getter("spread_min_tip_dist", 0.38))),
        spread_min_angle_deg=float(getter("eraser_spread_min_angle_deg", getter("spread_min_angle_deg", 18.0))),
        either_max_angle_deg=float(getter("eraser_either_max_angle_deg", getter("either_max_angle_deg", 80.0))),
    ).validate()


def _angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return undirected 2D angle between ``v1`` and ``v2`` in degrees ``[0, 180]``."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= _EPS or n2 <= _EPS:
        return 0.0
    cos_theta = float(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def finger_extended(
    points_2d: np.ndarray,
    finger: str,
    palm_scale: float,
    cfg: EraserPoseConfig,
) -> tuple[bool, float, float]:
    """Return ``(extended, tip_pip_margin, pip_angle_deg)`` in 2D image-plane palm units."""
    mcp, pip, dip, tip = FINGER_CHAINS[finger]
    wrist = points_2d[_WRIST_IDX]
    d_tip = float(np.linalg.norm(points_2d[tip] - wrist)) / palm_scale
    d_pip = float(np.linalg.norm(points_2d[pip] - wrist)) / palm_scale
    margin = d_tip - d_pip
    pip_angle = _angle_between_deg(points_2d[mcp] - points_2d[pip], points_2d[dip] - points_2d[pip])
    is_ext = bool(margin >= cfg.ext_tip_pip_margin and pip_angle >= cfg.ext_pip_angle_deg)
    return is_ext, margin, pip_angle


def _finger_curled(margin: float, pip_angle: float, cfg: EraserPoseConfig) -> bool:
    return bool(margin <= cfg.curl_tip_pip_margin and pip_angle <= cfg.curl_pip_angle_deg)


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def classify_eraser_pose(
    landmarks21: Sequence[Sequence[float]] | np.ndarray | None,
    handedness_unused: str | None = None,
    aspect: float = 1.0,
    config: EraserPoseConfig | Any = None,
) -> PoseResult:
    """Classify the two-finger eraser pose using purely 2D rotation/mirror-invariant features.

    Parameters
    ----------
    landmarks21:
        21 hand landmarks ``(21, 2)`` or ``(21, 3)`` in normalized frame coordinates.
        Z depth is ignored because monocular depth is unreliable.
    handedness_unused:
        Accepted for interface uniformity and deliberately unused so Left/Right and
        mirrored/unmirrored hands produce identical classifications.
    aspect:
        Frame aspect ratio ``W / H`` applied as ``(x * aspect, y)`` before measuring
        distances and angles.
    config:
        Optional ``EraserPoseConfig`` or app ``Config``.
    """
    _ = handedness_unused  # Pose is symmetric; handedness is intentionally unused.
    pose_cfg = eraser_pose_config_from_config(config)
    variant = str(pose_cfg.pose_variant).upper()

    if landmarks21 is None or not math.isfinite(float(aspect)) or float(aspect) <= 0.0:
        return PoseResult(is_eraser=False, confidence=0.0, features={}, reason="INVALID_LANDMARKS")

    try:
        arr = np.asarray(landmarks21, dtype=np.float64)
    except (TypeError, ValueError):
        return PoseResult(is_eraser=False, confidence=0.0, features={}, reason="INVALID_LANDMARKS")

    if arr.ndim != 2 or arr.shape[0] != 21 or arr.shape[1] < 2 or not np.isfinite(arr[:, :2]).all():
        return PoseResult(is_eraser=False, confidence=0.0, features={}, reason="INVALID_LANDMARKS")

    pts = arr[:, :2].copy()
    pts[:, 0] *= float(aspect)

    palm_scale = float(np.linalg.norm(pts[_MIDDLE_MCP_IDX] - pts[_WRIST_IDX]))
    if not math.isfinite(palm_scale) or palm_scale <= _EPS:
        return PoseResult(is_eraser=False, confidence=0.0, features={}, reason="INVALID_LANDMARKS")

    extended: dict[str, bool] = {}
    curled: dict[str, bool] = {}
    margins: dict[str, float] = {}
    pip_angles: dict[str, float] = {}

    for finger in POSE_FINGERS:
        is_ext, margin, pip_angle = finger_extended(pts, finger, palm_scale, pose_cfg)
        extended[finger] = is_ext
        curled[finger] = _finger_curled(margin, pip_angle, pose_cfg)
        margins[finger] = float(margin)
        pip_angles[finger] = float(pip_angle)

    idx_mcp, _, _, idx_tip = FINGER_CHAINS["index"]
    mid_mcp, _, _, mid_tip = FINGER_CHAINS["middle"]
    tip_dist_palm = float(np.linalg.norm(pts[idx_tip] - pts[mid_tip])) / palm_scale
    dir_angle_deg = _angle_between_deg(pts[idx_tip] - pts[idx_mcp], pts[mid_tip] - pts[mid_mcp])

    features: dict[str, Any] = {
        "palm_scale": palm_scale,
        "aspect": float(aspect),
        "pose_variant": variant,
        "finger_extended": extended,
        "finger_curled": curled,
        "tip_pip_margin": margins,
        "pip_angle_deg": pip_angles,
        "index_middle_tip_dist_palm": tip_dist_palm,
        "index_middle_angle_deg": dir_angle_deg,
    }

    if not extended["index"]:
        return PoseResult(is_eraser=False, confidence=0.0, features=features, reason="INDEX_NOT_EXTENDED")
    if not extended["middle"]:
        return PoseResult(is_eraser=False, confidence=0.0, features=features, reason="MIDDLE_NOT_EXTENDED")
    if not curled["ring"]:
        return PoseResult(is_eraser=False, confidence=0.0, features=features, reason="RING_NOT_CURLED")
    if not curled["little"]:
        return PoseResult(is_eraser=False, confidence=0.0, features=features, reason="LITTLE_NOT_CURLED")

    if variant == "TOGETHER":
        if tip_dist_palm > pose_cfg.together_max_tip_dist or dir_angle_deg > pose_cfg.together_max_angle_deg:
            return PoseResult(is_eraser=False, confidence=0.25, features=features, reason="FINGERS_NOT_TOGETHER")
        dist_score = _clamp01(1.0 - tip_dist_palm / max(_EPS, pose_cfg.together_max_tip_dist))
        ang_score = _clamp01(1.0 - dir_angle_deg / max(_EPS, pose_cfg.together_max_angle_deg))
        pair_score = 0.5 + 0.5 * min(dist_score, ang_score)
        reason = "ERASER_TOGETHER"
    elif variant == "SPREAD":
        if tip_dist_palm < pose_cfg.spread_min_tip_dist or dir_angle_deg < pose_cfg.spread_min_angle_deg:
            return PoseResult(is_eraser=False, confidence=0.25, features=features, reason="FINGERS_NOT_SPREAD")
        if dir_angle_deg > pose_cfg.either_max_angle_deg:
            return PoseResult(is_eraser=False, confidence=0.1, features=features, reason="FINGERS_TOO_WIDE")
        dist_score = _clamp01((tip_dist_palm - pose_cfg.spread_min_tip_dist) / max(_EPS, pose_cfg.spread_min_tip_dist) + 0.5)
        ang_score = _clamp01((dir_angle_deg - pose_cfg.spread_min_angle_deg) / max(_EPS, pose_cfg.spread_min_angle_deg) + 0.5)
        pair_score = 0.5 + 0.5 * min(dist_score, ang_score)
        reason = "ERASER_SPREAD"
    else:  # EITHER
        if dir_angle_deg > pose_cfg.either_max_angle_deg:
            return PoseResult(is_eraser=False, confidence=0.1, features=features, reason="FINGERS_TOO_WIDE")
        pair_score = 0.75 + 0.25 * _clamp01(1.0 - dir_angle_deg / max(_EPS, pose_cfg.either_max_angle_deg))
        reason = "ERASER_EITHER"

    ext_score = min(
        _clamp01((pip_angles["index"] - pose_cfg.ext_pip_angle_deg) / max(_EPS, 180.0 - pose_cfg.ext_pip_angle_deg)),
        _clamp01((pip_angles["middle"] - pose_cfg.ext_pip_angle_deg) / max(_EPS, 180.0 - pose_cfg.ext_pip_angle_deg)),
        _clamp01(margins["index"] / max(_EPS, 2.0 * pose_cfg.ext_tip_pip_margin)),
        _clamp01(margins["middle"] / max(_EPS, 2.0 * pose_cfg.ext_tip_pip_margin)),
    )
    curl_score = min(
        _clamp01((pose_cfg.curl_pip_angle_deg - pip_angles["ring"]) / max(_EPS, pose_cfg.curl_pip_angle_deg)),
        _clamp01((pose_cfg.curl_pip_angle_deg - pip_angles["little"]) / max(_EPS, pose_cfg.curl_pip_angle_deg)),
    )
    confidence = round(_clamp01(0.45 * pair_score + 0.30 * (0.5 + 0.5 * ext_score) + 0.25 * (0.5 + 0.5 * curl_score)), 4)
    return PoseResult(is_eraser=True, confidence=confidence, features=features, reason=reason)
