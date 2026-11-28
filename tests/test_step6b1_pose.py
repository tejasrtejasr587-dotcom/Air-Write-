"""Gate tests for Step 6B-1: Pure rotation/mirror-invariant two-finger eraser pose classifier."""
from __future__ import annotations

import math
import numpy as np
import pytest

from airwrite.config import Config
from core.eraser_pose import EraserPoseConfig, PoseResult, classify_eraser_pose
from core.finger_overlay import FINGER_CHAINS


def _rot2d(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _segment_angles_to_chain(
    mcp_xy: np.ndarray,
    lengths: tuple[float, float, float],
    base_dir_deg: float,
    pip_bend_deg: float,
    dip_bend_deg: float,
) -> np.ndarray:
    """Build 4x2 (mcp, pip, dip, tip) points using image-space kinematics (+y down, 0 deg = straight up)."""
    pts = [mcp_xy.copy()]
    cur_angle = base_dir_deg
    for seg_idx, length in enumerate(lengths):
        if seg_idx == 1:
            cur_angle += pip_bend_deg
        elif seg_idx == 2:
            cur_angle += dip_bend_deg
        rad = math.radians(cur_angle)
        step = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float64) * float(length)
        pts.append(pts[-1] + step)
    return np.stack(pts, axis=0)


def make_synthetic_hand(
    pose: str,
    *,
    hand: str = "Right",
    rotation_deg: float = 0.0,
    palm_scale: float = 0.20,
    aspect: float = 4.0 / 3.0,
    center: tuple[float, float] = (0.50, 0.55),
    z_mode: str = "zero",
) -> np.ndarray:
    """Generate realistic 21x3 landmarks for canonical accepted and distractor hand poses."""
    side = -1.0 if hand == "Right" else 1.0  # Right palm back to camera: index on left (-x), pinky on right (+x)
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = [0.0, 0.0]

    mcps = {
        "index": np.array([-0.24 * side, -0.96]),
        "middle": np.array([0.00, -1.00]),
        "ring": np.array([0.23 * side, -0.96]),
        "little": np.array([0.44 * side, -0.88]),
    }
    lengths = {
        "index": (0.42, 0.25, 0.20),
        "middle": (0.46, 0.28, 0.22),
        "ring": (0.42, 0.25, 0.20),
        "little": (0.34, 0.20, 0.16),
    }

    # Finger spec per finger: (base_dir_deg, pip_bend_deg, dip_bend_deg)
    # 0 bend -> straight (PIP=180 deg); large bend (+135/+150) folds inward toward wrist.
    curled = lambda f_sign: (0.0, 145.0 * f_sign, 25.0 * f_sign)
    extended = lambda ang: (ang, 4.0, 3.0)
    half_ext = lambda f_sign: (5.0 * f_sign, 45.0 * f_sign, 20.0 * f_sign)

    thumb_pts = np.array([
        [-0.28 * side, -0.22],
        [-0.44 * side, -0.46],
        [-0.56 * side, -0.68],
        [-0.68 * side, -0.86],
    ], dtype=np.float64)

    if pose == "eraser_together":
        specs = {
            "index": extended(8.0 * side),
            "middle": extended(-1.0 * side),
            "ring": curled(side),
            "little": curled(side),
        }
    elif pose == "eraser_together_with_thumb_in":
        specs = {
            "index": extended(8.0 * side),
            "middle": extended(-1.0 * side),
            "ring": curled(side),
            "little": curled(side),
        }
        thumb_pts = np.array([
            [-0.24 * side, -0.22],
            [-0.14 * side, -0.44],
            [-0.02 * side, -0.56],
            [0.10 * side, -0.60],
        ], dtype=np.float64)
    elif pose == "eraser_spread":
        specs = {
            "index": extended(-18.0 * side),
            "middle": extended(14.0 * side),
            "ring": curled(side),
            "little": curled(side),
        }
    elif pose == "index_only":
        specs = {
            "index": extended(0.0),
            "middle": curled(side),
            "ring": curled(side),
            "little": curled(side),
        }
    elif pose == "open_palm":
        specs = {
            "index": extended(-14.0 * side),
            "middle": extended(0.0),
            "ring": extended(12.0 * side),
            "little": extended(24.0 * side),
        }
    elif pose == "fist":
        specs = {f: curled(side) for f in ("index", "middle", "ring", "little")}
    elif pose == "three_fingers":
        specs = {
            "index": extended(-10.0 * side),
            "middle": extended(2.0 * side),
            "ring": extended(14.0 * side),
            "little": curled(side),
        }
    elif pose == "v_ring_half":
        specs = {
            "index": extended(-16.0 * side),
            "middle": extended(12.0 * side),
            "ring": half_ext(side),
            "little": curled(side),
        }
    elif pose == "together_ring_half":
        specs = {
            "index": extended(7.0 * side),
            "middle": extended(0.0),
            "ring": half_ext(side),
            "little": curled(side),
        }
    elif pose == "thumb_only":
        specs = {f: curled(side) for f in ("index", "middle", "ring", "little")}
        thumb_pts = np.array([
            [-0.28 * side, -0.25],
            [-0.52 * side, -0.50],
            [-0.74 * side, -0.74],
            [-0.96 * side, -0.98],
        ], dtype=np.float64)
    elif pose == "pinch":
        # Classic pinch: index curved forward/down to touch thumb tip; middle/ring/little curled.
        specs = {
            "index": (6.0 * side, 55.0 * side, 35.0 * side),
            "middle": curled(side),
            "ring": curled(side),
            "little": curled(side),
        }
        thumb_pts = np.array([
            [-0.28 * side, -0.24],
            [-0.42 * side, -0.58],
            [-0.48 * side, -0.92],
            [-0.46 * side, -1.24],
        ], dtype=np.float64)
    elif pose == "pinch_with_middle_up":
        # Index curved to meet thumb while middle stays extended.
        specs = {
            "index": (4.0 * side, 58.0 * side, 38.0 * side),
            "middle": extended(0.0),
            "ring": curled(side),
            "little": curled(side),
        }
        thumb_pts = np.array([
            [-0.28 * side, -0.24],
            [-0.42 * side, -0.58],
            [-0.48 * side, -0.92],
            [-0.46 * side, -1.24],
        ], dtype=np.float64)
    else:
        raise ValueError(f"Unknown pose fixture: {pose}")

    for idx, lm_idx in enumerate(FINGER_CHAINS["thumb"]):
        pts[lm_idx] = thumb_pts[idx]

    for finger, (b_deg, pip_b, dip_b) in specs.items():
        chain_xy = _segment_angles_to_chain(mcps[finger], lengths[finger], b_deg, pip_b, dip_b)
        for j, lm_idx in enumerate(FINGER_CHAINS[finger]):
            pts[lm_idx] = chain_xy[j]

    # Place thumb tip cleanly touching index tip for pinch fixtures
    if pose in ("pinch", "pinch_with_middle_up"):
        pts[4] = pts[8] + np.array([-0.02 * side, 0.02], dtype=np.float64)

    # Rotate and scale in isotropic metric space, then convert to normalized (x, y) via aspect = W/H.
    rot = _rot2d(rotation_deg)
    iso = (pts @ rot.T) * float(palm_scale)
    out_xy = np.column_stack([iso[:, 0] / float(aspect) + float(center[0]), iso[:, 1] + float(center[1])])

    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, :2] = out_xy
    if z_mode == "wild":
        lm[:, 2] = np.linspace(-0.8, 0.9, 21, dtype=np.float32)
    return lm


def _mirror_x(lm: np.ndarray) -> np.ndarray:
    mirrored = lm.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    return mirrored


@pytest.mark.parametrize("rotation_deg", [-60.0, -30.0, 0.0, 30.0, 60.0])
@pytest.mark.parametrize("palm_scale", [0.10, 0.20, 0.30])
@pytest.mark.parametrize("hand", ["Left", "Right"])
@pytest.mark.parametrize("mirror", [False, True])
def test_accepted_eraser_together_invariant_rotation_scale_hand_mirror(rotation_deg, palm_scale, hand, mirror):
    aspect = 4.0 / 3.0
    lm = make_synthetic_hand("eraser_together", hand=hand, rotation_deg=rotation_deg, palm_scale=palm_scale, aspect=aspect)
    if mirror:
        lm = _mirror_x(lm)

    res = classify_eraser_pose(lm, hand, aspect)
    assert isinstance(res, PoseResult)
    assert res.is_eraser is True, f"Rejected eraser_together: reason={res.reason}, features={res.features}"
    assert res.reason == "ERASER_TOGETHER"
    assert 0.5 <= res.confidence <= 1.0
    assert res.features["palm_scale"] == pytest.approx(palm_scale, rel=1e-4)

    # Thumb posture must be ignored
    lm_thumb = make_synthetic_hand(
        "eraser_together_with_thumb_in",
        hand=hand,
        rotation_deg=rotation_deg,
        palm_scale=palm_scale,
        aspect=aspect,
    )
    if mirror:
        lm_thumb = _mirror_x(lm_thumb)
    res_thumb = classify_eraser_pose(lm_thumb, hand, aspect)
    assert res_thumb.is_eraser is True
    assert res_thumb.reason == "ERASER_TOGETHER"


def test_pose_variants_together_spread_either_and_config_block():
    aspect = 16.0 / 9.0
    lm_together = make_synthetic_hand("eraser_together", hand="Right", rotation_deg=25.0, aspect=aspect)
    lm_spread = make_synthetic_hand("eraser_spread", hand="Right", rotation_deg=-25.0, aspect=aspect)

    # Default TOGETHER: accepts together, rejects spread
    cfg_tog = Config(eraser_pose_variant="TOGETHER").validate()
    assert classify_eraser_pose(lm_together, "Right", aspect, config=cfg_tog).is_eraser is True
    r_sp_on_tog = classify_eraser_pose(lm_spread, "Right", aspect, config=cfg_tog)
    assert r_sp_on_tog.is_eraser is False
    assert r_sp_on_tog.reason == "FINGERS_NOT_TOGETHER"

    # SPREAD: accepts spread, rejects together
    cfg_spr = Config(eraser_pose_variant="SPREAD").validate()
    r_tog_on_spr = classify_eraser_pose(lm_together, "Right", aspect, config=cfg_spr)
    assert r_tog_on_spr.is_eraser is False
    assert r_tog_on_spr.reason == "FINGERS_NOT_SPREAD"
    r_spr = classify_eraser_pose(lm_spread, "Right", aspect, config=cfg_spr)
    assert r_spr.is_eraser is True
    assert r_spr.reason == "ERASER_SPREAD"

    # EITHER: accepts both
    cfg_any = Config(eraser_pose_variant="EITHER").validate()
    assert classify_eraser_pose(lm_together, "Right", aspect, config=cfg_any).is_eraser is True
    assert classify_eraser_pose(lm_spread, "Right", aspect, config=cfg_any).is_eraser is True

    # Unknown pose_variant rejected explicitly
    with pytest.raises(ValueError, match="pose_variant"):
        EraserPoseConfig(pose_variant="BAD").validate()
    with pytest.raises(ValueError, match="pose_variant"):
        Config(eraser_pose_variant="BAD").validate()


@pytest.mark.parametrize(
    "distractor",
    [
        "index_only",
        "open_palm",
        "fist",
        "three_fingers",
        "v_ring_half",
        "together_ring_half",
        "thumb_only",
        "pinch",
        "pinch_with_middle_up",
    ],
)
@pytest.mark.parametrize("rotation_deg", [-45.0, 0.0, 45.0])
@pytest.mark.parametrize("variant", ["TOGETHER", "SPREAD", "EITHER"])
def test_rejected_distractor_poses(distractor, rotation_deg, variant):
    aspect = 4.0 / 3.0
    lm = make_synthetic_hand(distractor, hand="Right", rotation_deg=rotation_deg, aspect=aspect)
    cfg = EraserPoseConfig(pose_variant=variant)
    res = classify_eraser_pose(lm, "Right", aspect, config=cfg)
    assert res.is_eraser is False, f"{distractor} unexpectedly accepted under {variant}: {res}"
    assert res.reason != ""


@pytest.mark.parametrize("pose", ["eraser_together", "eraser_spread", "index_only", "open_palm", "fist", "three_fingers", "v_ring_half", "thumb_only", "pinch"])
@pytest.mark.parametrize("hand", ["Left", "Right"])
@pytest.mark.parametrize("variant", ["TOGETHER", "SPREAD", "EITHER"])
def test_mirrored_unmirrored_handedness_and_z_invariance(pose, hand, variant):
    aspect = 16.0 / 9.0
    lm_base = make_synthetic_hand(pose, hand=hand, rotation_deg=22.0, palm_scale=0.18, aspect=aspect, z_mode="zero")
    lm_mir = _mirror_x(lm_base)
    lm_z = make_synthetic_hand(pose, hand=hand, rotation_deg=22.0, palm_scale=0.18, aspect=aspect, z_mode="wild")

    cfg = EraserPoseConfig(pose_variant=variant)
    r_right = classify_eraser_pose(lm_base, "Right", aspect, config=cfg)
    r_left = classify_eraser_pose(lm_base, "Left", aspect, config=cfg)
    r_mir = classify_eraser_pose(lm_mir, "Left", aspect, config=cfg)
    r_2d = classify_eraser_pose(lm_base[:, :2], None, aspect, config=cfg)
    r_z = classify_eraser_pose(lm_z, "Right", aspect, config=cfg)

    for other in (r_left, r_mir, r_2d, r_z):
        assert other.is_eraser == r_right.is_eraser
        assert other.reason == r_right.reason
        assert other.confidence == pytest.approx(r_right.confidence, abs=1e-4)
        assert other.features["finger_extended"] == r_right.features["finger_extended"]
        assert other.features["finger_curled"] == r_right.features["finger_curled"]
        assert other.features["index_middle_tip_dist_palm"] == pytest.approx(
            r_right.features["index_middle_tip_dist_palm"], abs=1e-5
        )
        assert other.features["index_middle_angle_deg"] == pytest.approx(
            r_right.features["index_middle_angle_deg"], abs=1e-4
        )


def test_invalid_landmarks_return_explicit_false_never_raise():
    for bad in (None, [], np.zeros((20, 3)), np.full((21, 3), np.nan), np.zeros((21, 3))):
        res = classify_eraser_pose(bad, None, 4.0 / 3.0)
        assert res.is_eraser is False
        assert res.confidence == 0.0
        assert res.reason == "INVALID_LANDMARKS"
