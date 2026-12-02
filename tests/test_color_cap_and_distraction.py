"""Part 1 Dedicated Gate Tests: Color Cap Precision, Brightness Invariance & Distraction Immunity.

Runs hermetically on synthetic 640x480 BGR frames (zero real webcam dependency).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from airwrite.config import Config
from airwrite.pen_controller import PenController, State
from airwrite.tracker import Reason
from airwrite.web import WebRuntime
from core.cap_tracker import (
    CapColorProfile,
    CapTracker,
    calibrate_cap_color_patch,
    detect_colored_cap_roi,
    preset_cap_target,
)
from core.profile_storage import ProfileLibrary


def _canvas(w: int = 640, h: int = 480, bg: tuple[int, int, int] = (210, 210, 210)) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = bg
    return img


def _draw_circle_norm(
    frame: np.ndarray,
    norm_xy: tuple[float, float],
    bgr: tuple[int, int, int],
    radius: int = 16,
) -> tuple[float, float]:
    h, w = frame.shape[:2]
    px = int(round(norm_xy[0] * (w - 1)))
    py = int(round(norm_xy[1] * (h - 1)))
    cv2.circle(frame, (px, py), radius, bgr, -1)
    return float(px), float(py)


def test_color_cap_presets_accuracy_under_3px_including_red_wraparound():
    cases = [
        ("green_cap", (45, 225, 45), (0.35, 0.42)),
        ("blue_cap", (235, 115, 35), (0.62, 0.38)),
        # Red spanning both sides of 0/179 OpenCV hue seam (pure red & slightly warm-magenta red)
        ("red_cap", (35, 35, 238), (0.48, 0.64)),
        ("red_cap", (52, 32, 232), (0.55, 0.30)),
    ]
    tracker = CapTracker()
    for idx, (preset_id, bgr, xy) in enumerate(cases):
        tracker.reset()
        frame = _canvas(640, 480)
        gt_px, gt_py = _draw_circle_norm(frame, xy, bgr, radius=16)
        res, info = tracker.update_cap_only(frame, 10.0 + idx, 10.0 + idx, preset_cap_target(preset_id))
        assert res.valid, f"{preset_id} failed on frame {idx}: {res}"
        assert info["conf"] > 0.70, f"{preset_id} conf too low: {info['conf']}"
        det_px = res.point_xy[0] * (640 - 1)
        det_py = res.point_xy[1] * (480 - 1)
        err_px = math.hypot(det_px - gt_px, det_py - gt_py)
        assert err_px < 3.0, f"{preset_id} centroid error {err_px:.2f}px >= 3.0px"


def test_color_cap_brightness_variation_invariance():
    # Calibrate on nominal green cap, then test under dimmer and brighter indoor lighting
    cal_frame = _canvas(640, 480)
    _draw_circle_norm(cal_frame, (0.50, 0.50), (45, 210, 45), radius=16)
    target = calibrate_cap_color_patch(cal_frame, (0.50, 0.50), patch_half=7)
    assert target["status"] == "ok"

    profile = CapColorProfile.from_dict(target)
    assert profile.min_area_px == 25
    assert profile.max_area_px == 12000
    assert abs(profile.min_solidity - 0.45) < 1e-6

    tracker = CapTracker()
    for step, bgr in enumerate([(30, 145, 30), (65, 245, 65), (38, 175, 38)]):
        frame = _canvas(640, 480, bg=(180, 180, 180))
        gt_px, gt_py = _draw_circle_norm(frame, (0.50 + step * 0.02, 0.48), bgr, radius=15)
        res, info = tracker.update_cap_only(frame, 20.0 + step * 0.033, 20.0 + step * 0.033, target)
        assert res.valid, f"Brightness step {step} dropped cap: {res}"
        assert info["conf"] > 0.70
        err_px = math.hypot(res.point_xy[0] * 639.0 - gt_px, res.point_xy[1] * 479.0 - gt_py)
        assert err_px < 3.0


def test_solidity_and_area_bounds_reject_noise_oversized_and_sparse_blobs():
    target = preset_cap_target("green_cap")
    target["min_area_px"] = 25
    target["max_area_px"] = 12000
    target["min_solidity"] = 0.45
    tracker = CapTracker()

    # 1) Tiny 3x3 speck (< 25 px) is rejected
    tiny = _canvas(640, 480)
    tiny[240:243, 320:323] = (45, 225, 45)
    r_tiny, _ = tracker.update_cap_only(tiny, 1.0, 1.0, target)
    assert not r_tiny.valid

    # 2) Huge oversized wall (> 12000 px) is rejected when alone
    huge = _canvas(640, 480)
    cv2.rectangle(huge, (50, 50), (300, 300), (45, 225, 45), -1)  # 62,500 px
    tracker.reset()
    r_huge, _ = tracker.update_cap_only(huge, 2.0, 2.0, target)
    assert not r_huge.valid

    # 3) Low-solidity thin open arc/cross shape (< 0.45 solidity) is rejected
    sparse = _canvas(640, 480)
    # Build a large hollow L/V bracket whose bounding hull is mostly empty background
    cv2.line(sparse, (180, 120), (180, 280), (45, 225, 45), 5)
    cv2.line(sparse, (180, 280), (340, 280), (45, 225, 45), 5)
    cv2.line(sparse, (340, 280), (340, 140), (45, 225, 45), 5)
    tracker.reset()
    r_sparse, _ = tracker.update_cap_only(sparse, 3.0, 3.0, target)
    assert not r_sparse.valid

    # 4) Adding the real compact circular cap in the same frame selects ONLY the real cap
    gt_px, gt_py = _draw_circle_norm(sparse, (0.78, 0.30), (45, 225, 45), radius=15)
    tracker.reset()
    r_real, info_real = tracker.update_cap_only(sparse, 4.0, 4.0, target)
    assert r_real.valid and info_real["conf"] > 0.70
    err_px = math.hypot(r_real.point_xy[0] * 639.0 - gt_px, r_real.point_xy[1] * 479.0 - gt_py)
    assert err_px < 3.0


def test_cap_hybrid_ignores_large_same_color_background_distractor():
    frame = _canvas(640, 480)
    # Giant same-color shirt/poster distractor on the left
    cv2.circle(frame, (110, 240), 75, (235, 115, 35), -1)
    # Actual cap on the fingertip on the right
    tip_gt = (0.75, 0.52)
    gt_px, gt_py = _draw_circle_norm(frame, tip_gt, (235, 115, 35), radius=13)

    target = preset_cap_target("blue_cap")
    cap_xy, conf, roi_box = detect_colored_cap_roi(frame, tip_gt, palm_scale=0.18, target_color=target)
    assert cap_xy is not None
    assert conf > 0.70
    assert roi_box is not None and roi_box[0] > 0.5
    err_px = math.hypot(cap_xy[0] * 639.0 - gt_px, cap_xy[1] * 479.0 - gt_py)
    assert err_px < 3.0


def test_cap_only_jump_lifts_pen_and_requires_fresh_trigger_and_mode_switch_clean(tmp_path):
    target = preset_cap_target("green_cap")
    cfg = Config(tracking_mode="COLOR_CAP_FINGER", cap_assist_strategy="CAP_ONLY", trigger_mode="space").validate()
    tracker = CapTracker()
    pen = PenController(cfg)

    f1 = _canvas(640, 480)
    _draw_circle_norm(f1, (0.30, 0.50), (45, 225, 45), radius=15)
    t1, _ = tracker.update_cap_only(f1, 1.000, 1.000, target)
    assert t1.valid
    pen.update(t1.valid, False)
    assert pen.state == State.HOVER
    pen.update(t1.valid, True)
    assert pen.state == State.WRITING

    f2 = _canvas(640, 480)
    _draw_circle_norm(f2, (0.32, 0.51), (45, 225, 45), radius=15)
    t2, _ = tracker.update_cap_only(f2, 1.033, 1.033, target)
    assert t2.valid
    pen.update(t2.valid, True)
    assert pen.state == State.WRITING

    # Distractor appears across screen while writing -> hard JUMP lift, NEVER bridges
    f_jump = _canvas(640, 480)
    _draw_circle_norm(f_jump, (0.86, 0.80), (45, 225, 45), radius=15)
    t_jump, _ = tracker.update_cap_only(f_jump, 1.066, 1.066, target, max_jump=0.35)
    assert not t_jump.valid and t_jump.reason == Reason.JUMP and t_jump.hard_break is True
    ev = pen.update(t_jump.valid, True, hard_break=t_jump.hard_break)
    assert pen.state == State.SUSPENDED
    assert pen.require_fresh_trigger is True
    assert ev.end

    # Even if cap reappears cleanly, holding space keeps pen SUSPENDED until space released
    f_re = _canvas(640, 480)
    _draw_circle_norm(f_re, (0.86, 0.80), (45, 225, 45), radius=15)
    t_re, _ = tracker.update_cap_only(f_re, 1.100, 1.100, target)
    assert t_re.valid
    pen.update(t_re.valid, True)
    assert pen.state == State.SUSPENDED
    pen.update(True, False)
    pen.update(True, False)
    assert pen.state == State.HOVER

    # WebRuntime mid-stroke tracking mode switch cleanly interrupts stroke
    pos = [0.40, 0.45]

    class EmptyDetector:
        def detect(self, frame, ts):
            return []

        def close(self):
            pass

    class LiveCap:
        actual_width = 640
        actual_height = 480
        actual_fps = 30.0
        actual_backend = "SYNTHETIC"
        error = None
        error_code = None

        def start(self):
            return self

        def take(self):
            time.sleep(0.01)
            img = _canvas(640, 480)
            _draw_circle_norm(img, (pos[0], pos[1]), (45, 225, 45), radius=15)
            return time.monotonic(), img

        def close(self, timeout: float = 1.0):
            pass

    lib = ProfileLibrary(tmp_path / "profs")
    entry = lib.create(
        "DistractTest",
        tracking_mode="COLOR_CAP_FINGER",
        cap_assist_strategy="CAP_ONLY",
        cap_color_preset="green_cap",
        cap_mode=True,
    )
    lib.select(entry["id"])
    rt = WebRuntime(
        Config(dataset_data_root=str(tmp_path / "ds"), trigger_mode="space"),
        profile_library=lib,
        detector_factory=lambda _c: EmptyDetector(),
        capture_factory=lambda _i: LiveCap(),
        dataset_root=tmp_path / "ds",
    )
    rt.start()
    try:
        rt.command({"action": "camera_start", "client": "c1"})
        rt.command({"action": "resume", "client": "c1"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = rt.snapshot()
            if snap["camera_ready"] and snap["finger_overlay"] and snap["finger_overlay"]["cap"]["source"] == "cap":
                break
            time.sleep(0.01)
        rt.command({"action": "space", "client": "c1", "held": True})
        pos[0] = 0.45
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and rt.snapshot()["state"] != "WRITING":
            time.sleep(0.01)
        assert rt.snapshot()["state"] == "WRITING"
        rt.command({"action": "studio_settings", "client": "c1", "tracking_mode": "ANYONE_HAND"})
        assert rt.snapshot()["state"] != "WRITING"
    finally:
        rt.close()
