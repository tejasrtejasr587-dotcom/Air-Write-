"""All defaults; coordinates use the single mirrored-capture convention."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


TRACKING_MODES: tuple[str, ...] = ("LOCKED_HAND", "ANYONE_HAND", "COLOR_CAP_FINGER")
CAP_ASSIST_STRATEGIES: tuple[str, ...] = ("CAP_HYBRID", "CAP_ONLY")
TRACKING_ANCHORS: tuple[str, ...] = ("stabilized_tip", "whole_hand")
SMOOTHNESS_PRESETS: dict[str, dict[str, float]] = {
    "responsive": {
        "deadband_px": 1.5,
        "min_cutoff": 0.90,
        "beta": 0.05,
        "d_cutoff": 1.20,
        "vel_deadzone_px_s": 20.0,
        "ema_post_alpha": 1.0,
        "min_point_dist_px": 1.5,
        "predictive_lead_max_ms": 8.0,
    },
    "smooth": {
        "deadband_px": 3.0,
        "min_cutoff": 0.45,
        "beta": 0.05,
        "d_cutoff": 0.80,
        "vel_deadzone_px_s": 35.0,
        "ema_post_alpha": 1.0,
        "min_point_dist_px": 2.5,
        "predictive_lead_max_ms": 6.0,
    },
    "ultra_smooth": {
        "deadband_px": 4.5,
        "min_cutoff": 0.25,
        "beta": 0.035,
        "d_cutoff": 0.65,
        "vel_deadzone_px_s": 45.0,
        "ema_post_alpha": 0.55,
        "min_point_dist_px": 3.5,
        "predictive_lead_max_ms": 4.0,
    },
}


def normalize_smoothness_preset(value: str | None) -> str:
    """Normalize smoothness preset name ('responsive' | 'smooth' | 'ultra_smooth')."""
    raw = str(value or "smooth").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in ("", "smooth", "default", "balanced"):
        return "smooth"
    if raw in ("responsive", "fast", "sketch"):
        return "responsive"
    if raw in ("ultra_smooth", "ultra", "ultrasmooth", "steady"):
        return "ultra_smooth"
    raise ValueError(f"Unsupported smoothness_preset: {value!r}")


def normalize_tracking_mode(value: str | None) -> str:
    """Normalize legacy ('HAND') and canonical 3-mode tracking names."""
    raw = str(value or "LOCKED_HAND").strip().upper()
    if raw in ("", "HAND", "LOCKED_HAND", "LOCKED"):
        return "LOCKED_HAND"
    if raw in ("ANYONE_HAND", "ANYONE", "OPEN_HAND", "MULTI_USER"):
        return "ANYONE_HAND"
    if raw in ("COLOR_CAP_FINGER", "COLOR_CAP", "CAP_FINGER", "CAP"):
        return "COLOR_CAP_FINGER"
    raise ValueError(f"Unsupported tracking_mode: {value!r}")


def normalize_cap_strategy(value: str | None) -> str:
    """Normalize colored-cap tracking strategy names."""
    raw = str(value or "CAP_HYBRID").strip().upper()
    if raw in ("", "CAP_HYBRID", "HYBRID"):
        return "CAP_HYBRID"
    if raw in ("CAP_ONLY", "CAP"):
        return "CAP_ONLY"
    raise ValueError(f"Unsupported cap_assist_strategy: {value!r}")


def normalize_tracking_anchor(value: str | None) -> str:
    """Normalize pointer anchor mode ('stabilized_tip' | 'whole_hand')."""
    raw = str(value or "stabilized_tip").strip().upper()
    if raw in ("", "STABILIZED_TIP", "WHOLE_HAND_TIP", "TIP"):
        return "stabilized_tip"
    if raw in ("WHOLE_HAND", "WHOLE_HAND_PALM", "PALM", "KNUCKLE"):
        return "whole_hand"
    raise ValueError(f"Unsupported tracking_anchor: {value!r}")


@dataclass
class Config:
    wrist: int = 0
    middle_mcp: int = 9
    thumb_tip: int = 4
    index_tip: int = 8
    index_pip: int = 6
    middle_tip: int = 12
    ring_tip: int = 16
    little_tip: int = 20
    landmark_count: int = 21
    num_hands: int = 2
    stale_ms: float = 150.0
    hijack_iou: float = 0.15
    lock_release_ms: float = 500.0
    max_jump: float = 0.25
    max_tip_jump_palm: float = 1.15  # per 30 FPS interval, after palm translation (tolerates brisk motion)
    reference_fps: float = 30.0  # max_jump is the allowance at this sampling rate
    confidence: float = 0.30
    min_detection_confidence: float = 0.35
    min_presence_confidence: float = 0.35
    min_tracking_confidence: float = 0.35
    preferred_handedness: str | None = None
    pen_finger: str = "index"
    track_selected_finger: bool = False  # False keeps default landmark-8 invariant in legacy API; True in studio UI
    trigger_mode: str = "pinch"
    pinch_pair: tuple[str, str] = ("thumb", "index")
    pinch_on: float = 0.28
    pinch_off: float = 0.38
    # Visual Finger & Full-Hand Overlay + Cap Assist (numeric bounds UNVALIDATED)
    overlay_mode: str = "FULL_SKELETON"
    finger_color: str = "#38bdf8"
    multi_finger_colors: tuple[str, ...] = ("#f97316", "#38bdf8", "#22c55e", "#a855f7", "#ec4899")
    tip_radius: int = 10  # UNVALIDATED
    bone_thickness: int = 3  # UNVALIDATED
    trail_length: int = 16  # UNVALIDATED
    non_active_opacity: float = 0.0
    cap_mode: bool = False
    cap_conf_threshold: float = 0.55  # UNVALIDATED
    cap_assist_strategy: str = "CAP_HYBRID"  # CAP_HYBRID | CAP_ONLY
    cap_color_preset: str | None = None
    # Eraser Pose Classifier (all numeric defaults UNVALIDATED until measured in Step 6B-6)
    eraser_enabled: bool = True
    eraser_pose_variant: str = "TOGETHER"  # TOGETHER | SPREAD | EITHER
    eraser_ext_tip_pip_margin: float = 0.25  # UNVALIDATED: (d_tip - d_pip) / palm_scale
    eraser_ext_pip_angle_deg: float = 145.0  # UNVALIDATED: minimum PIP joint angle (deg)
    eraser_curl_tip_pip_margin: float = 0.12  # UNVALIDATED: max (d_tip - d_pip) / palm_scale for curled finger
    eraser_curl_pip_angle_deg: float = 135.0  # UNVALIDATED: max PIP angle (deg) for curled finger
    eraser_together_max_tip_dist: float = 0.35  # UNVALIDATED: max ||tip8 - tip12|| / palm_scale
    eraser_together_max_angle_deg: float = 22.0  # UNVALIDATED: max angle between index & middle dirs (deg)
    eraser_spread_min_tip_dist: float = 0.38  # UNVALIDATED: min ||tip8 - tip12|| / palm_scale when SPREAD
    eraser_spread_min_angle_deg: float = 18.0  # UNVALIDATED: min angle between index & middle dirs when SPREAD
    eraser_either_max_angle_deg: float = 80.0  # UNVALIDATED: anatomical upper bound when EITHER
    settle_points: int = 2
    recovery_frames: int = 3
    reach_box: tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85)
    reach_quad: tuple[tuple[float, float], ...] | None = None
    baseline_palm_scale: float = 0.0  # UNVALIDATED (>0 enables depth compensation)
    depth_compensation_enabled: bool = True  # UNVALIDATED
    depth_scale_bounds: tuple[float, float] = (0.75, 1.35)  # UNVALIDATED
    predictive_lead_max_ms: float = 6.0  # bounded [0..18]ms velocity-gated lead (0ms stationary)
    stationary_lead_speed_px_s: float = 42.0  # UNVALIDATED
    spike_guard_enabled: bool = True  # UNVALIDATED causal 3-sample median spike guard
    smoothness_preset: str = "smooth"  # responsive | smooth | ultra_smooth
    deadband_px: float = 3.0  # soft radial micro-tremor anchor radius (px in canvas space)
    deadzone_radius_norm: float = 0.0022  # normalized fallback reference
    vel_deadzone_px_s: float = 35.0  # velocity noise floor preventing tremor from inflating cutoff
    ema_post_alpha: float = 1.0  # gentle EMA post-glide (0.55 for ultra_smooth, 1.0 = bypass)
    min_point_dist_px: float = 2.5  # minimum live stroke vertex spacing (dots preserved)
    blur_coast_max_ms: float = 70.0  # short blur/drop coast tolerance (< Anti-Bridge)
    inference_width: int = 320  # CPU-friendly MediaPipe inference width
    inference_height: int = 240  # CPU-friendly MediaPipe inference height
    inference_fast_width: int = 256  # auto fast-tier width if CPU detect > threshold
    inference_fast_height: int = 192  # auto fast-tier height if CPU detect > threshold
    inference_fast_threshold_ms: float = 25.0  # auto downshift threshold (ms)
    browser_gpu_tracking: bool = False  # optional WebGL @mediapipe/tasks-vision GPU hook
    auto_reacquire_seconds: float = 3.0  # UNVALIDATED controlled LOCKED_HAND re-acquire window
    auto_reacquire_radius: float = 0.25  # UNVALIDATED normalized region radius
    mirror: bool = True  # compatibility field; capture mirroring is mandatory
    coordinate_space: str = "mirrored_capture"
    min_cutoff: float = 1.0
    beta: float = 0.02  # placeholder, units are pixel^-1; measure using tune_filter
    d_cutoff: float = 1.0
    corner_degrees: float = 60.0
    max_deviation_px: float = 2.0
    spline_samples: int = 12
    dot_length_px: float = 2.0
    pen_width: float = 4.0
    ink_bgr: tuple[int, int, int] = (35, 35, 35)
    background_bgr: tuple[int, int, int] = (255, 255, 255)
    canvas_width: int = 960
    canvas_height: int = 640
    camera: int = 0
    camera_device_id: str | None = None
    camera_name: str | None = None
    auto_select_camera: bool = False
    camera_explicit: bool = False
    preview_width: int = 320
    preview_max_width: int = 320  # UNVALIDATED default
    preview_jpeg_quality: int = 60  # UNVALIDATED default
    preview_max_hz: float = 15.0  # UNVALIDATED default
    camera_backend: str = "CAP_MSMF"  # Windows default (29+ fps MSMF; falls back to CAP_DSHOW cleanly)
    camera_open_timeout_s: float = 8.0  # Covers cold Windows MSMF open (~5-6.5s) cleanly
    first_frame_timeout_s: float = 5.0
    ui_poll_ms: int = 10
    capture_join_seconds: float = 1.0
    model: str = "assets/hand_landmarker.task"
    calibration_file: str = "airwrite-config.json"
    setup_file: str = "my_setup.json"
    calibration_guide: tuple[float, float, float, float] = (0.25, 0.15, 0.75, 0.85)
    calibration_hold_seconds: float = 2.0
    calibration_samples: int = 60
    calibration_hold_radius: float = 0.04
    calibration_min_reach: float = 0.10
    calibration_min_trace_samples: int = 20
    tremor_high: float = 0.008
    tremor_steady: float = 0.003
    cutoff_stabilized: float = 0.90
    cutoff_responsive: float = 1.35
    output: str = "airwriting.png"
    web_port: int = 8765
    browser_timeout_ms: float = 750.0
    browser_poll_ms: int = 50
    browser_heartbeat_ms: int = 150
    tuning_warmup_seconds: float = 1.0
    tuning_betas: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)
    camera_width: int = 640
    camera_height: int = 480
    gain_x: float = 1.0
    gain_y: float = 1.0
    linked_gain: bool = True
    practice_pace: float = 1.0
    pen_cursor_size: float = 8.0
    t_word: float = 3.0
    late_attach_window: float = 1.0
    calibration_max_age_days: float = 30.0
    enforce_calibration_age: bool = True
    tracking_mode: str = "LOCKED_HAND"
    tracking_anchor: str = "stabilized_tip"  # stabilized_tip (WHOLE_HAND_TIP) | whole_hand (WHOLE_HAND_PALM)
    palm_anchor_indices: tuple[int, ...] = (0, 5, 9, 13, 17)
    whole_hand_carry_frames: int = 2
    palm_scale_alpha: float = 0.25
    whole_hand_palm_weight: float = 0.35
    enforce_access_gate: bool = False
    dataset_data_root: str = "data/dataset"
    dataset_config_file: str | None = None

    @property
    def fingers(self) -> dict[str, int]:
        return {name: getattr(self, name + "_tip")
                for name in ("thumb", "index", "middle", "ring", "little")}

    @property
    def pinch_conflict(self) -> bool:
        pair = tuple(self.pinch_pair) if len(self.pinch_pair) == 2 else ("thumb", "index")
        return self.trigger_mode == "pinch" and self.pen_finger in pair

    def validate(self) -> Config:
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        x0, y0, x1, y1 = self.reach_box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("reach_box must have ordered, nonzero corners in [0,1]")
        if self.reach_quad is not None:
            from .filters import validate_homography_quad
            validate_homography_quad(self.reach_quad)
        if self.baseline_palm_scale < 0 or self.auto_reacquire_seconds < 0 or self.auto_reacquire_radius <= 0:
            raise ValueError("baseline_palm_scale and auto_reacquire settings must be valid")
        if not 0.0 <= float(self.predictive_lead_max_ms) <= 25.0 or float(self.stationary_lead_speed_px_s) < 0.0:
            raise ValueError("predictive_lead_max_ms must be in [0, 25] ms and speed threshold >= 0")
        if float(self.deadzone_radius_norm) < 0.0 or float(self.blur_coast_max_ms) < 0.0:
            raise ValueError("deadzone_radius_norm and blur_coast_max_ms must be non-negative")
        normalize_smoothness_preset(self.smoothness_preset)
        if float(self.deadband_px) < 0.0 or float(self.vel_deadzone_px_s) < 0.0 or float(self.min_point_dist_px) < 0.0:
            raise ValueError("deadband_px, vel_deadzone_px_s, and min_point_dist_px must be non-negative")
        if not 0.0 < float(self.ema_post_alpha) <= 1.0:
            raise ValueError("ema_post_alpha must be in (0, 1]")
        if int(self.inference_width) < 64 or int(self.inference_height) < 64:
            raise ValueError("inference_width and inference_height must be >= 64")
        if len(self.depth_scale_bounds) != 2 or not (0.2 <= float(self.depth_scale_bounds[0]) <= 1.0 <= float(self.depth_scale_bounds[1]) <= 3.0):
            raise ValueError("depth_scale_bounds must be ordered (lo <= 1.0 <= hi)")
        if self.pen_finger not in self.fingers or self.trigger_mode not in ("space", "toggle_space", "pinch"):
            raise ValueError("Invalid pen finger or trigger mode")
        if len(self.pinch_pair) != 2 or any(p not in self.fingers for p in self.pinch_pair) or self.pinch_pair[0] == self.pinch_pair[1]:
            raise ValueError("pinch_pair must name two distinct valid fingers")
        if self.overlay_mode not in ("FINGER_ONLY", "TIP_ONLY", "MULTI_COLOR_FINGERS", "FULL_SKELETON"):
            raise ValueError("Invalid overlay_mode")
        if not 4 <= int(self.tip_radius) <= 24 or not 1 <= int(self.bone_thickness) <= 12 or not 0 <= int(self.trail_length) <= 60:
            raise ValueError("Invalid overlay tip_radius, bone_thickness, or trail_length")
        if not 0.0 <= float(self.non_active_opacity) <= 1.0 or not 0.0 < float(self.cap_conf_threshold) <= 1.0:
            raise ValueError("Invalid non_active_opacity or cap_conf_threshold")
        normalize_tracking_mode(self.tracking_mode)
        normalize_cap_strategy(self.cap_assist_strategy)
        normalize_tracking_anchor(self.tracking_anchor)
        if not isinstance(self.whole_hand_carry_frames, int) or self.whole_hand_carry_frames < 0:
            raise ValueError("whole_hand_carry_frames must be a non-negative integer")
        if not 0.0 < float(self.palm_scale_alpha) <= 1.0 or not 0.0 <= float(self.whole_hand_palm_weight) <= 1.0:
            raise ValueError("palm_scale_alpha in (0, 1] and whole_hand_palm_weight in [0, 1]")
        from core.eraser_pose import eraser_pose_config_from_config

        eraser_pose_config_from_config(self)
        if self.preferred_handedness not in (None, "Auto", "Left", "Right"):
            raise ValueError("preferred_handedness must be Left, Right, Auto or null")
        if not 0 < self.pinch_on < self.pinch_off:
            raise ValueError("pinch_on must be positive and below pinch_off")
        for key in ("min_cutoff", "d_cutoff", "stale_ms", "lock_release_ms", "max_jump",
                    "reference_fps", "pen_width", "dot_length_px", "capture_join_seconds",
                    "max_tip_jump_palm", "calibration_hold_seconds", "calibration_hold_radius",
                    "calibration_min_reach", "cutoff_stabilized", "cutoff_responsive",
                    "camera_open_timeout_s", "first_frame_timeout_s", "preview_max_hz"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("canvas_width", "canvas_height", "preview_width", "preview_max_width",
                    "preview_jpeg_quality", "recovery_frames",
                    "spline_samples", "ui_poll_ms", "calibration_samples", "calibration_min_trace_samples"):
            value = getattr(self, key)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 1 <= self.preview_jpeg_quality <= 100:
            raise ValueError("preview_jpeg_quality must be in [1, 100]")
        if self.canvas_width < 2 or self.canvas_height < 2 or self.spline_samples < 2:
            raise ValueError("Canvas dimensions and spline_samples must be >= 2")
        if self.beta < 0 or self.max_deviation_px < 0 or self.settle_points < 0 or self.t_word < 0 or self.late_attach_window < 0:
            raise ValueError("beta, deviation, settle count, t_word and late_attach_window must be nonnegative")
        if self.gain_x <= 0 or self.gain_y <= 0 or self.practice_pace <= 0:
            raise ValueError("gains and practice pace must be positive")
        if self.pen_cursor_size <= 0:
            raise ValueError("pen cursor size must be positive")
        if not isinstance(self.settle_points, int) or not 0 < self.corner_degrees <= 180:
            raise ValueError("Invalid settle count or corner threshold")
        for key in ("confidence", "min_detection_confidence", "min_presence_confidence",
                    "min_tracking_confidence", "hijack_iou"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        if self.num_hands != 2:
            raise ValueError("Anti-hijack tracking requires num_hands=2")
        if self.landmark_count != 21 or any(not isinstance(i, int) or not 0 <= i < 21
                                          for i in [self.wrist, self.middle_mcp, self.index_pip, *self.fingers.values()]):
            raise ValueError("HandLandmarker indices must be integers in [0,20]")
        for color in (self.ink_bgr, self.background_bgr):
            if len(color) != 3 or any(not isinstance(c, int) or not 0 <= c <= 255 for c in color):
                raise ValueError("Colors must contain three byte values")
        if not 0 <= self.tremor_steady < self.tremor_high or self.calibration_samples < 2:
            raise ValueError("Invalid jitter calibration thresholds/sample count")
        gx0, gy0, gx1, gy1 = self.calibration_guide
        if not (0 <= gx0 < gx1 <= 1 and 0 <= gy0 < gy1 <= 1):
            raise ValueError("Invalid calibration guide")
        if self.coordinate_space != "mirrored_capture":
            raise ValueError("Only mirrored_capture coordinates are supported")
        if self.mirror is not True:
            raise ValueError("Capture mirroring is mandatory; remove --no-mirror")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Config:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if "coordinate_space" not in values:
            # Migrate legacy unmirrored boxes once, including asymmetric ones.
            if "reach_box" in values:
                x0, y0, x1, y1 = values["reach_box"]
                values["reach_box"] = (1 - x1, y0, 1 - x0, y1)
            values["mirror"] = True
        for key in ("reach_box", "ink_bgr", "background_bgr", "tuning_betas", "calibration_guide", "pinch_pair", "multi_finger_colors", "depth_scale_bounds", "palm_anchor_indices"):
            if key in values:
                values[key] = tuple(values[key])
        if values.get("reach_quad") is not None:
            values["reach_quad"] = tuple((float(p[0]), float(p[1])) for p in values["reach_quad"])
        return cls(**values).validate()

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
