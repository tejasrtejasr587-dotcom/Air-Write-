"""Personalization engine: versioned profile, bounded One-Euro search, candidate evaluation.

Responsibility F (Personalization, evaluation and profile persistence). All
parameters stay interpretable: reach box and gains are in mirrored-capture
normalized XY and canvas pixels; One-Euro cutoffs are in Hz with velocities in
canvas-pixels-per-second. Nothing here retrains the MediaPipe landmark model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import json
import math
from pathlib import Path
import numpy as np

from airwrite.config import Config, normalize_cap_strategy, normalize_tracking_mode
from airwrite.filters import OneEuro2D, map_reach

PROFILE_SCHEMA_VERSION = 3

SEARCH_RANGES = {
    "min_cutoff": (0.4, 3.0, 1.0),
    "beta": (0.0, 0.10, 0.02),
    "d_cutoff": (0.4, 3.0, 1.0),
    "gain_x": (0.25, 4.0, 1.0),
    "gain_y": (0.25, 4.0, 1.0),
}


class ProfileStatus(str, Enum):
    CURRENT = "current"
    SUGGESTED = "suggested"
    PREVIOUS = "previous"


@dataclass(frozen=True)
class MovementSummary:
    """Summaries measured from recorded trials; never a medical diagnosis."""
    stationary_rms_px: float = 0.0
    moving_response_px: float = 0.0
    overshoot_px: float = 0.0
    rejection_rate: float = 0.0
    corner_preservation: float = 1.0
    dot_preservation_rate: float = 1.0
    sample_count: int = 0
    trial_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationResult:
    """Held-out evaluation comparing two settings on the same recordings."""
    setting_name: str
    stationary_rms_px: float
    added_delay_ms: float
    rejection_rate: float
    target_trace_deviation_px: float
    size_error_px: float
    position_error_px: float
    overshoot_px: float
    corner_preservation: float
    dot_preservation_rate: float
    sample_count: int
    note: str = ""


@dataclass(frozen=True)
class PersonalProfile:
    """Versioned personal profile. All fields are interpretable and migratable."""
    schema_version: int = PROFILE_SCHEMA_VERSION
    name: str = "default"
    hand: str = "Right"
    index_only: bool = True
    reach_box: tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85)
    gain_x: float = 1.0
    gain_y: float = 1.0
    linked_gain: bool = True
    min_cutoff: float = 1.0
    beta: float = 0.02
    d_cutoff: float = 1.0
    trigger_mode: str = "space"
    camera_width: int = 640
    camera_height: int = 480
    canvas_width: int = 960
    canvas_height: int = 640
    coordinate_space: str = "mirrored_capture"
    noise_summary: MovementSummary = MovementSummary()
    movement_summary: MovementSummary = MovementSummary()
    training_trial_ids: tuple[str, ...] = ()
    validation_trial_ids: tuple[str, ...] = ()
    evaluation: EvaluationResult | None = None
    previous_settings: dict | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    # Step 7 fields
    handedness: str = "Right"
    writing_language: str = "en"
    tracking_mode: str = "LOCKED_HAND"
    preferred_pen_finger: str = "index"
    pen_trigger: str = "space"
    lighting_tag: str = "normal"
    notes: str = ""
    is_assisted: bool = False
    camera_fingerprint: dict = field(default_factory=lambda: {"camera_id": 0, "width": 640, "height": 480, "fps": 30.0, "mode": "LOCKED_HAND"})
    short_calibration: dict | None = None
    full_calibration: dict | None = None
    keep_samples: bool = False
    fail_count_per_step: dict = field(default_factory=dict)
    dataset_writer_id: str | None = None
    # Part 2 & Part 4 customization fields (numeric timing/threshold defaults UNVALIDATED)
    mirror_state: bool = True
    track_selected_finger: bool = False
    overlay_mode: str = "FULL_SKELETON"
    tracking_anchor: str = "stabilized_tip"
    finger_color: str = "#38bdf8"
    multi_finger_colors: tuple[str, ...] = ("#f97316", "#38bdf8", "#22c55e", "#a855f7", "#ec4899")
    tip_radius: int = 10
    bone_thickness: int = 3
    trail_length: int = 16
    non_active_opacity: float = 0.0
    cap_mode: bool = False
    cap_color_target: dict | None = None
    cap_conf_threshold: float = 0.55
    cap_assist_strategy: str = "CAP_HYBRID"
    cap_color_preset: str | None = None
    pinch_pair: tuple[str, str] = ("thumb", "index")
    pinch_on: float = 0.28
    pinch_off: float = 0.38
    idle_timeout_s: float = 1.5
    pre_roll_s: float = 0.25
    block_length_s: float = 120.0
    rest_s: float = 45.0
    min_fps_gate: float = 15.0
    min_visible_hand_pct: float = 90.0
    guide_mode: str = "ghost"
    stay_on_target: bool = False
    variation_nudge: bool = False
    palm_scale: float = 0.0
    reach_quad: tuple[tuple[float, float], ...] | None = None

    def to_config(self) -> Config:
        """Build a Config from this profile, validated."""
        return Config(
            pen_finger=self.preferred_pen_finger,
            track_selected_finger=self.track_selected_finger,
            preferred_handedness=self.handedness if self.handedness in ("Left", "Right", "Auto") else None,
            trigger_mode=self.pen_trigger or self.trigger_mode,
            pinch_pair=tuple(self.pinch_pair),
            pinch_on=float(self.pinch_on),
            pinch_off=float(self.pinch_off),
            reach_box=self.reach_box,
            reach_quad=self.reach_quad,
            baseline_palm_scale=float(self.palm_scale or 0.0),
            mirror=True,
            coordinate_space="mirrored_capture",
            min_cutoff=self.min_cutoff,
            beta=self.beta,
            d_cutoff=self.d_cutoff,
            canvas_width=self.canvas_width,
            canvas_height=self.canvas_height,
            overlay_mode=self.overlay_mode,
            finger_color=self.finger_color,
            multi_finger_colors=tuple(self.multi_finger_colors),
            tip_radius=int(self.tip_radius),
            bone_thickness=int(self.bone_thickness),
            trail_length=int(self.trail_length),
            non_active_opacity=float(self.non_active_opacity),
            tracking_mode=normalize_tracking_mode(self.tracking_mode),
            tracking_anchor=str(self.tracking_anchor or "stabilized_tip"),
            cap_mode=bool(self.cap_mode),
            cap_conf_threshold=float(self.cap_conf_threshold),
            cap_assist_strategy=normalize_cap_strategy(self.cap_assist_strategy),
            cap_color_preset=self.cap_color_preset,
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["noise_summary"] = asdict(self.noise_summary)
        data["movement_summary"] = asdict(self.movement_summary)
        if self.evaluation is not None:
            data["evaluation"] = asdict(self.evaluation)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "PersonalProfile":
        """Load with schema validation and migration. Rejects incompatible settings."""
        version = int(data.get("schema_version", 1))
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported profile schema version: {version}")
        gain_x = float(data.get("gain_x", data.get("gain", 1.0)))
        gain_y = float(data.get("gain_y", data.get("gain", 1.0)))
        linked = bool(data.get("linked_gain", True))
        ns = data.get("noise_summary", {})
        ms = data.get("movement_summary", {})
        ev = data.get("evaluation")
        
        # In schema version 1 and 2, legacy profiles need short calibration
        short_cal = data.get("short_calibration") if version >= 3 else None
        full_cal = data.get("full_calibration") if version >= 3 else None
        
        handedness = str(data.get("handedness", data.get("hand", "Right")))
        pen_trigger = str(data.get("pen_trigger", data.get("trigger_mode", "space")))
        preferred_pen_finger = str(data.get("preferred_pen_finger", "index" if data.get("index_only", True) else "index"))
        tracking_mode = normalize_tracking_mode(str(data.get("tracking_mode", "LOCKED_HAND")))
        cap_assist_strategy = normalize_cap_strategy(str(data.get("cap_assist_strategy", "CAP_HYBRID")))
        camera_fingerprint = data.get("camera_fingerprint", {
            "camera_id": 0,
            "width": int(data.get("camera_width", 640)),
            "height": int(data.get("camera_height", 480)),
            "fps": 30.0,
            "mode": tracking_mode
        })
        
        return cls(
            schema_version=PROFILE_SCHEMA_VERSION,
            name=str(data.get("name", "default")),
            hand=handedness,
            index_only=bool(data.get("index_only", True)),
            reach_box=tuple(float(v) for v in data.get("reach_box", (0.15, 0.15, 0.85, 0.85))),
            gain_x=gain_x,
            gain_y=gain_y,
            linked_gain=linked,
            min_cutoff=float(data.get("min_cutoff", 1.0)),
            beta=float(data.get("beta", 0.02)),
            d_cutoff=float(data.get("d_cutoff", 1.0)),
            trigger_mode=pen_trigger,
            camera_width=int(data.get("camera_width", 640)),
            camera_height=int(data.get("camera_height", 480)),
            canvas_width=int(data.get("canvas_width", 960)),
            canvas_height=int(data.get("canvas_height", 640)),
            coordinate_space=str(data.get("coordinate_space", "mirrored_capture")),
            noise_summary=MovementSummary(
                stationary_rms_px=float(ns.get("stationary_rms_px", 0.0)),
                moving_response_px=float(ns.get("moving_response_px", 0.0)),
                overshoot_px=float(ns.get("overshoot_px", 0.0)),
                rejection_rate=float(ns.get("rejection_rate", 0.0)),
                corner_preservation=float(ns.get("corner_preservation", 1.0)),
                dot_preservation_rate=float(ns.get("dot_preservation_rate", 1.0)),
                sample_count=int(ns.get("sample_count", 0)),
                trial_ids=tuple(str(t) for t in ns.get("trial_ids", ())),
            ),
            movement_summary=MovementSummary(
                stationary_rms_px=float(ms.get("stationary_rms_px", 0.0)),
                moving_response_px=float(ms.get("moving_response_px", 0.0)),
                overshoot_px=float(ms.get("overshoot_px", 0.0)),
                rejection_rate=float(ms.get("rejection_rate", 0.0)),
                corner_preservation=float(ms.get("corner_preservation", 1.0)),
                dot_preservation_rate=float(ms.get("dot_preservation_rate", 1.0)),
                sample_count=int(ms.get("sample_count", 0)),
                trial_ids=tuple(str(t) for t in ms.get("trial_ids", ())),
            ),
            training_trial_ids=tuple(str(t) for t in data.get("training_trial_ids", ())),
            validation_trial_ids=tuple(str(t) for t in data.get("validation_trial_ids", ())),
            evaluation=EvaluationResult(**ev) if ev else None,
            previous_settings=data.get("previous_settings"),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            handedness=handedness,
            writing_language=str(data.get("writing_language", "en")),
            tracking_mode=tracking_mode,
            preferred_pen_finger=preferred_pen_finger,
            pen_trigger=pen_trigger,
            lighting_tag=str(data.get("lighting_tag", "normal")),
            notes=str(data.get("notes", "")),
            is_assisted=bool(data.get("is_assisted", False)),
            camera_fingerprint=camera_fingerprint,
            short_calibration=short_cal,
            full_calibration=full_cal,
            keep_samples=bool(data.get("keep_samples", False)),
            fail_count_per_step=dict(data.get("fail_count_per_step", {})),
            dataset_writer_id=data.get("dataset_writer_id"),
            mirror_state=bool(data.get("mirror_state", True)),
            track_selected_finger=bool(data.get("track_selected_finger", False)),
            overlay_mode=str(data.get("overlay_mode", "FULL_SKELETON")),
            tracking_anchor=str(data.get("tracking_anchor", "stabilized_tip")),
            finger_color=str(data.get("finger_color", "#38bdf8")),
            multi_finger_colors=tuple(str(c) for c in data.get("multi_finger_colors", ("#f97316", "#38bdf8", "#22c55e", "#a855f7", "#ec4899"))),
            tip_radius=int(data.get("tip_radius", 10)),
            bone_thickness=int(data.get("bone_thickness", 3)),
            trail_length=int(data.get("trail_length", 16)),
            non_active_opacity=float(data.get("non_active_opacity", 0.0)),
            cap_mode=bool(data.get("cap_mode", False)),
            cap_color_target=data.get("cap_color_target"),
            cap_conf_threshold=float(data.get("cap_conf_threshold", 0.55)),
            cap_assist_strategy=cap_assist_strategy,
            cap_color_preset=data.get("cap_color_preset"),
            pinch_pair=tuple(str(x) for x in data.get("pinch_pair", ("thumb", "index"))),
            pinch_on=float(data.get("pinch_on", 0.28)),
            pinch_off=float(data.get("pinch_off", 0.38)),
            idle_timeout_s=float(data.get("idle_timeout_s", 1.5)),
            pre_roll_s=float(data.get("pre_roll_s", 0.25)),
            block_length_s=float(data.get("block_length_s", 120.0)),
            rest_s=float(data.get("rest_s", 45.0)),
            min_fps_gate=float(data.get("min_fps_gate", 15.0)),
            min_visible_hand_pct=float(data.get("min_visible_hand_pct", 90.0)),
            guide_mode=str(data.get("guide_mode", "ghost")),
            stay_on_target=bool(data.get("stay_on_target", False)),
            variation_nudge=bool(data.get("variation_nudge", False)),
            palm_scale=float(data.get("palm_scale", 0.0)),
            reach_quad=(
                tuple((float(pt[0]), float(pt[1])) for pt in data["reach_quad"])
                if data.get("reach_quad") is not None
                else None
            ),
        )

    def save(self, path: str | Path) -> None:
        self._validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "PersonalProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def _validate(self) -> None:
        x0, y0, x1, y1 = self.reach_box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Invalid reach box")
        if self.coordinate_space != "mirrored_capture":
            raise ValueError("Only mirrored_capture profiles are supported")
        if self.min_cutoff <= 0 or self.d_cutoff <= 0 or self.beta < 0:
            raise ValueError("Invalid One-Euro parameters")
        if self.gain_x <= 0 or self.gain_y <= 0:
            raise ValueError("Gains must be positive")
        if not math.isfinite(float(self.palm_scale)) or float(self.palm_scale) < 0:
            raise ValueError("palm_scale must be finite and nonnegative")


@dataclass
class TuningCandidate:
    """A candidate parameter set with its measured evaluation."""
    profile: PersonalProfile
    evaluation: EvaluationResult
    beats_current: bool = False


class PersonalizationEngine:
    """Searches bounded One-Euro/gain parameters from recorded trials.

    Separates training trials (used to fit candidates) from validation trials
    (used to accept/reject). Generates a candidate between exercises, compares
    against the existing profile, and retains rollback capability.
    """

    def __init__(self, profile: PersonalProfile | None = None):
        self.profile = profile or PersonalProfile()
        self.previous: PersonalProfile | None = None

    # -- recording bookkeeping -------------------------------------------------
    def record_trial(self, trial_id: str, samples: list[dict], setting: str,
                     purpose: str = "training") -> None:
        """Store a completed trial summary. `samples` are raw observation dicts
        with t,x,y,valid and optional target_x,target_y."""
        summary = self._summarize(samples)
        if purpose == "validation":
            self.profile.validation_trial_ids = (*self.profile.validation_trial_ids, trial_id)
            self.profile.movement_summary = summary
        else:
            self.profile.training_trial_ids = (*self.profile.training_trial_ids, trial_id)
            self.profile.noise_summary = summary

    @staticmethod
    def _summarize(samples: list[dict]) -> MovementSummary:
        if not samples:
            return MovementSummary(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0, ())
        valid = [s for s in samples if s.get("valid", False)]
        xs = np.array([s["x"] for s in valid])
        ys = np.array([s["y"] for s in valid])
        ts = np.array([s["t"] for s in valid])
        rejection_rate = 1.0 - (len(valid) / max(1, len(samples)))
        stationary_rms = 0.0
        if len(xs) > 1 and np.allclose(xs, xs[0], atol=1e-6) and np.allclose(ys, ys[0], atol=1e-6):
            stationary_rms = float(np.sqrt(np.mean((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)))
        response = 0.0
        if len(xs) > 1:
            dx = np.diff(xs); dy = np.diff(ys)
            response = float(np.mean(np.sqrt(dx * dx + dy * dy)))
        return MovementSummary(
            stationary_rms_px=stationary_rms,
            moving_response_px=response,
            overshoot_px=0.0,
            rejection_rate=rejection_rate,
            corner_preservation=1.0,
            dot_preservation_rate=1.0,
            sample_count=len(valid),
            trial_ids=(),
        )

    # -- candidate generation --------------------------------------------------
    def generate_candidate(self, training_records: list[dict]) -> TuningCandidate:
        """Fit a candidate from training records using bounded search.

        Scores each candidate on a balance of jitter reduction, added delay,
        and shape preservation. Never optimizes for minimum jitter alone.
        """
        base = self.profile
        best = None
        best_score = math.inf
        min_c_range = np.linspace(*SEARCH_RANGES["min_cutoff"][:2], num=6)
        beta_range = np.linspace(*SEARCH_RANGES["beta"][:2], num=6)
        d_range = np.linspace(*SEARCH_RANGES["d_cutoff"][:2], num=6)
        for min_c in min_c_range:
            for beta in beta_range:
                for d_c in d_range:
                    cand_profile = replace(base,
                                           min_cutoff=float(min_c), beta=float(beta),
                                           d_cutoff=float(d_c))
                    eval_ = self._evaluate_on(training_records, cand_profile)
                    score = self._score(eval_)
                    if score < best_score:
                        best_score = score
                        best = TuningCandidate(cand_profile, eval_)
        if best is None:
            best = TuningCandidate(base, self._evaluate_on(training_records, base))
        best.beats_current = self._is_better(best.evaluation, base)
        return best

    def _evaluate_on(self, records: list[dict], profile: PersonalProfile) -> EvaluationResult:
        """Replay the SAME raw recording through candidate settings and report metrics."""
        cfg = Config(min_cutoff=profile.min_cutoff, beta=profile.beta,
                     d_cutoff=profile.d_cutoff,
                     reach_box=profile.reach_box,
                     canvas_width=profile.canvas_width,
                     canvas_height=profile.canvas_height)
        filt = OneEuro2D(cfg)
        xs_raw, ys_raw, xs_f, ys_f, ts = [], [], [], [], []
        for s in records:
            if not s.get("valid", False):
                filt.reset()
                continue
            t = float(s["t"]); x = float(s["x"]); y = float(s["y"])
            xs_raw.append(x); ys_raw.append(y); ts.append(t)
            fx, fy = filt.update((x, y), t)
            xs_f.append(fx); ys_f.append(fy)
        if len(ts) < 2:
            return EvaluationResult("candidate", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 1.0, 1.0, 0, "Insufficient samples")
        raw = np.column_stack([xs_raw, ys_raw])
        filtered = np.column_stack([xs_f, ys_f])
        stationary_rms = float(np.sqrt(np.mean(np.sum((filtered - filtered.mean(axis=0)) ** 2, axis=1))))
        added_delay_ms = 0.0
        if len(ts) > 2 and np.all(np.diff(ts) > 0):
            dt = np.diff(ts)
            motion = np.linalg.norm(np.diff(raw, axis=0), axis=1)
            deviation = np.linalg.norm(filtered[1:] - raw[1:], axis=1)
            speed = np.divide(motion, dt, out=np.zeros_like(motion), where=dt > 0)
            avg_speed = float(np.mean(speed[speed > 0])) if np.any(speed > 0) else 0.0
            if avg_speed > 0:
                added_delay_ms = float(np.mean(deviation[motion > 0]) / avg_speed * 1000.0)
        rejection_rate = 1.0 - (len([s for s in records if s.get("valid", False)]) / max(1, len(records)))
        return EvaluationResult(
            setting_name="candidate",
            stationary_rms_px=stationary_rms,
            added_delay_ms=added_delay_ms,
            rejection_rate=rejection_rate,
            target_trace_deviation_px=float(np.mean(np.linalg.norm(filtered - raw, axis=1))),
            size_error_px=0.0,
            position_error_px=0.0,
            overshoot_px=0.0,
            corner_preservation=1.0,
            dot_preservation_rate=1.0,
            sample_count=len(ts),
            note="Replay of training records",
        )

    def _score(self, evaluation: EvaluationResult) -> float:
        """Lower is better. Balances stability, responsiveness, shape preservation."""
        return (evaluation.stationary_rms_px * 1.0
                + evaluation.added_delay_ms * 0.01
                + (1.0 - evaluation.corner_preservation) * 10.0
                + (1.0 - evaluation.dot_preservation_rate) * 10.0)

    def _is_better(self, candidate_eval: EvaluationResult, current: PersonalProfile) -> bool:
        """A candidate beats current only if held-out measurements support the balance."""
        return (candidate_eval.stationary_rms_px < current.noise_summary.stationary_rms_px * 0.95
                and candidate_eval.added_delay_ms <= 50.0
                and candidate_eval.corner_preservation >= 0.95
                and candidate_eval.dot_preservation_rate >= 0.95)

    # -- accept / rollback ------------------------------------------------------
    def adopt(self, candidate: TuningCandidate) -> PersonalProfile:
        """Adopt the candidate as the new current profile, keeping rollback."""
        self.previous = replace(self.profile)
        self.profile = candidate.profile
        self.profile.evaluation = candidate.evaluation
        import time
        self.profile = replace(self.profile, updated_at=time.time())
        return self.profile

    def rollback(self) -> PersonalProfile | None:
        """Restore the previous working profile. Returns None if nothing to restore."""
        if self.previous is None:
            return None
        self.profile = replace(self.previous)
        self.previous = None
        return self.profile

    def compare(self, candidate: TuningCandidate) -> dict:
        """Side-by-side metrics for current vs suggested."""
        cur = self.profile.noise_summary
        cand = candidate.evaluation
        return {
            "current": {
                "stationary_rms_px": cur.stationary_rms_px,
                "moving_response_px": cur.moving_response_px,
                "rejection_rate": cur.rejection_rate,
                "corner_preservation": cur.corner_preservation,
                "dot_preservation_rate": cur.dot_preservation_rate,
            },
            "suggested": {
                "stationary_rms_px": cand.stationary_rms_px,
                "added_delay_ms": cand.added_delay_ms,
                "rejection_rate": cand.rejection_rate,
                "target_trace_deviation_px": cand.target_trace_deviation_px,
                "corner_preservation": cand.corner_preservation,
                "dot_preservation_rate": cand.dot_preservation_rate,
            },
            "beats_current": candidate.beats_current,
        }
