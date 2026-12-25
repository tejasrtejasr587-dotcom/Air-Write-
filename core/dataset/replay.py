"""Deterministic filter replay and pen-state derivation over recorded dataset sessions."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from airwrite.config import Config
from airwrite.filters import OneEuro2D, map_reach
from airwrite.pen_controller import PenController, PinchTrigger
from core.dataset.schema import DatasetSession, PenStateLabel, TriggerType


@dataclass(frozen=True)
class ReplayResult:
    """Output of replaying raw session landmarks through the live filtering pipeline."""

    t: np.ndarray  # (T,) float64
    raw_xy: np.ndarray  # (T, 2) float64 normalized capture space
    mapped_xy: np.ndarray  # (T, 2) float64 canvas pixels before OneEuro
    filtered_xy: np.ndarray  # (T, 2) float64 cursor output (OneEuro when appending, mapped when hovering)
    pen_state: np.ndarray  # (T,) <U8 ('INK' or 'TRANSIT')
    append_mask: np.ndarray  # (T,) bool True when appended to stroke
    strokes: tuple[np.ndarray, ...]  # Completed canvas strokes matching VectorCanvas.strokes
    active_stroke: np.ndarray  # Open trailing points not ended by release


def config_from_session(session: DatasetSession) -> Config:
    """Reconstruct validated AirWrite Config from session metadata."""
    fc = dict(session.metadata.filter_config or {})
    known = set(Config.__dataclass_fields__.keys())
    kwargs: dict[str, Any] = {k: v for k, v in fc.items() if k in known}
    for tuple_key in ("reach_box", "ink_bgr", "background_bgr", "tuning_betas", "calibration_guide", "pinch_pair", "multi_finger_colors"):
        if tuple_key in kwargs and isinstance(kwargs[tuple_key], list):
            kwargs[tuple_key] = tuple(kwargs[tuple_key])
    if "trigger_mode" not in kwargs:
        if session.metadata.trigger_type == TriggerType.PINCH.value:
            kwargs["trigger_mode"] = "pinch"
        elif session.metadata.trigger_type == TriggerType.TOGGLE_SPACE.value:
            kwargs["trigger_mode"] = "toggle_space"
        else:
            kwargs["trigger_mode"] = "space"
    if "preferred_handedness" not in kwargs:
        kwargs["preferred_handedness"] = session.metadata.hand
    return Config(**kwargs).validate()


def _pinch_ratio_from_landmarks(lm: np.ndarray, config: Config) -> float:
    scale = float(np.linalg.norm(lm[config.middle_mcp, :2] - lm[config.wrist, :2]))
    if scale <= np.finfo(float).eps:
        return math.inf
    pa, pb = getattr(config, "pinch_pair", ("thumb", "index"))
    ia = config.fingers.get(pa, config.thumb_tip)
    ib = config.fingers.get(pb, config.index_tip)
    return float(np.linalg.norm(lm[ia, :2] - lm[ib, :2]) / scale)


def derive_pen_state_with_controller(
    trigger_signal: np.ndarray,
    tracking_valid: np.ndarray,
    config: Config | None = None,
    *,
    trigger_type: str = TriggerType.PINCH.value,
    initial_require_fresh: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive pen state ('INK'/'TRANSIT') using the existing PinchTrigger + PenController."""
    cfg = config if config is not None else Config()
    n = int(trigger_signal.shape[0])
    pen = PenController(cfg)
    pen.require_fresh_trigger = bool(initial_require_fresh)
    pinch = PinchTrigger(cfg)
    states = []
    append_mask = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        valid = bool(tracking_valid[i])
        sig = float(trigger_signal[i])
        if trigger_type in (TriggerType.HOLD_SPACE.value, TriggerType.TOGGLE_SPACE.value) or cfg.trigger_mode in ("space", "toggle_space"):
            trigger = bool(math.isfinite(sig) and sig >= 0.5)
        else:
            trigger = pinch.update(sig) if (valid and math.isfinite(sig)) else pinch.active
        event = pen.update(valid, trigger)
        is_ink = (pen.state.value == "WRITING")
        states.append(PenStateLabel.INK.value if is_ink else PenStateLabel.TRANSIT.value)
        append_mask[i] = bool(event.append)

    return np.asarray(states, dtype="U8"), append_mask


def replay_filtered(
    session: DatasetSession,
    config: Config | None = None,
    *,
    landmark_index: int | None = None,
    initial_require_fresh: bool = True,
) -> ReplayResult:
    """Reproduce the live HandTracker + InkSession filtering path from landmarks_raw."""
    session.normalize_and_validate()
    cfg = config.validate() if config is not None else config_from_session(session)
    # Default follows track_selected_finger flag unless landmark_index explicitly overridden.
    if landmark_index is not None:
        pen_idx = int(landmark_index)
    elif getattr(cfg, "track_selected_finger", False):
        pen_idx = cfg.fingers.get(cfg.pen_finger, cfg.index_tip)
    else:
        pen_idx = cfg.index_tip
    if not 0 <= pen_idx < 21:
        raise ValueError(f"landmark_index must be in [0, 20], got {pen_idx}")

    n = session.num_frames
    raw_xy = np.full((n, 2), np.nan, dtype=np.float64)
    mapped_xy = np.full((n, 2), np.nan, dtype=np.float64)
    filtered_xy = np.full((n, 2), np.nan, dtype=np.float64)
    append_mask = np.zeros(n, dtype=np.bool_)
    pen_states: list[str] = []

    pen = PenController(cfg)
    pen.require_fresh_trigger = bool(initial_require_fresh)
    pinch = PinchTrigger(cfg)
    flt = OneEuro2D(cfg)

    completed_strokes: list[np.ndarray] = []
    active: list[tuple[float, float]] = []

    for i in range(n):
        t = float(session.t[i])
        lm = session.landmarks_raw[i]
        pt = lm[pen_idx, :2]
        valid = bool(session.tracking_valid[i]) and bool(np.isfinite(pt).all())
        sig = float(session.trigger_signal[i])

        if cfg.trigger_mode in ("space", "toggle_space"):
            trigger = bool(math.isfinite(sig) and sig >= 0.5)
        else:
            ratio = sig if math.isfinite(sig) else (_pinch_ratio_from_landmarks(lm, cfg) if valid else math.inf)
            trigger = pinch.update(ratio) if valid else pinch.active

        event = pen.update(valid, trigger)
        if event.end and active:
            completed_strokes.append(np.asarray(active, dtype=np.float64))
            active = []
        if event.reset_filter:
            flt.reset()
        if event.start:
            if active:
                completed_strokes.append(np.asarray(active, dtype=np.float64))
            active = []

        if valid:
            rx, ry = float(pt[0]), float(pt[1])
            raw_xy[i] = (rx, ry)
            p_scale = None
            if np.isfinite(lm[cfg.middle_mcp, :2]).all() and np.isfinite(lm[cfg.wrist, :2]).all():
                p_scale = float(np.linalg.norm(lm[cfg.middle_mcp, :2] - lm[cfg.wrist, :2]))
            mx, my = map_reach((rx, ry), cfg)
            mapped_xy[i] = (mx, my)
            try:
                fx, fy = flt.update((mx, my), t, palm_scale=p_scale)
            except ValueError:
                fx, fy = mx, my
            filtered_xy[i] = (fx, fy)
            if event.append:
                min_d = float(getattr(cfg, "min_point_dist_px", 0.0) or 0.0)
                if (not active) or min_d <= 0.0 or math.hypot(fx - active[-1][0], fy - active[-1][1]) >= min_d:
                    active.append((fx, fy))
                    append_mask[i] = True

        pen_states.append(
            PenStateLabel.INK.value if pen.state.value == "WRITING" else PenStateLabel.TRANSIT.value
        )

    active_arr = np.asarray(active, dtype=np.float64) if active else np.zeros((0, 2), dtype=np.float64)
    return ReplayResult(
        t=session.t.copy(),
        raw_xy=raw_xy,
        mapped_xy=mapped_xy,
        filtered_xy=filtered_xy,
        pen_state=np.asarray(pen_states, dtype="U8"),
        append_mask=append_mask,
        strokes=tuple(completed_strokes),
        active_stroke=active_arr,
    )
