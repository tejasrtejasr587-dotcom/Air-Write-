"""Anti-vibration, low-lag smoothing pipeline, retraction-hook trimming, and corner-preserving splines.

Pure Python + NumPy (zero GUI / OpenCV dependency) so headless tests and
training scripts can import it directly.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Iterable, Sequence


Point2D = tuple[float, float]


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _one_euro_alpha(cutoff_hz: float, dt_s: float) -> float:
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * max(1e-4, cutoff_hz) * max(1e-6, dt_s)))


@dataclass
class SmoothingConfig:
    """Parameters for the 3-stage anti-vibration + low-lag filter stack."""

    # Stage A — Causal spike rejection
    spike_guard_enabled: bool = True
    spike_abs_px: float = 12.0
    spike_step_mult: float = 2.8

    # Stage B — Soft radial micro-tremor deadband (hysteresis anchor)
    deadband_px: float | None = 3.0
    deadzone_radius_norm: float = 0.0022
    deadzone_min_px: float = 2.1
    deadzone_max_px: float = 6.0
    deadzone_fade_speed_px_s: float = 180.0
    canvas_scale_px: float = 960.0

    # Stage C — Scale-consistent tuned 2D One-Euro + velocity noise floor + optional EMA post-glide
    min_cutoff_hz: float = 0.45
    beta: float = 0.20
    d_cutoff_hz: float = 0.80
    d_cutoff_lead_hz: float = 5.0
    vel_deadzone_px_s: float = 35.0
    ema_post_alpha: float = 1.0
    predictive_lead_max_ms: float = 6.0
    lead_start_speed_px_s: float = 42.0
    lead_full_speed_px_s: float = 220.0
    lead_reversal_cos_floor: float = 0.45


class MedianSpikeFilter3:
    """Causal 3-sample outlier guard that strips isolated spikes with minimal curve lag.

    When a single sample leaps far beyond the recent step baseline, it is held
    at the previous accepted point for one frame. If the following sample stays
    near the jump (a genuine fast flick), tracking snaps forward immediately;
    if it returns near the baseline (an isolated spike), zero spike leaks out.
    """

    def __init__(self, *, abs_px: float = 12.0, step_mult: float = 2.8) -> None:
        self.abs_px = float(abs_px)
        self.step_mult = float(step_mult)
        self._window: deque[Point2D] = deque(maxlen=3)
        self._steps: deque[float] = deque(maxlen=5)
        self._pending_spike: Point2D | None = None
        self._last_out: Point2D | None = None

    def reset(self) -> None:
        self._window.clear()
        self._steps.clear()
        self._pending_spike = None
        self._last_out = None

    def update(self, point: Sequence[float]) -> Point2D:
        px, py = float(point[0]), float(point[1])
        if self._last_out is None:
            self._window.append((px, py))
            self._last_out = (px, py)
            return (px, py)

        prev = self._last_out
        step = math.hypot(px - prev[0], py - prev[1])

        if self._pending_spike is not None:
            spike_pt = self._pending_spike
            self._pending_spike = None
            dist_to_spike = math.hypot(px - spike_pt[0], py - spike_pt[1])
            dist_spike_prev = math.hypot(spike_pt[0] - prev[0], spike_pt[1] - prev[1])
            # Genuine sustained fast move: accept immediately.
            if dist_to_spike < 0.7 * dist_spike_prev and step > self.abs_px * 0.5:
                self._window.append((px, py))
                self._steps.append(min(step, 120.0))
                self._last_out = (px, py)
                return (px, py)
            # Isolated spike returned near previous baseline: discard spike cleanly.
            self._window.append((px, py))
            self._steps.append(min(step, 120.0))
            self._last_out = (px, py)
            return (px, py)

        if len(self._window) >= 2:
            if self._steps:
                sorted_s = sorted(self._steps)
                med_step = sorted_s[len(sorted_s) // 2]
            else:
                med_step = 4.0
            threshold = max(self.abs_px, self.step_mult * max(med_step, 3.0))
            if step > threshold:
                self._pending_spike = (px, py)
                # Hold at previous accepted point for 1 frame (0 px spike leak).
                return prev

        self._window.append((px, py))
        self._steps.append(min(step, 120.0))
        self._last_out = (px, py)
        return (px, py)


class MicroDeadzone:
    """Velocity-faded soft-threshold deadzone suppressing stationary tremor without sticky jumps."""

    def __init__(
        self,
        *,
        deadband_px: float | None = None,
        radius_norm: float = 0.0022,
        canvas_scale_px: float = 960.0,
        min_px: float = 2.1,
        max_px: float = 6.0,
        fade_speed_px_s: float = 180.0,
    ) -> None:
        self.deadband_px = float(deadband_px) if deadband_px is not None else None
        self.radius_norm = float(radius_norm)
        self.canvas_scale_px = float(canvas_scale_px)
        self.min_px = float(min_px)
        self.max_px = float(max_px)
        self.fade_speed_px_s = max(1.0, float(fade_speed_px_s))
        self._anchor: Point2D | None = None

    def reset(self) -> None:
        self._anchor = None

    @property
    def base_radius_px(self) -> float:
        if self.deadband_px is not None:
            return max(0.0, float(self.deadband_px))
        return _clamp(self.radius_norm * self.canvas_scale_px, self.min_px, self.max_px)

    def update(self, point: Sequence[float], speed_px_s: float = 0.0, *, palm_scale: float | None = None) -> Point2D:
        px, py = float(point[0]), float(point[1])
        if self._anchor is None:
            self._anchor = (px, py)
            return (px, py)
        ax, ay = self._anchor
        dx, dy = px - ax, py - ay
        dist = math.hypot(dx, dy)
        scale_factor = 1.0
        if palm_scale is not None and math.isfinite(palm_scale) and palm_scale > 1e-4:
            scale_factor = _clamp(palm_scale / 0.22, 0.75, 1.35)
        r_base = self.base_radius_px * scale_factor
        # Hold anchor rock-steady when stationary; blend smoothly to 1:1 once moving fast.
        fade_spd = _clamp(1.0 - max(0.0, float(speed_px_s)) / self.fade_speed_px_s, 0.0, 1.0)
        fade_dist = _clamp(1.0 - max(0.0, dist - r_base) / max(1.0, r_base * 2.5), 0.0, 1.0)
        r = r_base * max(fade_spd * 0.85, fade_dist) if dist <= r_base * 3.5 else 0.0
        if r <= 1e-4:
            self._anchor = (px, py)
            return (px, py)
        if dist <= r:
            return (ax, ay)
        # C0 continuous pull-string soft offset: zero snap when departing deadband.
        pull = (dist - r) / dist
        ax += dx * pull
        ay += dy * pull
        self._anchor = (ax, ay)
        return (ax, ay)


class AntiVibrationFilter2D:
    """3-stage smoothing stack: MedianSpikeFilter3 -> OneEuro + bounded lead -> MicroDeadzone."""

    def __init__(self, config: SmoothingConfig | None = None) -> None:
        self.config = config if config is not None else SmoothingConfig()
        self.spike_filter = MedianSpikeFilter3(
            abs_px=self.config.spike_abs_px,
            step_mult=self.config.spike_step_mult,
        )
        self.deadzone = MicroDeadzone(
            deadband_px=self.config.deadband_px,
            radius_norm=self.config.deadzone_radius_norm,
            canvas_scale_px=self.config.canvas_scale_px,
            min_px=self.config.deadzone_min_px,
            max_px=self.config.deadzone_max_px,
            fade_speed_px_s=self.config.deadzone_fade_speed_px_s,
        )
        self.reset()

    def reset(self) -> None:
        self.spike_filter.reset()
        self.deadzone.reset()
        self._timestamp: float | None = None
        self._raw_x = self._raw_y = 0.0
        self._val_x = self._val_y = 0.0
        self._dx = self._dy = 0.0
        self._ldx = self._ldy = 0.0
        self._prev_vx = self._prev_vy = 0.0
        self._has_prev_v = False
        self._ema_x: float | None = None
        self._ema_y: float | None = None
        self._samples = 0

    def update(self, point: Sequence[float], timestamp: float, *, palm_scale: float | None = None) -> Point2D:
        px, py = float(point[0]), float(point[1])
        ts = float(timestamp)
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(ts)):
            raise ValueError("Filter samples must be finite")

        if self.config.spike_guard_enabled:
            sx, sy = self.spike_filter.update((px, py))
        else:
            sx, sy = px, py

        if self._timestamp is None:
            self._timestamp = ts
            self._raw_x = self._val_x = sx
            self._raw_y = self._val_y = sy
            self._samples = 1
            return self.deadzone.update((sx, sy), 0.0, palm_scale=palm_scale)

        dt = ts - self._timestamp
        if dt <= 0.0:
            raise ValueError("Filter timestamps must strictly increase")

        # Stage C1: dual-rate velocity estimate.
        # Slow gate velocity (0.75 Hz) averages zero-mean stationary tremor to ~0 px/s,
        # while fast lead velocity (4.5 Hz) stays tangent on brisk curves without radial lag.
        raw_vx = (sx - self._raw_x) / dt
        raw_vy = (sy - self._raw_y) / dt
        ad = _one_euro_alpha(self.config.d_cutoff_hz, dt)
        self._dx += ad * (raw_vx - self._dx)
        self._dy += ad * (raw_vy - self._dy)
        adl = _one_euro_alpha(self.config.d_cutoff_lead_hz, dt)
        self._ldx += adl * (raw_vx - self._ldx)
        self._ldy += adl * (raw_vy - self._ldy)
        # Velocity noise floor: tiny oscillations cannot inflate cutoff frequency.
        vel_floor = max(0.0, float(self.config.vel_deadzone_px_s))
        eff_dx = 0.0 if abs(self._dx) < vel_floor else self._dx
        eff_dy = 0.0 if abs(self._dy) < vel_floor else self._dy
        speed = math.hypot(eff_dx, eff_dy)

        # Raise cutoff aggressively only when smoothed velocity confirms intentional motion.
        motion_speed = max(0.0, speed - self.config.lead_start_speed_px_s)
        cutoff = self.config.min_cutoff_hz + self.config.beta * motion_speed
        a = _one_euro_alpha(cutoff, dt)
        self._val_x += a * (sx - self._val_x)
        self._val_y += a * (sy - self._val_y)
        self._raw_x, self._raw_y = sx, sy
        self._timestamp = ts
        self._samples += 1

        # Stage C2: bounded reversal-safe predictive lead [0, 18] ms.
        fx, fy = self._val_x, self._val_y
        lead_max_ms = _clamp(float(self.config.predictive_lead_max_ms), 0.0, 18.0)
        if lead_max_ms > 0.0 and self._samples >= 3 and speed > self.config.lead_start_speed_px_s:
            lead_speed = math.hypot(self._ldx, self._ldy)
            rev_gain = 1.0
            if self._has_prev_v and lead_speed > 1e-3:
                prev_speed = math.hypot(self._prev_vx, self._prev_vy)
                if prev_speed > 1e-3:
                    cos_ang = (self._ldx * self._prev_vx + self._ldy * self._prev_vy) / (lead_speed * prev_speed)
                    floor_c = self.config.lead_reversal_cos_floor
                    if cos_ang <= floor_c:
                        rev_gain = 0.0
                    else:
                        rev_gain = _clamp((cos_ang - floor_c) / max(1e-3, 1.0 - floor_c), 0.0, 1.0)
            spd_gain = _clamp(
                (speed - self.config.lead_start_speed_px_s)
                / max(1.0, self.config.lead_full_speed_px_s - self.config.lead_start_speed_px_s),
                0.0,
                1.0,
            )
            lead_s = (lead_max_ms * 0.001) * spd_gain * rev_gain
            fx += self._ldx * lead_s
            fy += self._ldy * lead_s

        self._prev_vx, self._prev_vy = self._ldx, self._ldy
        self._has_prev_v = True

        # Stage B: soft radial micro-tremor deadband (0.0 px wobble when stationary).
        out_x, out_y = self.deadzone.update((fx, fy), speed, palm_scale=palm_scale)

        # Optional gentle EMA post-glide (ultra_smooth preset).
        ema_a = _clamp(float(self.config.ema_post_alpha), 0.05, 1.0)
        if ema_a < 1.0 - 1e-6:
            if self._ema_x is None or self._ema_y is None:
                self._ema_x, self._ema_y = out_x, out_y
            else:
                self._ema_x += ema_a * (out_x - self._ema_x)
                self._ema_y += ema_a * (out_y - self._ema_y)
            return (self._ema_x, self._ema_y)
        self._ema_x, self._ema_y = out_x, out_y
        return (out_x, out_y)


def _segment_lengths(points: Sequence[Point2D]) -> list[float]:
    return [
        math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
        for i in range(1, len(points))
    ]


def turn_angle_deg(p0: Sequence[float], p1: Sequence[float], p2: Sequence[float]) -> float:
    """Interior turning angle in degrees at p1 (0 = straight, 180 = full reversal)."""
    v1x, v1y = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
    v2x, v2y = float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 <= 1e-6 or n2 <= 1e-6:
        return 0.0
    cos_a = _clamp((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos_a))


def sample_catmull_rom_corners(
    points: Sequence[Sequence[float]],
    *,
    corner_degrees: float = 60.0,
    samples_per_segment: int = 10,
) -> list[Point2D]:
    """Centripetal Catmull-Rom spline preserving sharp corners (>= corner_degrees)."""
    pts: list[Point2D] = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
    n = len(pts)
    if n <= 2:
        return pts

    # Split polyline into smooth sub-chains at sharp corners so corners have 0 px error.
    split_indices = [0]
    for i in range(1, n - 1):
        if turn_angle_deg(pts[i - 1], pts[i], pts[i + 1]) >= corner_degrees:
            split_indices.append(i)
    split_indices.append(n - 1)

    out: list[Point2D] = []
    segs = max(2, int(samples_per_segment))
    for s_idx in range(len(split_indices) - 1):
        a = split_indices[s_idx]
        b = split_indices[s_idx + 1]
        chain = pts[a : b + 1]
        if len(chain) <= 2:
            if not out:
                out.extend(chain)
            else:
                out.extend(chain[1:])
            continue
        # Reflected phantom endpoints maintain smooth tangent without overshooting corners.
        p_start = (2.0 * chain[0][0] - chain[1][0], 2.0 * chain[0][1] - chain[1][1])
        p_end = (2.0 * chain[-1][0] - chain[-2][0], 2.0 * chain[-1][1] - chain[-2][1])
        ext = [p_start, *chain, p_end]
        for i in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            t0 = 0.0
            t1 = t0 + max(1e-4, math.hypot(p1[0] - p0[0], p1[1] - p0[1])) ** 0.5
            t2 = t1 + max(1e-4, math.hypot(p2[0] - p1[0], p2[1] - p1[1])) ** 0.5
            t3 = t2 + max(1e-4, math.hypot(p3[0] - p2[0], p3[1] - p2[1])) ** 0.5
            if not out:
                out.append(p1)
            for k in range(1, segs + 1):
                t = t1 + (t2 - t1) * (k / segs)
                a1x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
                a1y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
                a2x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
                a2y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
                a3x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
                a3y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]
                b1x = (t2 - t) / (t2 - t0) * a1x + (t - t0) / (t2 - t0) * a2x
                b1y = (t2 - t) / (t2 - t0) * a1y + (t - t0) / (t2 - t0) * a2y
                b2x = (t3 - t) / (t3 - t1) * a2x + (t - t1) / (t3 - t1) * a3x
                b2y = (t3 - t) / (t3 - t1) * a2y + (t - t1) / (t3 - t1) * a3y
                cx = (t2 - t) / (t2 - t1) * b1x + (t - t1) / (t2 - t1) * b2x
                cy = (t2 - t) / (t2 - t1) * b1y + (t - t1) / (t2 - t1) * b2y
                out.append((cx, cy))
    return out


def trim_retraction_hooks(
    points: Sequence[Sequence[float]],
    *,
    hook_angle_deg: float = 55.0,
    max_tail_frac: float = 0.22,
    max_tail_points: int = 8,
    dot_length_px: float = 4.0,
) -> tuple[list[Point2D], int, int, list[dict]]:
    """Trim accidental onset/exit 'apostrophe' retraction hooks reversibly.

    Returns ``(kept_points, kept_start_idx, kept_end_idx, removed_segments)``
    where ``kept_points == raw[kept_start_idx:kept_end_idx]``. Dots and long
    genuine letter limbs (e.g., V/M/L strokes) are strictly preserved.
    """
    raw: list[Point2D] = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
    n = len(raw)
    if n <= 4:
        return raw, 0, n, []

    seg_lens = _segment_lengths(raw)
    total_len = sum(seg_lens)
    if total_len <= max(dot_length_px * 2.5, 1e-4):
        return raw, 0, n, []

    sorted_lens = sorted(seg_lens)
    med_step = max(sorted_lens[len(sorted_lens) // 2], 1e-4)
    max_hook_len = total_len * max_tail_frac
    win = min(max_tail_points, max(2, n // 4))

    # Detect exit retraction hook (short curl/reversal or abrupt spike tail near end).
    kept_end = n
    removed: list[dict] = []
    tail_len = 0.0
    for i in range(n - 2, max(1, n - 1 - win), -1):
        tail_len += seg_lens[i]
        if tail_len > max_hook_len:
            break
        ang = turn_angle_deg(raw[i - 1], raw[i], raw[i + 1])
        # Also detect sharp multi-point direction change vs prior chord.
        chord_ang = 0.0
        if i >= 3:
            chord_ang = turn_angle_deg(raw[i - 3], raw[i], raw[n - 1])
        step_spike = seg_lens[i] > 2.2 * med_step and tail_len <= max_hook_len
        if ang >= hook_angle_deg or chord_ang >= hook_angle_deg + 15.0 or step_spike:
            # Verify this is not simply a closing segment of a tight loop returning gently.
            if i + 1 < n and (ang >= hook_angle_deg or step_spike):
                kept_end = i + 1
                break

    # Detect onset retraction hook (short curl/reversal or spike lead near start).
    kept_start = 0
    head_len = 0.0
    for i in range(1, min(kept_end - 2, win)):
        head_len += seg_lens[i - 1]
        if head_len > max_hook_len:
            break
        ang = turn_angle_deg(raw[i - 1], raw[i], raw[i + 1])
        step_spike = seg_lens[i - 1] > 2.2 * med_step and head_len <= max_hook_len
        if ang >= hook_angle_deg or step_spike:
            kept_start = i
            break

    # Never collapse a stroke to < 2 points.
    if kept_end - kept_start < 2:
        return raw, 0, n, []

    if kept_start > 0:
        removed.append({"kind": "onset_hook", "start_idx": 0, "end_idx": kept_start + 1, "points": raw[: kept_start + 1]})
    if kept_end < n:
        removed.append({"kind": "exit_hook", "start_idx": kept_end - 1, "end_idx": n, "points": raw[kept_end - 1 :]})

    return raw[kept_start:kept_end], kept_start, kept_end, removed
