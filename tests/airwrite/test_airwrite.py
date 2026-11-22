from dataclasses import replace
import json
import math
from pathlib import Path
import threading
import cv2
import numpy as np
import pytest

from airwrite.config import Config
from airwrite.tracker import Detection, HandTracker, LatestFrameCapture, MediaPipeDetector, Reason, TimestampGate, TrackResult, bbox_iou
from airwrite.pen_controller import PenController, PinchTrigger, State
from airwrite.filters import OneEuro2D, map_reach, preview_point
from airwrite.canvas import Canvas, Stroke, draw_stroke, smooth_path
from airwrite.main import parse_args
from airwrite.session import InkSession
from airwrite.tune_filter import measure_sequence


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def advance(self, dt=1 / 30):
        self.now += dt
        return self.now


def hand(x=0.3, confidence=0.95, handedness="Right"):
    lm = np.tile([x + 0.1, 0.5, 0], (21, 1))
    lm[0, :2], lm[9, :2] = [x + 0.1, 0.6], [x + 0.1, 0.4]
    lm[4, :2], lm[8, :2] = [x + 0.08, 0.5], [x + 0.12, 0.5]
    lm[1, :2], lm[2, :2] = [x, 0.4], [x + 0.2, 0.6]
    return Detection(lm, confidence, handedness)


def track(clock, point=(0.3, 0.3), valid=True, ratio=0.5):
    return TrackResult(valid, Reason.OK if valid else Reason.NO_HAND, point if valid else None,
                       0.2, ratio, clock.advance())


def feed(session, clock, active, point=(0.3, 0.3), valid=True):
    session.update(track(clock, point, valid, 0.2 if active else 0.5), active)


def test_overlap_iou_point_two():
    tracker = HandTracker(Config())
    a, b = hand(), hand(0.3 + 0.2 * 2 / 3)
    assert bbox_iou(a.bbox, b.bbox) == pytest.approx(0.2)
    assert tracker.update([a], 0, 0).valid
    result = tracker.update([b, a], 1 / 30, 1 / 30)
    assert not result.valid and result.reason == Reason.HIJACK_OVERLAP


@pytest.mark.parametrize("trigger", ["space", "pinch"])
def test_no_bridge_after_five_invalid_frames(trigger):
    config = Config(trigger_mode=trigger, canvas_width=1001, canvas_height=601)
    session, clock = InkSession(config), FakeClock()
    feed(session, clock, False)
    for _ in range(5):
        feed(session, clock, True)
    assert session.pen.state == State.WRITING
    pre = map_reach((0.3, 0.3), config)
    post_point = (0.58, 0.3)
    post = map_reach(post_point, config)
    assert post[0] - pre[0] == pytest.approx(400)
    for _ in range(5):
        feed(session, clock, True, valid=False)
    assert session.pen.state == State.SUSPENDED
    for _ in range(6):
        feed(session, clock, True, post_point)
    assert session.pen.state == State.HOVER
    assert len(session.canvas.strokes) == 1 and session.canvas.active is None
    feed(session, clock, False, post_point)
    for _ in range(5):
        feed(session, clock, True, post_point)
    feed(session, clock, False, post_point)
    assert len(session.canvas.strokes) == 2
    assert session.canvas.strokes[1].points[0] == pytest.approx(post)
    for stroke in session.canvas.strokes:
        assert np.ptp(np.asarray(stroke.points)[:, 0]) < 1
    image = session.canvas.render()
    assert np.all(image[round(pre[1]), round((pre[0] + post[0]) / 2)] == 255)


def test_stale_151_ms_suspends_and_150_is_allowed():
    tracker, session = HandTracker(Config()), InkSession(Config())
    assert tracker.update([hand()], 0.0, 0.150).valid
    stale = tracker.update([hand()], 1, 1.151)
    assert stale.reason == Reason.STALE
    session.update(stale)
    assert session.pen.state == State.SUSPENDED


def test_hysteresis_and_threshold_equality():
    pinch = PinchTrigger(Config())
    assert [pinch.update(v) for v in (0.30, 0.27, 0.33, 0.39)] == [False, True, True, False]
    assert [pinch.update(v) for v in (0.28, 0.279, 0.28, 0.38, 0.379, 0.381, 0.38)] == [False, True, True, True, True, False, False]


def test_reach_mapping_clamp_and_mirror_glyph():
    c = Config(canvas_width=701, canvas_height=701)
    assert map_reach((0.15, 0.15), c) == (0, 0)
    assert map_reach((0.85, 0.85), c) == (700, 700)
    assert map_reach((-1, 3), c) == (0, 700)
    assert map_reach((0.5, 0.5), c) == (350, 350)
    glyph_b = [(0.3, 0.2), (0.3, 0.7), (0.55, 0.7), (0.6, 0.5), (0.3, 0.45)]
    paths = [[map_reach(p, replace(c, mirror=mirror)) for p in glyph_b] for mirror in (True, False)]
    assert paths[0] == paths[1]
    assert paths[0][0][0] < paths[0][2][0]
    for p in glyph_b:
        assert preview_point(preview_point(p, True), True) == pytest.approx(p)


@pytest.mark.parametrize("points", [[(30, 30)], [(30, 30), (31.5, 30)]])
def test_dots_are_circles(points):
    c = Config(canvas_width=80, canvas_height=80)
    image = np.full((80, 80, 3), 255, np.uint8)
    stroke = Stroke(tuple(points))
    assert stroke.is_dot(c)
    draw_stroke(image, stroke, c)
    expected = np.full_like(image, 255)
    cv2.circle(expected, (30 * 256, 30 * 256), round(c.pen_width / 2 * 256), c.ink_bgr,
               -1, cv2.LINE_AA, shift=8)
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("letter", ["i", "j"])
def test_dotted_letters_keep_two_strokes(letter):
    canvas = Canvas(Config(canvas_width=100, canvas_height=100))
    canvas.start()
    for point in ([(50, 35), (50, 70)] if letter == "i" else [(50, 35), (50, 70), (40, 75), (30, 70)]):
        canvas.append(point)
    canvas.end()
    canvas.start()
    canvas.append((50, 20))
    canvas.end()
    assert len(canvas.strokes) == 2 and canvas.strokes[1].is_dot(canvas.config)
    assert (canvas.render()[20, 50] < 255).all()


@pytest.mark.parametrize("points,corner", [
    ([(10, 10), (10, 30), (10, 60), (40, 60), (70, 60)], (10, 60)),
    ([(40, 10), (40, 40), (20, 40), (60, 40)], (40, 40)),
])
def test_corner_vertices_remain_exact(points, corner):
    smoothed = smooth_path(points, Config())
    assert np.min(np.linalg.norm(smoothed - corner, axis=1)) < 1
    for p in points:
        assert np.min(np.linalg.norm(smoothed - p, axis=1)) < 1e-10


def test_deviation_bound_and_duplicate_points():
    config = Config(corner_degrees=180)
    raw = np.array([(10, 10), (80, 10), (82, 20), (150, 55)], float)
    smoothed = smooth_path(raw, config)
    for i in range(len(raw) - 1):
        block = smoothed[i * config.spline_samples:(i + 1) * config.spline_samples + 1]
        chord = np.linspace(raw[i], raw[i + 1], config.spline_samples + 1)
        assert np.max(np.linalg.norm(block - chord, axis=1)) <= config.max_deviation_px + 1e-10
    repeated = smooth_path([(10, 10), (10, 10), (20, 20), (20, 20), (30, 20)], config)
    assert np.isfinite(repeated).all()


def test_paused_ignores_input_and_requires_fresh_trigger():
    session, clock = InkSession(Config(trigger_mode="space")), FakeClock()
    feed(session, clock, False)
    feed(session, clock, True)
    session.pause()
    before = session.canvas.render()
    for active, valid in [(False, False), (False, True), (True, True)]:
        feed(session, clock, active, (0.8, 0.8), valid)
    assert session.pen.state == State.PAUSED
    np.testing.assert_array_equal(session.canvas.render(), before)
    session.resume()
    feed(session, clock, True)
    assert session.pen.state == State.HOVER
    feed(session, clock, False)
    feed(session, clock, True)
    assert session.pen.state == State.WRITING


def test_monotonic_timestamps_drop_old_frames_and_distinct_ms():
    gate = TimestampGate()
    result = [gate.accept(t) for t in (1.0, 1.033, 1.02, 1.033, 1.0331, 1.0332, 1.1)]
    assert result == [1000, 1033, None, None, 1034, 1035, 1100]


def test_adapter_does_not_infer_out_of_order_frames():
    detector = MediaPipeDetector.__new__(MediaPipeDetector)
    detector.gate = TimestampGate()
    detector.gate.accept(1.0)
    assert detector.detect(None, 0.9) is None


def test_preferred_hand_continuity_confidence_jump_and_lock_expiry():
    tracker = HandTracker(Config(preferred_handedness="Left"))
    right, left = hand(0.1), hand(0.65, handedness="Left")
    result = tracker.update([right, left], 0, 0)
    assert result.point_xy[0] > 0.7
    assert tracker.update([left, right], 0.033, 0.033).valid
    weak = hand(0.65, confidence=0.1, handedness="Left")
    assert tracker.update([right, weak], 0.066, 0.066).reason == Reason.LOW_CONFIDENCE
    assert tracker.update([right], 0.099, 0.099).reason == Reason.JUMP
    assert not tracker.update([], 0.567, 0.567).valid
    assert tracker.centroid is None
    assert tracker.update([right], 0.600, 0.600).valid


@pytest.mark.parametrize("finger", list(Config().fingers))
def test_index_only_always_landmark_8(finger):
    """Every finger selection returns landmark 8; no fallback pen sources."""
    c = Config(pen_finger=finger)
    detection = hand()
    result = HandTracker(c).update([detection], 0, 0)
    expected = detection.landmarks[8, :2]  # landmark 8 only, always
    assert result.point_xy == pytest.approx(expected)
    assert result.palm_scale == pytest.approx(0.2)
    assert result.pinch_ratio == pytest.approx(0.2)



def test_settle_points_restart_each_stroke():
    session, clock = InkSession(Config()), FakeClock()
    for _ in range(2):
        feed(session, clock, False)
        feed(session, clock, True)
        feed(session, clock, True)
        assert session.canvas.active == []
        feed(session, clock, True)
        assert len(session.canvas.active) == 1
        feed(session, clock, False)
    assert len(session.canvas.strokes) == 2


def test_recovery_consumes_trigger_edges():
    pen = PenController(Config(trigger_mode="space"))
    pen.update(False, False)
    pen.update(True, False)
    pen.update(True, True)
    assert not pen.update(True, True).start
    assert pen.state == State.HOVER
    assert not pen.update(True, True).start
    pen.update(True, False)
    assert pen.update(True, True).start


def test_filter_uses_real_time_and_reset():
    c = Config(beta=0)
    a, b = OneEuro2D(c), OneEuro2D(c)
    a.update((0, 0), 0)
    b.update((0, 0), 0)
    assert a.update((100, 100), 0.01)[0] < b.update((100, 100), 0.1)[0]
    with pytest.raises(ValueError):
        a.update((100, 100), 0.01)
    a.reset()
    assert a.update((400, 400), 10) == (400, 400)


def test_fresh_frame_after_unobserved_capture_gap_suspends():
    tracker = HandTracker(Config())
    assert tracker.update([hand()], 0, 0).valid
    result = tracker.update([hand()], 0.151, 0.151)
    assert result.reason == Reason.STALE and not result.valid


def test_jump_allowance_scales_with_sample_interval():
    slow, fast = HandTracker(Config()), HandTracker(Config())
    slow.update([hand()], 0, 0)
    fast.update([hand()], 0, 0)
    shifted = hand(0.6)
    assert slow.update([shifted], 2 / 30, 2 / 30).valid
    assert fast.update([shifted], 1 / 30, 1 / 30).reason == Reason.JUMP


def test_degenerate_palm_and_nonfinite_detection_are_invalid():
    tracker = HandTracker(Config())
    detection = hand()
    detection.landmarks[9] = detection.landmarks[0]
    assert tracker.update([detection], 0, 0).reason == Reason.LOW_CONFIDENCE
    detection.landmarks[8, 0] = math.nan
    assert tracker.update([detection], 1 / 30, 1 / 30).reason == Reason.LOW_CONFIDENCE


def test_canvas_history_save_and_new_stroke_invalidates_redo(tmp_path):
    canvas = Canvas(Config(canvas_width=100, canvas_height=100))
    for point in [(20, 20), (40, 40)]:
        canvas.start()
        canvas.append(point)
        canvas.end()
    canvas.undo()
    assert len(canvas.strokes) == 1
    canvas.redo()
    assert len(canvas.strokes) == 2
    canvas.save(tmp_path / "ink.png")
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "ink.png")), canvas.render())
    canvas.undo()
    canvas.start()
    canvas.append((60, 60))
    canvas.end()
    canvas.redo()
    assert len(canvas.strokes) == 2 and not canvas.redo_strokes
    canvas.clear()
    assert not canvas.strokes and np.all(canvas.render() == 255)


def test_config_roundtrip_and_invalid_boxes(tmp_path):
    config = Config(reach_box=(0.2, 0.1, 0.8, 0.9), beta=0.03)
    path = tmp_path / "config.json"
    config.save(path)
    assert Config.load(path) == config
    with pytest.raises(ValueError):
        replace(config, reach_box=(0.5, 0.5, 0.5, 0.9)).validate()
    with pytest.raises(ValueError):
        replace(config, beta=math.nan).validate()


def test_latest_frame_mailbox_and_capture_cleanup():
    done = threading.Event()
    class Capture:
        count = 0
        released = False

        def isOpened(self):
            return True

        def read(self):
            self.count += 1
            if self.count > 3:
                done.set()
                return False, None
            return True, np.full((2, 2, 3), self.count, np.uint8)

        def release(self):
            self.released = True

    fake, clock = Capture(), FakeClock()
    capture = LatestFrameCapture(0, clock=clock.advance, capture_factory=lambda _: fake).start()
    assert done.wait(2)
    capture.close(1)
    timestamp, frame = capture.take()
    assert timestamp == pytest.approx(0.1) and np.all(frame == 3)
    assert capture.take() is None and fake.released


def test_cli_keeps_no_argument_entry_and_exposes_options():
    _, args = parse_args([])
    assert args.camera is None
    _, args = parse_args(["--trigger", "space", "--finger", "ring", "--beta", "0.04", "--no-mirror"])
    assert (args.trigger, args.finger, args.beta, args.mirror) == ("space", "ring", 0.04, False)


def test_filter_measured_regression_thresholds():
    folder = Path(__file__).with_name("sequences")
    baseline = json.loads((folder / "baseline.json").read_text())
    config = Config(beta=baseline["beta"])
    stationary = measure_sequence(folder / "synthetic_stationary.csv", config)
    velocity = measure_sequence(folder / "synthetic_velocity.csv", config)
    assert stationary["jitter_reduction_percent"] >= baseline["minimum_jitter_reduction_percent"]
    assert velocity["lag_px"] < baseline["maximum_lag_px"]


def test_tuner_rejects_unlabelled_recordings(tmp_path):
    path = tmp_path / "recorded.csv"
    path.write_text("t,x,y,valid,target_x,target_y\n0,1,2,1,,\n")
    with pytest.raises(ValueError, match="ground truth"):
        measure_sequence(path, Config())


def test_pen_controller_dropout_tolerance_preserves_stroke():
    c = Config(trigger_mode="space", recovery_frames=3)
    pen = PenController(c)
    pen.update(True, False)
    assert pen.update(True, True).start
    assert pen.state == State.WRITING
    # 1 dropped frame must not terminate stroke
    ev1 = pen.update(False, True)
    assert not ev1.end and not ev1.append and pen.state == State.WRITING
    # Recovery on next frame continues writing seamlessly
    ev2 = pen.update(True, True)
    assert ev2.append and not ev2.start and pen.state == State.WRITING
    # Persistent dropout (3 frames) terminates stroke and suspends
    assert not pen.update(False, True).end
    assert not pen.update(False, True).end
    ev_end = pen.update(False, True)
    assert ev_end.end and pen.state == State.SUSPENDED


def test_circle_drawing_survives_transient_tracking_dropouts():
    c = Config(trigger_mode="space", canvas_width=1000, canvas_height=1000)
    session = InkSession(c)
    session.update(TrackResult(True, Reason.OK, (0.5, 0.5), 0.2, 0.5, 0.0), False)
    # Trace a full circle of 40 points
    n_points = 40
    for i in range(n_points):
        theta = 2 * math.pi * i / n_points
        x = 0.5 + 0.2 * math.cos(theta)
        y = 0.5 + 0.2 * math.sin(theta)
        t = (i + 1) / 30.0
        # Frame 15 drops tracking momentarily (e.g. 33ms camera/detector dropout)
        valid = (i != 15)
        res = TrackResult(valid, Reason.OK if valid else Reason.NO_HAND,
                          (x, y) if valid else None, 0.2, 0.5, t)
        session.update(res, space_held=True)
    # Release space
    session.update(TrackResult(True, Reason.OK, (0.7, 0.5), 0.2, 0.5, 1.5), space_held=False)
    # The circle must remain ONE single closed stroke with 39 recorded points (not truncated to C-shape)
    assert len(session.canvas.strokes) == 1
    stroke = session.canvas.strokes[0]
    assert len(stroke.points) == 39
    # Start and end points of the stroke must close near each other
    first, last = stroke.points[0], stroke.points[-1]
    assert math.hypot(last[0] - first[0], last[1] - first[1]) < 75

