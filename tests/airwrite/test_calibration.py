import json
from dataclasses import replace
import threading
import numpy as np
import pytest
from airwrite.config import Config
from airwrite.filters import map_reach, preview_point
from airwrite.tracker import Detection, HandTracker, LatestFrameCapture, Reason, TrackResult, TrackingWorker, physical_handedness
from core.calibration import CalibrationStep, CalibrationWizard, load_setup, tuned_config


def result(t, point=(0.5, 0.5), valid=True):
    return TrackResult(valid, Reason.OK if valid else Reason.NO_HAND, point if valid else None, 0.2, 0.5, t)


def hold(wizard, amplitude=0):
    wizard.update(result(0))
    for n in range(1, 61):
        wizard.update(result(n/30, (0.5 + amplitude * (-1)**n, 0.5)))


def trace(wizard):
    # Four sides of an actual rectangle, five samples each.
    points = ([(x, .2) for x in np.linspace(.2,.8,5)] +
              [(.8, y) for y in np.linspace(.2,.8,5)] +
              [(x,.8) for x in np.linspace(.8,.2,5)] +
              [(.2,y) for y in np.linspace(.8,.2,5)])
    for n, point in enumerate(points, 61):
        wizard.update(result(n/30, point))


def test_four_steps_measure_save_and_load(tmp_path):
    config = Config(setup_file=str(tmp_path/'my_setup.json'))
    wizard = CalibrationWizard(config)
    wizard.update(result(-1, (0.1,0.1)))
    assert wizard.step == CalibrationStep.ACQUIRE
    # A gap during Acquire requires a fresh next sample.
    wizard = CalibrationWizard(config)
    hold(wizard, .01)
    assert wizard.step == CalibrationStep.REACH
    assert wizard.jitter == pytest.approx(.01)
    assert len(wizard.samples) == 60
    trace(wizard)
    wizard.finish_trace()
    assert wizard.step == CalibrationStep.SAVE
    tuned = wizard.save()
    assert tuned.min_cutoff == .90 and tuned.reach_box == pytest.approx((.2,.2,.8,.8))
    saved = json.loads((tmp_path/'my_setup.json').read_text())
    assert saved['sample_count'] == len(saved['samples']) == 60
    assert saved['hold_duration_seconds'] >= 2
    assert saved['rms_jitter'] == pytest.approx(.01)
    assert load_setup(config).min_cutoff == .90
    assert wizard.step == CalibrationStep.DONE


def test_hold_requires_both_time_and_sample_count():
    wizard = CalibrationWizard(Config())
    wizard.update(result(0))
    for n in range(1, 60): wizard.update(result(n/30))
    assert wizard.step == CalibrationStep.HOLD
    wizard.update(result(2))
    assert wizard.step == CalibrationStep.REACH
    fast = CalibrationWizard(Config())
    for n in range(61): fast.update(result(n/60))
    assert fast.step == CalibrationStep.HOLD


@pytest.mark.parametrize('interruption', ['invalid', 'moving', 'gap', 'duplicate'])
def test_unsteady_hold_resets_measurement(interruption):
    wizard = CalibrationWizard(Config())
    for n in range(31): wizard.update(result(n/30))
    if interruption == 'invalid': wizard.update(result(31/30, valid=False))
    elif interruption == 'moving': wizard.update(result(31/30, (.65,.5)))
    elif interruption == 'gap': wizard.update(result(1.3))
    else: wizard.update(result(1))
    assert wizard.step == CalibrationStep.HOLD
    assert len(wizard.samples) == 0 and wizard.jitter is None


@pytest.mark.parametrize('jitter,cutoff', [(0,1.35),(.003,1.35),(.0055,1.125),(.008,.90),(.009,.90)])
def test_rms_tuning(jitter, cutoff):
    config = Config()
    assert tuned_config(config,jitter,config.reach_box).min_cutoff == pytest.approx(cutoff)


def test_reject_incomplete_and_invalid_calibration(tmp_path):
    wizard = CalibrationWizard(Config())
    with pytest.raises(ValueError): wizard.save(tmp_path/'my_setup.json')
    hold(wizard)
    with pytest.raises(ValueError): wizard.finish_trace()
    for n in range(61,81): wizard.update(result(n/30))
    with pytest.raises(ValueError): wizard.finish_trace()
    with pytest.raises(ValueError): tuned_config(Config(),float('nan'),(.2,.2,.8,.8))


def detection(index=(.5,.25), pip=(.5,.4), middle=(.7,.2)):
    lm = np.tile([.5,.5,0.],(21,1))
    lm[0,:2],lm[9,:2] = (.5,.6),(.5,.4)
    lm[8,:2],lm[6,:2],lm[12,:2] = index,pip,middle
    lm[4,:2] = (.45,.3)
    return Detection(lm,.99,'Right')


def test_index_gate_rejects_folded_tip_without_using_middle():
    tracker = HandTracker(Config(trigger_mode='space'))
    rejected = tracker.update([detection(index=(.5,.5))],0,0)
    assert not rejected.valid and rejected.reason == Reason.ANATOMY
    accepted = HandTracker(Config(trigger_mode='space')).update([detection()],0,0)
    assert accepted.point_xy == (.5,.25)


def test_tip_teleport_rejected_but_whole_hand_translation_allowed():
    tracker = HandTracker(Config(trigger_mode='space'))
    assert tracker.update([detection()],0,0).valid
    bad = tracker.update([detection(index=(.8,.25))],1/30,1/30)
    assert bad.reason == Reason.TIP_JUMP and not bad.valid
    moved = detection()
    moved.landmarks[:,:2] += (.1,0)
    assert tracker.update([moved],2/30,2/30).valid


def test_overlap_drops_lock_immediately():
    tracker = HandTracker(Config())
    assert tracker.update([detection()],0,0).valid
    r = tracker.update([detection(),detection()],1/30,1/30)
    assert r.reason == Reason.HIJACK_OVERLAP and tracker.centroid is None


def test_capture_flips_once_and_canvas_x_increases():
    frame = np.zeros((2,5,3),np.uint8)
    frame[:,0,:] = 200
    ready = threading.Event()
    class Camera:
        count = 0
        def isOpened(self): return True
        def read(self):
            self.count += 1
            if self.count == 1: return True, frame.copy()
            ready.set()
            return False,None
        def release(self): self.closed = True
    capture = LatestFrameCapture(0,capture_factory=lambda _: Camera()).start()
    assert ready.wait(2)
    capture.close(1)
    _, mirrored = capture.take()
    np.testing.assert_array_equal(mirrored, frame[:,::-1,:])
    assert physical_handedness('Left') == 'Right'
    assert physical_handedness('Right') == 'Left'
    # Physical user-right is camera-left before the single horizontal flip.
    raw_camera_x = [.7,.6,.5]
    canvas_x = [map_reach((1-x,.5),Config())[0] for x in raw_camera_x]
    assert canvas_x[0] < canvas_x[1] < canvas_x[2]
    assert preview_point((.2,.4), True) == (.2,.4)


def test_legacy_box_migration_happens_once(tmp_path):
    path = tmp_path/'old.json'
    path.write_text(json.dumps({'reach_box':[.1,.2,.6,.8],'mirror':False}))
    config = Config.load(path)
    assert config.reach_box == pytest.approx((.4,.2,.9,.8))
    config.save(path)
    assert Config.load(path).reach_box == config.reach_box


def test_pinch_release_survives_mailbox_replacement():
    worker = TrackingWorker(Config())
    worker.publish(replace(result(0),pinch_ratio=.2),None,30)
    worker.publish(replace(result(1/30),pinch_ratio=.5),None,30)
    worker.publish(replace(result(2/30),pinch_ratio=.2),None,30)
    newest = worker.take()
    assert newest[0].pinch_ratio == .2 and newest[3] == 1
