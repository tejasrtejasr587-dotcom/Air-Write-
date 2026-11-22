import json
import numpy as np
import pytest
from airwrite.config import Config
from core.web_practice import WebPractice


def feed(engine, t, x=.5, valid=True, writing=True):
    engine.observe(t, (x,.5) if valid else None, (x*960,320) if valid else None,
                   valid, "OK" if valid else "NO_HAND", writing, writing)


def test_state_and_stage_sequence(tmp_path):
    engine = WebPractice(Config(), tmp_path/'one')
    state = engine.state()
    assert state['stage'] == 'symbols' and state['index'] == 0
    assert state['total'] == 46 and not state['recording']
    assert not state['can_save'] and not state['completed']
    for _ in range(13): engine.skip()
    assert engine.state()['stage'] == 'letters'
    for _ in range(26): engine.skip()
    assert engine.state()['stage'] == 'words'
    for _ in range(5): engine.skip()
    assert engine.state()['stage'] == 'sentences'
    for _ in range(2): engine.skip()
    assert engine.state()['completed']


def test_valid_index_observations_stroke_boundaries_and_gaps(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    engine.start()
    feed(engine,0)
    feed(engine,1/30,x=.51)
    feed(engine,2/30,valid=False)
    feed(engine,3/30,x=.8)
    engine.interrupt('key_up')
    feed(engine,4/30,x=.81)
    assert len(engine.strokes) == 3
    metrics = engine.finish()
    assert metrics['recorded_strokes'] == 3
    trial = json.loads(next((tmp_path/'recordings').glob('*.json')).read_text())
    assert trial['landmark'] == 8
    assert trial['samples'][2]['valid'] is False
    assert trial['samples'][2]['raw_xy'] is None
    assert trial['samples'][4]['event'] is True
    assert trial['samples'][4]['reason'] == 'key_up'
    assert trial['samples'][0]['raw_xy'] == [.5,.5]
    assert trial['samples'][0]['filtered_xy'] == [480,320]


def test_per_user_isolation_and_restart_progress(tmp_path):
    first = WebPractice(Config(),tmp_path/'one')
    first.start()
    feed(first,0)
    first.finish()
    first.next()
    restored = WebPractice(Config(),tmp_path/'one')
    second = WebPractice(Config(),tmp_path/'two')
    assert restored.index == 1 and restored.saved_count == 1
    assert restored.attempt_counts['symbols:dot'] == 1
    assert second.index == 0 and second.saved_count == 0
    assert not (tmp_path/'two'/'recordings').exists()


def test_recovered_draft_is_not_auto_recording(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    engine.start()
    feed(engine,0)
    engine.interrupt('focus_lost')
    restored = WebPractice(Config(),tmp_path)
    assert not restored.recording and restored.can_save
    assert restored.current_stroke is None
    restored.finish()
    assert restored.saved_count == 1


def test_empty_attempt_does_not_advance_or_save(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    engine.start()
    feed(engine,0,valid=False)
    with pytest.raises(ValueError): engine.finish()
    with pytest.raises(ValueError): engine.next()
    assert not engine.can_save
    engine.retry()
    assert not engine.recording
    assert engine.index == 0


def test_out_of_order_samples_are_events_and_not_ink(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    engine.start()
    feed(engine,1)
    feed(engine,.9,x=.9)
    feed(engine,1.033,x=.6)
    assert len(engine.strokes) == 2
    assert [s['t'] for s in engine.samples if not s.get('event')] == [1,1.033]
    assert engine.samples[1]['reason'] == 'out_of_order'


def test_word_guides_preserve_separate_letter_strokes(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    target = next(t for t in engine.curriculum if t['id']=='words:hi')
    assert len(target['strokes']) >= 3  # h, i stem, i dot
    assert all(0 <= x <= 1 and 0 <= y <= 1 for stroke in target['strokes'] for x,y in stroke)
    plus = next(t for t in engine.curriculum if t['id']=='symbols:plus_sign')
    assert len(plus['strokes']) == 2


def test_fit_requires_repeated_observations_and_held_out_trial_ids(tmp_path):
    engine = WebPractice(Config(),tmp_path)
    assert not engine.fit()['available']
    rng = np.random.default_rng(7)
    for repetition in range(2):
        engine.retry()
        engine.start()
        for n in range(60):
            feed(engine,n/30,x=.5+float(rng.normal(0,.002)))
        engine.finish()
    engine.next()
    for repetition in range(2):
        engine.retry()
        engine.start()
        for n in range(30): feed(engine,n/30,x=.3+n*.01)
        engine.finish()
    before = (engine.config.min_cutoff,engine.config.beta)
    report = engine.fit()
    assert report['available']
    assert set(report['training_trial_ids']).isdisjoint(report['validation_trial_ids'])
    assert report['current']['stationary_rms_px'] > 0
    assert before == (engine.config.min_cutoff,engine.config.beta)
    assert (tmp_path/'practice_suggestion.json').exists()
