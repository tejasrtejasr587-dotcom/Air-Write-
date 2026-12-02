import numpy as np
import pytest
from airwrite.config import Config
from airwrite.vector_canvas import VectorCanvas
from core.line_aligner import BASELINE_Y, TARGET_X_HEIGHT, LEFT_MARGIN, WORD_GAP


class Clock:
    t = 0.
    def __call__(self): return self.t


def stroke(c, pts):
    c.start()
    for p in pts: c.append(p)
    c.end()


def word(c, x, y, scale, angle):
    theta = np.deg2rad(angle)
    mat = np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    # Two connected arches per stroke, with ink samples along top and baseline.
    for offset in [0,26,52]:
        u = np.linspace(0,24,97); v = np.clip(np.cos(u*np.pi/6)*50,-20,20)
        stroke(c,np.column_stack([u+offset,v])@mat*scale+[x,y])
    c.clock.t += getattr(c.config, 't_word', 3.0) + 0.1; c.tick()


def test_three_words_deskew_height_baseline_and_spacing():
    c = VectorCanvas(Config(),Clock())
    for args in [(70,110,.8,12),(250,450,1.4,0),(510,270,2.4,-12)]: word(c,*args)
    data = c.payload(); right = LEFT_MARGIN-WORD_GAP
    for i in range(3):
        strokes = [s for s in data['ink'] if s['word_id']==i]; assert len(strokes)==3
        p = np.vstack([s['display_points'] for s in strokes]); a,b=np.percentile(p[:,1],[15,85])
        assert b==pytest.approx(BASELINE_Y,abs=2) and b-a==pytest.approx(TARGET_X_HEIGHT,abs=2)
        assert p[:,0].min()==pytest.approx(right+WORD_GAP); right=p[:,0].max()
        # Each arch starts and ends on the original lower edge.
        assert abs(strokes[-1]['display_points'][-1][1]-strokes[0]['display_points'][0][1])<2


def test_delayed_marks_follow_original_parent():
    c = VectorCanvas(Config(),Clock()); word(c,100,200,1.2,0); word(c,330,350,1.,0)
    stroke(c,[(108,158)]); stroke(c,[(127,191),(138,191)]); c.commit()
    items=c.payload()['ink']; body=np.vstack([s['display_points'] for s in items[:3]])
    for s in items[-2:]:
        assert s['word_id']==0 and c.strokes[s['id']].accent
        xy=np.mean(s['display_points'],axis=0); assert body[:,0].min()<xy[0]<body[:,0].max() and xy[1]<BASELINE_Y
    assert items[-2]['is_dot'] and len(items[-2]['display_points'])==1


def test_undo_restores_exact_raw_then_stroke_redo_and_clear():
    c=VectorCanvas(Config(),Clock()); word(c,150,180,1.2,12)
    aligned=c.payload()['ink']; c.undo(); c.clock.t+=2; c.tick()
    assert all(s['raw_points']==s['display_points'] for s in c.payload()['ink'])
    c.undo(); assert len(c.strokes)==2; c.redo(); c.redo(); assert c.payload()['ink']==aligned
    c.enabled=False; c.invalidate(); assert all(s['raw_points']==s['display_points'] for s in c.payload()['ink'])
    c.clear(); assert not c.payload()['ink'] and not c.redo_strokes


def test_snap_pad_timeout_and_overflow_fit():
    c=VectorCanvas(Config(),Clock()); c.mode='snap'
    for _ in range(12): word(c,150,300,1.2,0)
    ink=c.payload()['ink']; assert len({s['word_id'] for s in ink})==12
    right=0
    for wid in range(12):
        p=np.vstack([s['display_points'] for s in ink if s['word_id']==wid]); assert p[:,0].min()>right
        right=p[:,0].max(); assert p[:,1].max()<160 and right<=c.config.canvas_width-LEFT_MARGIN+.001
    stroke(c,[(200,400)]); c.clock.t+=.84; c.tick(); assert c.strokes[-1].id not in c.packed
    c.clock.t+=.02; c.tick(); assert c.strokes[-1].id in c.packed


def test_bounded_deslant_straightens_italic_strokes_without_baseline_drift():
    from core.line_aligner import Mark, deslant, pack

    # Multi-character word with consistent 14-degree forward slant and flat baseline
    slant = np.tan(np.deg2rad(14.0))
    marks = []
    for k in range(5):
        bx = 120.0 + k * 28.0
        down = [(bx + (280.0 - y) * slant, y) for y in np.linspace(224.0, 280.0, 10)]
        floor = [(bx + dx, 280.0) for dx in np.linspace(0.0, 18.0, 5)]
        marks.append(Mark(k, tuple(down + floor), 0, False, False, 1.0 + k * 0.1))

    shear = deslant(marks, max_deg=18.0)
    assert shear[1, 0] > 0.18

    packed, zoom = pack(marks, width=1280)
    assert zoom == pytest.approx(1.0, abs=1e-6)
    for k in range(5):
        aligned, _ = packed[k]
        # Top-to-bottom stem segment (first 10 points) becomes nearly upright (orig horizontal skew ~14px -> < 1.5px)
        stem_x = aligned[:10, 0]
        assert np.ptp(stem_x) < 1.5
        # Flat baseline floor preserved cleanly
        floor_y = aligned[-5:, 1]
        assert np.ptp(floor_y) < 1.5


def test_pack_is_idempotent_on_already_aligned_strokes():
    from core.line_aligner import Mark, deslant, pack

    slant = np.tan(np.deg2rad(12.0))
    marks = []
    for k in range(5):
        bx = 120.0 + k * 26.0
        down = [(bx + (270.0 - y) * slant, y) for y in np.linspace(214.0, 270.0, 10)]
        floor = [(bx + dx, 270.0) for dx in np.linspace(0.0, 16.0, 5)]
        marks.append(Mark(k, tuple(down + floor), 0, False, False, 1.0 + k * 0.1))

    first, _ = pack(marks, width=1280)
    second_input = [Mark(m.id, tuple(map(tuple, first[m.id][0])), m.word_id, m.accent, m.is_dot, m.ended) for m in marks]
    # Second pass must apply ZERO additional deslant shear and preserve geometry
    assert np.allclose(deslant(second_input), np.eye(2), atol=1e-6)
    second, _ = pack(second_input, width=1280)
    for m in marks:
        assert np.allclose(second[m.id][0], first[m.id][0], atol=2.0)

