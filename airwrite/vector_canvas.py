from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from core.line_aligner import Mark, classify, pack, WORD_PAUSE, BASELINE_Y, TARGET_X_HEIGHT
from .canvas import Stroke


class VectorCanvas:
    def __init__(self, config, clock, practice=False):
        self.config, self.clock = config, clock
        self.enabled, self.mode = not practice, 'inplace'
        self.active = None
        self.strokes, self.history, self.redo_strokes = [], [], []
        self.packed = frozenset()
        self.seq = 0
        self.key = uuid4().hex
        self.version = 0
        self.deadline = None
        self.cache = None
        self.layout_key = None

    def invalidate(self):
        self.version += 1
        self.cache = None

    def start(self):
        self.end(); self.tick()
        self.active = []; self.started = self.clock()

    def append(self, point):
        self.active.append(tuple(map(float,point)))

    def end(self):
        if self.active:
            raw = tuple(self.active); dot = Stroke(raw).is_dot(self.config)
            pending = {m.word_id for m in self.strokes if m.id not in self.packed}
            word, accent = classify(raw, dot, self.strokes, self.started, pending, self.mode=='snap')
            mark = Mark(self.seq, raw, word, accent, dot, self.clock()); self.seq += 1
            self.strokes.append(mark); self.history.append(('stroke', mark)); self.redo_strokes.clear()
            self.deadline = mark.ended + WORD_PAUSE; self.invalidate()
        self.active = None

    def tick(self):
        if self.deadline is not None and self.active is None and self.clock() >= self.deadline:
            self.commit()

    def commit(self):
        self.deadline = None
        new = frozenset(m.id for m in self.strokes)
        if self.enabled and self.packed != new:
            self.history.append(('layout', (self.packed, new))); self.redo_strokes.clear()
            self.packed = new; self.invalidate()

    def undo(self):
        self.end(); self.deadline = None
        if self.history:
            op, value = self.history.pop(); self.redo_strokes.append((op,value))
            if op == 'layout': self.packed = value[0]
            else: self.strokes.pop()
            self.invalidate()

    def redo(self):
        self.end(); self.deadline = None
        if self.redo_strokes:
            op,value = self.redo_strokes.pop(); self.history.append((op,value))
            if op == 'layout': self.packed = value[1]
            else: self.strokes.append(value)
            self.invalidate()

    def clear(self):
        self.active = self.deadline = None; self.packed = frozenset()
        self.strokes.clear(); self.history.clear(); self.redo_strokes.clear(); self.invalidate()

    @property
    def baseline(self):
        return min(self.config.canvas_height * (.18 if self.mode=='snap' else .5), BASELINE_Y)

    def pad(self, points):
        if self.enabled and self.mode == 'snap':
            w,h = self.config.canvas_width,self.config.canvas_height
            return [(x*.75+w*.125,y*.75+h*.25) for x,y in points]
        return points

    def payload(self, known=None):
        revision = f'{self.key}:{self.version}'
        if self.cache is None:
            key = (self.packed if self.enabled else frozenset(), self.config.canvas_width, self.baseline)
            if key != self.layout_key:
                self.layout, self.zoom = pack([s for s in self.strokes if s.id in key[0]], key[1], key[2])
                self.layout_key = key
            packed = self.layout
            self.cache = []
            for s in self.strokes:
                points, scale = packed[s.id] if s.id in packed else (None, .75 if self.enabled and self.mode=='snap' else 1.)
                self.cache.append(dict(id=s.id,raw_points=s.raw_points,display_points=points.tolist() if points is not None else self.pad(s.raw_points),is_dot=s.is_dot,width=self.config.pen_width*scale,word_id=s.word_id))
        active = None
        if self.active:
            active = dict(id=self.seq,raw_points=tuple(self.active),display_points=tuple(self.pad(self.active)),is_dot=len(self.active)==1,width=self.config.pen_width*(.75 if self.enabled and self.mode=='snap' else 1.),word_id=None)
        return dict(ink_revision=revision, ink=self.cache if revision!=known else None, active=active, align=self.enabled, mode=self.mode, baseline=self.baseline, x_height=TARGET_X_HEIGHT*self.zoom)

    def render(self):
        c = self.config; img = np.full((c.canvas_height,c.canvas_width,3),c.background_bgr,np.uint8)
        data = self.payload()
        for s in data['ink'] + ([data['active']] if data['active'] else []):
            p = np.rint(np.asarray(s['display_points'])*256).astype(np.int32); w = s['width']
            if s['is_dot']: cv2.circle(img,tuple(p[0]),max(1,round(w*128)),c.ink_bgr,-1,cv2.LINE_AA,shift=8)
            else: cv2.polylines(img,[p],False,c.ink_bgr,max(1,round(w)),cv2.LINE_AA,shift=8)
        return img

    def save(self, path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(path),self.render()): raise OSError(f'Could not save {path}')
