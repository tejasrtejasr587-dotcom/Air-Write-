from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from core.line_aligner import Mark, classify, pack, WORD_PAUSE, BASELINE_Y, TARGET_X_HEIGHT
from core.dual_view import (
    ViewMode,
    RecognitionStatus,
    WordGeometry,
    RecognitionState,
    extract_word_geometries,
    freeze_layout_arrays,
    LATE_ATTACH_WINDOW,
    LATE_ATTACH_DELAY,
)
from core.typography import TypographyConfig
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
        self.layout, self.zoom = {}, 1.0

        # Dual-View state
        self.view_mode = ViewMode.INK
        self.recognition_states = {}
        self.word_geometries = {}
        self.typography_config = TypographyConfig()
        self.scheduler = None

    def set_view_mode(self, mode):
        if isinstance(mode, str):
            try:
                mode = ViewMode(mode.upper())
            except ValueError:
                raise ValueError(f"Unknown view mode: {mode}")
        self.view_mode = mode

    def edit_word_text(self, word_id: int, new_text: str):
        if word_id not in self.recognition_states:
            st = RecognitionState(
                word_id=word_id,
                status=RecognitionStatus.OK,
                text=new_text,
                user_edited=True,
                generation=1,
            )
            self.history.append(('text_edit', (word_id, None, RecognitionStatus.PENDING, False, new_text)))
            self.redo_strokes.clear()
            self.recognition_states[word_id] = st
            self.invalidate()
        else:
            st = self.recognition_states[word_id]
            old_text = st.text
            old_status = st.status
            old_user_edited = st.user_edited
            if old_text == new_text:
                return
            self.history.append(('text_edit', (word_id, old_text, old_status, old_user_edited, new_text)))
            self.redo_strokes.clear()
            st.text = new_text
            st.status = RecognitionStatus.OK
            st.user_edited = True
            st.generation += 1
            self.invalidate()

    def invalidate(self):
        self.version += 1
        self.cache = None

    def start(self):
        self.end(); self.tick()
        self.active = []; self.started = self.clock()

    def append(self, point):
        self.active.append(tuple(map(float, point)))

    def end(self):
        if self.active:
            raw = tuple(self.active); dot = Stroke(raw).is_dot(self.config)
            pending = {m.word_id for m in self.strokes if m.id not in self.packed}
            word, accent = classify(raw, dot, self.strokes, self.started, pending, self.mode == 'snap')
            mark = Mark(self.seq, raw, word, accent, dot, self.clock()); self.seq += 1
            self.strokes.append(mark); self.history.append(('stroke', mark)); self.redo_strokes.clear()
            self.deadline = mark.ended + WORD_PAUSE; self.invalidate()
            if self.scheduler and (accent or word in self.word_geometries):
                self.scheduler.cancel_pending(word)
        self.active = None

    def tick(self):
        if self.deadline is not None and self.active is None and self.clock() >= self.deadline:
            self.commit()
        if self.scheduler:
            self.scheduler.tick()

    def _ensure_layout(self):
        key = (self.packed if self.enabled else frozenset(), self.config.canvas_width, self.baseline)
        if key != self.layout_key:
            self.layout, self.zoom = pack([s for s in self.strokes if s.id in key[0]], key[1], key[2])
            freeze_layout_arrays(self.layout)
            self.layout_key = key
            self._update_geometries()

    def _update_geometries(self):
        committed = [s for s in self.strokes if s.id in self.packed]
        new_geoms = extract_word_geometries(committed, self.layout, self.zoom, self.baseline, self.version)
        current_wids = set(new_geoms.keys())
        to_remove = [wid for wid in self.word_geometries if wid not in current_wids]
        for wid in to_remove:
            del self.word_geometries[wid]

        late_window = getattr(self.config, "late_attach_window", LATE_ATTACH_WINDOW)

        for wid, geom in new_geoms.items():
            prev_geom = self.word_geometries.get(wid)
            gver = 0
            if prev_geom is not None:
                if prev_geom.bbox != geom.bbox or prev_geom.stroke_ids != geom.stroke_ids:
                    gver = prev_geom.geometry_version + 1
                else:
                    gver = prev_geom.geometry_version
            geom = WordGeometry(
                word_id=geom.word_id,
                stroke_ids=geom.stroke_ids,
                bbox=geom.bbox,
                baseline_y=geom.baseline_y,
                x_height_px=geom.x_height_px,
                ink_width_px=geom.ink_width_px,
                geometry_version=gver,
            )
            self.word_geometries[wid] = geom
            word_strokes = [s for s in self.strokes if s.word_id == wid]
            if wid not in self.recognition_states:
                st = RecognitionState(word_id=wid, status=RecognitionStatus.PENDING, generation=0)
                self.recognition_states[wid] = st
                if self.scheduler:
                    self.scheduler.schedule_recognition(geom, word_strokes, st, delay=late_window)
            else:
                st = self.recognition_states[wid]
                if not st.user_edited and (prev_geom is None or prev_geom.bbox != geom.bbox or prev_geom.stroke_ids != geom.stroke_ids):
                    st.generation += 1
                    st.status = RecognitionStatus.PENDING
                    if self.scheduler:
                        self.scheduler.schedule_recognition(geom, word_strokes, st, delay=late_window)

    def commit(self):
        self.deadline = None
        new = frozenset(m.id for m in self.strokes)
        if self.enabled and self.packed != new:
            self.history.append(('layout', (self.packed, new))); self.redo_strokes.clear()
            self.packed = new; self.invalidate()
            self._ensure_layout()

    def undo(self):
        self.end(); self.deadline = None
        if self.history:
            op, value = self.history.pop(); self.redo_strokes.append((op, value))
            if op == 'layout':
                self.packed = value[0]
                self._ensure_layout()
            elif op == 'text_edit':
                wid, old_text, old_status, old_user_edited, _ = value
                if wid in self.recognition_states:
                    st = self.recognition_states[wid]
                    st.text = old_text
                    st.status = old_status
                    st.user_edited = old_user_edited
                    st.generation += 1
            else:
                self.strokes.pop()
                self._ensure_layout()
            self.invalidate()

    def redo(self):
        self.end(); self.deadline = None
        if self.redo_strokes:
            op, value = self.redo_strokes.pop(); self.history.append((op, value))
            if op == 'layout':
                self.packed = value[1]
                self._ensure_layout()
            elif op == 'text_edit':
                wid, _, _, _, new_text = value
                if wid in self.recognition_states:
                    st = self.recognition_states[wid]
                    st.text = new_text
                    st.status = RecognitionStatus.OK
                    st.user_edited = True
                    st.generation += 1
            else:
                self.strokes.append(value)
                self._ensure_layout()
            self.invalidate()

    def clear(self):
        self.active = self.deadline = None; self.packed = frozenset()
        self.strokes.clear(); self.history.clear(); self.redo_strokes.clear()
        self.word_geometries.clear(); self.recognition_states.clear()
        self.invalidate()

    @property
    def baseline(self):
        return min(self.config.canvas_height * (.18 if self.mode == 'snap' else .5), BASELINE_Y)

    def pad(self, points):
        if self.enabled and self.mode == 'snap':
            w, h = self.config.canvas_width, self.config.canvas_height
            return [(x * .75 + w * .125, y * .75 + h * .25) for x, y in points]
        return points

    def payload(self, known=None):
        revision = f'{self.key}:{self.version}'
        if self.cache is None:
            self._ensure_layout()
            packed = self.layout
            self.cache = []
            for s in self.strokes:
                points, scale = packed[s.id] if s.id in packed else (None, .75 if self.enabled and self.mode == 'snap' else 1.)
                self.cache.append(dict(
                    id=s.id,
                    raw_points=s.raw_points,
                    display_points=points.tolist() if points is not None else self.pad(s.raw_points),
                    is_dot=s.is_dot,
                    width=self.config.pen_width * scale,
                    word_id=s.word_id,
                ))
        active = None
        if self.active:
            active = dict(
                id=self.seq,
                raw_points=tuple(self.active),
                display_points=tuple(self.pad(self.active)),
                is_dot=len(self.active) == 1,
                width=self.config.pen_width * (.75 if self.enabled and self.mode == 'snap' else 1.),
                word_id=None,
            )
        return dict(
            ink_revision=revision,
            ink=self.cache if revision != known else None,
            active=active,
            align=self.enabled,
            mode=self.mode,
            baseline=self.baseline,
            x_height=TARGET_X_HEIGHT * self.zoom,
            view_mode=self.view_mode.value if hasattr(self.view_mode, 'value') else str(self.view_mode),
            word_geometries={w: g.to_dict() for w, g in self.word_geometries.items()},
            recognition_states={w: s.to_dict() for w, s in self.recognition_states.items()},
            typography_config=self.typography_config.to_dict(),
        )

    def _draw_stroke(self, img, s, color):
        p = np.rint(np.asarray(s['display_points']) * 256).astype(np.int32)
        w = s['width']
        if s['is_dot']:
            cv2.circle(img, tuple(p[0]), max(1, round(w * 128)), color, -1, cv2.LINE_AA, shift=8)
        else:
            cv2.polylines(img, [p], False, color, max(1, round(w)), cv2.LINE_AA, shift=8)

    def render(self, view_mode=None):
        """Render canvas as image. Ink-only: font rendering is handled browser-side."""
        c = self.config
        img = np.full((c.canvas_height, c.canvas_width, 3), c.background_bgr, np.uint8)
        data = self.payload()
        ink_strokes = data['ink'] if data['ink'] is not None else self.cache
        if ink_strokes is None:
            ink_strokes = []
        active_stroke = data['active']

        for s in ink_strokes:
            self._draw_stroke(img, s, c.ink_bgr)

        # Invariant 6: Active stroke and uncommitted strokes are drawn as ink in EVERY view mode
        if active_stroke:
            self._draw_stroke(img, active_stroke, c.ink_bgr)
        return img

    def save(self, path, ink_only=True):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img = self.render()
        if not cv2.imwrite(str(path), img):
            raise OSError(f'Could not save {path}')
