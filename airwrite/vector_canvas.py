from collections import deque
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from core.line_aligner import Mark, classify, pack, WORD_PAUSE, BASELINE_Y, TARGET_X_HEIGHT, LEFT_MARGIN, WORD_GAP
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
from core.word_buffer import WordBuffer, WordBufferState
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

        # WordBuffer state machine (Step 6A)
        self.word_buffer = WordBuffer(
            t_word=getattr(self.config, 't_word', 3.0),
            late_attach_window=getattr(self.config, 'late_attach_window', 1.0),
        )
        self.last_stroke_ended = None

        # Monotonic lossless stroke-point delta buffer (zero dropped vertices at low poll rates)
        self._point_ring: deque[dict] = deque(maxlen=2048)
        self._point_seq: int = 0
        self._point_reset_seq: int = 0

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

    def append(self, point, timestamp_ms: float | None = None):
        px, py = float(point[0]), float(point[1])
        self.active.append((px, py))
        self._point_seq += 1
        t_ms = round(float(timestamp_ms if timestamp_ms is not None else self.clock() * 1000.0), 2)
        dp = self.pad([(px, py)])[0]
        self._point_ring.append({
            "seq": self._point_seq,
            "stroke_id": self.seq,
            "x": round(float(dp[0]), 2),
            "y": round(float(dp[1]), 2),
            "t_ms": t_ms,
        })

    def end(self):
        if self.active:
            raw = tuple(self.active)
            dot = Stroke(raw).is_dot(self.config)
            now = self.clock()

            is_letter_gap = False
            if self.strokes:
                is_letter_gap = (self.started - self.strokes[-1].ended >= WORD_PAUSE)

            pending = {m.word_id for m in self.strokes if m.id not in self.packed}
            matched_wid, matched_accent = classify(raw, dot, self.strokes, self.started, pending, self.mode == 'snap')

            word_id = None
            accent = False

            if self.word_buffer.is_complete:
                late_win = getattr(self.config, 'late_attach_window', 1.0)
                time_since_complete = (self.started - self.word_buffer.completed_at) if self.word_buffer.completed_at is not None else 999.0

                is_near = False
                prev_wid = None
                if self.mode != 'snap':
                    if matched_accent:
                        is_near = True
                        prev_wid = matched_wid
                    elif self.strokes:
                        prev_wid = self.strokes[-1].word_id
                        prev_marks = [s for s in self.strokes if s.word_id == prev_wid]
                        body = [v for m in prev_marks if not m.accent and not m.is_dot for v in m.raw_points] or [v for m in prev_marks for v in m.raw_points]
                        if body:
                            b = np.asarray(body)
                            p = np.asarray(raw)
                            lo, hi = p.min(0), p.max(0)
                            h = max(12., np.ptp(b[:, 1]))
                            gap = max(lo[0] - b[:, 0].max(), b[:, 0].min() - hi[0], 0.)
                            if gap <= max(24., h * 0.8):
                                is_near = True

                if time_since_complete <= late_win and is_near and prev_wid is not None:
                    # Reopen previous word within late window
                    word_id = prev_wid
                    accent = matched_accent
                    self.word_buffer.reopen_word(word_id)
                    # Unpack this word so it displays as ink while open
                    self.packed = frozenset(s.id for s in self.strokes if s.word_id != word_id and s.id in self.packed)
                    if word_id in self.recognition_states:
                        st = self.recognition_states[word_id]
                        st.generation += 1
                        st.status = RecognitionStatus.PENDING
                    if self.scheduler:
                        self.scheduler.cancel_pending(word_id)
                    self._ensure_layout()
                else:
                    # Starting far to the right or outside late window opens a new word
                    new_wid = max((s.word_id for s in self.strokes), default=-1) + 1
                    word_id = new_wid
                    accent = False
                    self.word_buffer.open_word(word_id)
            else:
                # Buffer is OPEN
                if self.word_buffer.current_word_id is None:
                    new_wid = max((s.word_id for s in self.strokes), default=-1) + 1
                    self.word_buffer.open_word(new_wid)

                if matched_accent:
                    word_id = matched_wid
                    accent = True
                else:
                    # Check if starting far to the right of current word
                    cur_wid = self.word_buffer.current_word_id
                    cur_marks = [s for s in self.strokes if s.word_id == cur_wid]
                    body = [v for m in cur_marks if not m.accent and not m.is_dot for v in m.raw_points] or [v for m in cur_marks for v in m.raw_points]
                    if body and not dot and self.mode != 'snap':
                        b = np.asarray(body)
                        p = np.asarray(raw)
                        lo, hi = p.min(0), p.max(0)
                        h = max(12., np.ptp(b[:, 1]))
                        gap = max(lo[0] - b[:, 0].max(), b[:, 0].min() - hi[0], 0.)
                        if gap > max(48., h * 1.5) and lo[0] > b[:, 0].max():
                            # Far to the right: completes current word and opens a new one
                            self.complete_word()
                            new_wid = max((s.word_id for s in self.strokes), default=-1) + 1
                            self.word_buffer.open_word(new_wid)
                            word_id = new_wid
                            accent = False
                        else:
                            word_id = cur_wid
                            accent = False
                    else:
                        word_id = cur_wid
                        accent = False

            mark = Mark(self.seq, raw, word_id, accent, dot, now, letter_gap=is_letter_gap)
            self.seq += 1
            self.strokes.append(mark)
            self.word_buffer.add_stroke(mark.id, word_id, mark.ended)
            self.history.append(('stroke', mark))
            self.redo_strokes.clear()
            self.last_stroke_ended = mark.ended

            # Setup idle completion deadline
            t = WORD_PAUSE if self.mode == 'snap' else getattr(self.config, 't_word', 3.0)
            self.deadline = (mark.ended + t) if t > 0 else None

            self.invalidate()
            if self.scheduler and (accent or word_id in self.word_geometries):
                self.scheduler.cancel_pending(word_id)
        self.active = None

    def tick(self):
        now = self.clock()
        if self.word_buffer.is_open and self.active is None and self.deadline is not None:
            if now >= self.deadline:
                self.complete_word()

        if self.word_buffer.gesture_trigger is not None:
            try:
                if self.word_buffer.gesture_trigger():
                    self.complete_word()
            except Exception:
                pass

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

    def complete_word(self):
        self.deadline = None
        if self.word_buffer.is_complete:
            return
        wid = self.word_buffer.current_word_id
        if wid is None:
            return
        word_strokes = [s for s in self.strokes if s.word_id == wid]
        if not word_strokes:
            self.word_buffer.state = WordBufferState.COMPLETE
            return

        old_packed = self.packed
        new_packed = (self.packed | frozenset(s.id for s in word_strokes)) if self.enabled else frozenset()
        prev_state = self.word_buffer.snapshot()
        self.word_buffer.trigger_complete(self.clock())

        self.history.append(('word_complete', (old_packed, new_packed, wid, prev_state)))
        self.redo_strokes.clear()
        self.packed = new_packed
        self.invalidate()
        self._ensure_layout()

    def append_suggested_word(self, text: str) -> int | None:
        """Append a pre-aligned vector word onto the canvas right after existing words."""
        from core.local_recognizer import render_text_strokes

        clean = str(text or '').strip()
        if not clean:
            return None
        self.end()
        self.complete_word()
        self._ensure_layout()
        right_edge = LEFT_MARGIN
        for s in self.strokes:
            pts = self.layout[s.id][0] if s.id in self.layout else np.asarray(s.raw_points, dtype=float)
            if len(pts):
                right_edge = max(right_edge, float(pts[:, 0].max()) + WORD_GAP)
        glyphs = render_text_strokes(
            clean,
            left_x=right_edge,
            baseline_y=self.baseline,
            x_height_px=TARGET_X_HEIGHT,
        )
        if not glyphs:
            return None
        wid = self.word_buffer.current_word_id if self.word_buffer.current_word_id is not None else 0
        if any(s.word_id == wid for s in self.strokes):
            wid = max((s.word_id for s in self.strokes), default=-1) + 1
        old_packed = self.packed
        prev_wb = self.word_buffer.snapshot()
        now = self.clock()
        added = []
        for pts, is_dot in glyphs:
            mark = Mark(
                id=self.seq,
                raw_points=tuple((round(float(x), 2), round(float(y), 2)) for x, y in pts),
                word_id=wid,
                accent=is_dot,
                is_dot=is_dot,
                ended=now,
            )
            self.seq += 1
            self.strokes.append(mark)
            added.append(mark)
        self.word_buffer.trigger_complete(now)
        new_packed = (self.packed | frozenset(m.id for m in added)) if self.enabled else self.packed
        self.packed = new_packed
        self._ensure_layout()
        prev_st = self.recognition_states.get(wid)
        new_st = RecognitionState(
            word_id=wid,
            status=RecognitionStatus.OK,
            text=clean,
            confidence=0.99,
            provider='suggestion',
            generation=(prev_st.generation + 1) if prev_st else 1,
            user_edited=True,
            candidates=((clean, 0.99),),
        )
        self.recognition_states[wid] = new_st
        self.history.append(('word_batch', (old_packed, wid, added, prev_wb, prev_st, new_st)))
        self.redo_strokes.clear()
        self.invalidate()
        return wid

    def commit(self):
        self.deadline = None
        self.complete_word()
        new = frozenset(m.id for m in self.strokes)
        if self.enabled and self.packed != new:
            self.history.append(('layout', (self.packed, new)))
            self.redo_strokes.clear()
            self.packed = new
            self.invalidate()
            self._ensure_layout()

    def undo(self):
        self.end(); self.deadline = None
        if self.history:
            op, value = self.history.pop(); self.redo_strokes.append((op, value))
            if op == 'word_complete':
                old_packed, new_packed, wid, prev_state = value
                self.packed = old_packed
                self.word_buffer.restore(prev_state)
                if wid in self.recognition_states:
                    st = self.recognition_states[wid]
                    st.generation += 1
                    st.status = RecognitionStatus.PENDING
                if self.scheduler:
                    self.scheduler.cancel_pending(wid)
                self._ensure_layout()
            elif op == 'layout':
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
            elif op == 'word_batch':
                old_packed, wid, added, prev_wb, prev_st, _new_st = value
                ids_rm = {m.id for m in added}
                self.strokes = [m for m in self.strokes if m.id not in ids_rm]
                self.packed = old_packed
                self.word_buffer.restore(prev_wb)
                if prev_st is None:
                    self.recognition_states.pop(wid, None)
                else:
                    self.recognition_states[wid] = prev_st
                self.word_geometries.pop(wid, None)
                self._ensure_layout()
            else:
                s = self.strokes.pop()
                self.word_buffer.remove_stroke(s.id)
                self._ensure_layout()
            self.invalidate()

    def redo(self):
        self.end(); self.deadline = None
        if self.redo_strokes:
            op, value = self.redo_strokes.pop(); self.history.append((op, value))
            if op == 'word_complete':
                old_packed, new_packed, wid, _ = value
                self.packed = new_packed
                self.word_buffer.trigger_complete(self.clock())
                self._ensure_layout()
            elif op == 'layout':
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
            elif op == 'word_batch':
                old_packed, wid, added, _prev_wb, _prev_st, new_st = value
                self.strokes.extend(added)
                self.word_buffer.trigger_complete(self.clock())
                self.packed = (self.packed | frozenset(m.id for m in added)) if self.enabled else old_packed
                self.recognition_states[wid] = new_st
                self._ensure_layout()
            else:
                self.strokes.append(value)
                self.word_buffer.add_stroke(value.id, value.word_id, value.ended)
                self._ensure_layout()
            self.invalidate()

    def clear(self):
        self.active = self.deadline = None; self.packed = frozenset()
        self.strokes.clear(); self.history.clear(); self.redo_strokes.clear()
        self.word_geometries.clear(); self.recognition_states.clear()
        self.word_buffer.open_word(0)
        self.last_stroke_ended = None
        self._point_ring.clear()
        self._point_reset_seq = self._point_seq
        self.invalidate()

    @property
    def baseline(self):
        return min(self.config.canvas_height * (.18 if self.mode == 'snap' else .5), BASELINE_Y)

    def pad(self, points):
        if self.enabled and self.mode == 'snap':
            w, h = self.config.canvas_width, self.config.canvas_height
            return [(x * .75 + w * .125, y * .75 + h * .25) for x, y in points]
        return points

    def payload(self, known=None, since_seq=None):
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
        delta_pts = []
        delta_reset = False
        if since_seq is not None:
            try:
                sq = int(since_seq)
            except (TypeError, ValueError):
                sq = 0
            if sq < self._point_reset_seq:
                delta_reset = True
            delta_pts = [pt for pt in self._point_ring if pt["seq"] > sq]
        return dict(
            ink_revision=revision,
            ink=self.cache if revision != known else None,
            active=active,
            point_seq=self._point_seq,
            point_reset=delta_reset,
            stroke_points_delta=delta_pts,
            align=self.enabled,
            mode=self.mode,
            baseline=self.baseline,
            x_height=TARGET_X_HEIGHT * self.zoom,
            view_mode=self.view_mode.value if hasattr(self.view_mode, 'value') else str(self.view_mode),
            word_geometries={w: g.to_dict() for w, g in self.word_geometries.items()},
            recognition_states={w: s.to_dict() for w, s in self.recognition_states.items()},
            typography_config=self.typography_config.to_dict(),
            word_buffer=self.word_buffer.to_dict(self.clock()),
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
