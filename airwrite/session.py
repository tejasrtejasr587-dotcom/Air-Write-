"""Camera-independent session orchestration for the browser and replay tests."""
from .canvas import Canvas
from .config import Config
from .filters import OneEuro2D, map_reach
from .pen_controller import PenController, PinchTrigger, State
from .tracker import TrackResult


class InkSession:
    """Shared integration used by the GUI and no-camera regression tests."""
    def __init__(self, config: Config, canvas=None):
        self.config = config
        self.pen = PenController(config)
        self.pinch = PinchTrigger(config)
        self.filter = OneEuro2D(config)
        self.canvas = canvas if canvas is not None else Canvas(config)
        self.cursor = None

    def apply(self, event):
        if event.end:
            self.canvas.end()
        if event.reset_filter:
            self.filter.reset()
        if event.start:
            self.canvas.start()

    def update(self, track: TrackResult, space_held=False, *, point_override=None):
        if self.pen.state == State.PAUSED:
            return  # Ignore tracking AND triggers, including pinch hysteresis updates.
        if self.config.trigger_mode in ("space", "toggle_space"):
            trigger = bool(space_held)
        else:
            trigger = self.pinch.update(track.pinch_ratio) if track.valid else self.pinch.active
        event = self.pen.update(
            track.valid,
            trigger,
            hard_break=bool(getattr(track, "hard_break", False)),
        )
        self.apply(event)
        active_pt = point_override if (point_override is not None and track.valid) else track.point_xy
        self.cursor = (
            map_reach(active_pt, self.config, palm_scale=track.palm_scale)
            if (track.valid and active_pt is not None)
            else None
        )
        if event.append and self.cursor is not None:
            self.cursor = self.filter.update(self.cursor, track.timestamp)
            self.canvas.append(self.cursor)
        return event

    def pause(self):
        self.apply(self.pen.pause())
        self.cursor = None

    def resume(self):
        self.apply(self.pen.resume())

    def interrupt(self):
        """Editing or changing coordinates ends the stroke and requires release."""
        was_paused = self.pen.state == State.PAUSED
        self.pause()
        if not was_paused:
            self.resume()

