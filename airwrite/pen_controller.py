"""Pure deterministic state machine: no camera, clock reads, rendering or I/O."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from .config import Config
from core.transit.edge_trim import TrimOp, TrimReason, TrimResult


class State(str, Enum):
    HOVER = "HOVER"
    WRITING = "WRITING"
    SUSPENDED = "SUSPENDED"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class PenEvent:
    start: bool = False
    end: bool = False
    append: bool = False
    reset_filter: bool = False


class PinchTrigger:
    def __init__(self, config: Config):
        self.config, self.active = config, False

    def update(self, ratio: float) -> bool:
        if ratio < self.config.pinch_on:
            self.active = True
        elif ratio > self.config.pinch_off:
            self.active = False
        return self.active


class PenController:
    def __init__(self, config: Config):
        self.config = config
        self.state = State.HOVER
        self.require_fresh_trigger = True
        self.previous_trigger = False
        self.valid_frames = 0
        self.settle_remaining = 0
        self.dropout_frames = 0

    def pause(self) -> PenEvent:
        end = self.state == State.WRITING
        self.state = State.PAUSED
        self.require_fresh_trigger = True
        self.dropout_frames = 0
        return PenEvent(end=end, reset_filter=True)

    def resume(self) -> PenEvent:
        self.state = State.HOVER
        self.previous_trigger = False
        self.require_fresh_trigger = True
        self.valid_frames = 0
        self.dropout_frames = 0
        return PenEvent(reset_filter=True)

    def update(self, valid: bool, trigger: bool, *, hard_break: bool = False) -> PenEvent:
        if self.state == State.PAUSED:
            return PenEvent()
        if not valid:
            if not hard_break and self.state == State.WRITING and trigger:
                self.dropout_frames += 1
                if self.dropout_frames < self.config.recovery_frames:
                    self.previous_trigger = trigger
                    return PenEvent()
            end = self.state == State.WRITING
            self.state = State.SUSPENDED
            self.valid_frames = 0
            self.dropout_frames = 0
            self.require_fresh_trigger = True
            self.previous_trigger = trigger
            return PenEvent(end=end, reset_filter=True)
        self.dropout_frames = 0
        rising = trigger and not self.previous_trigger
        self.previous_trigger = trigger
        if not trigger:
            self.require_fresh_trigger = False
        if self.state == State.SUSPENDED:
            self.valid_frames += 1
            if self.valid_frames >= self.config.recovery_frames:
                self.state = State.HOVER
            # A trigger edge during recovery is consumed, never queued.
            return PenEvent(reset_filter=True)
        if self.state == State.WRITING and not trigger:
            self.state = State.HOVER
            return PenEvent(end=True, reset_filter=True)
        start = self.state == State.HOVER and rising and not self.require_fresh_trigger
        if start:
            self.state = State.WRITING
            self.settle_remaining = self.config.settle_points if self.config.pinch_conflict else 0
        append = self.state == State.WRITING
        if append and self.settle_remaining:
            self.settle_remaining -= 1
            append = False
        return PenEvent(start=start, append=append, reset_filter=start)
