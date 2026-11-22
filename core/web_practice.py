"""Per-user guided practice recording for the local browser runtime.

The camera/controller remain authoritative: this engine never creates tracking
points, changes triggers, interpolates lost frames, or modifies live settings.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from airwrite.config import Config
from airwrite.filters import OneEuro2D, map_reach
from core.practice_curriculum import SYMBOL_EXERCISES, LETTER_EXERCISES
from core.stroke_metrics import stationary_jitter

MAX_TRIAL_SAMPLES = 18000


def _trial_id(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("Invalid practice trial identifier")
    return value


def _finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Practice data contains a non-finite value")
    if isinstance(value, dict):
        for item in value.values(): _finite_tree(item)
    elif isinstance(value, list):
        for item in value: _finite_tree(item)


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Practice document must be a JSON object")
    _finite_tree(value)
    return value


def _curriculum():
    items = []
    for name, guide in SYMBOL_EXERCISES:
        strokes = [list(guide.points)]
        if name == "plus_sign":
            strokes = [list(guide.points[:30]), list(guide.points[30:])]
        elif name == "separate_dots":
            strokes = [[point] for point in guide.points]
        items.append(dict(id=f"symbols:{name}", stage="symbols", name=guide.name,
                          text=name.replace("_", " "), strokes=strokes))
    for letter, guides in LETTER_EXERCISES.items():
        items.append(dict(id=f"letters:{letter}", stage="letters", name=f"Write {letter}",
                          text=letter, strokes=[list(g.points) for g in guides]))
    # Compose actual letter guides, keeping every pen-up boundary. The older
    # word table contains demonstration stems, so it is not suitable here.
    for stage, texts in (("words", ["hi", "cat", "hello", "write", "my name"]),
                         ("sentences", ["i can write", "this is my first"])):
        for text in texts:
            cell = .82 / len(text)
            strokes = []
            for i, letter in enumerate(text):
                if letter == " ":
                    continue
                for guide in LETTER_EXERCISES[letter]:
                    strokes.append([(.09 + cell * (i + .1 + .8 * (x - .3) / .4),
                                     .25 + .5 * (y - .2) / .65) for x, y in guide.points])
            items.append(dict(id=f"{stage}:{text}", stage=stage, name=f"Write: {text}",
                              text=text, strokes=strokes))
    return items


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _point(value):
    if value is None:
        return None
    if len(value) != 2 or not all(math.isfinite(float(v)) for v in value):
        raise ValueError("Practice points must be finite XY pairs")
    return tuple(map(float, value))


class WebPractice:
    """One browser practice session under an explicitly supplied user folder.

    ``observe`` accepts normalized raw landmark-8 XY and canvas-pixel filtered
    XY. ``writing`` must mean an accepted ink sample, not merely trigger held.
    ``interrupt`` closes the recorded stroke without ending the current trial.
    """
    def __init__(self, config: Config, user_directory: str | Path):
        self.config = config
        self.directory = Path(user_directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.recordings_directory = self.directory / "recordings"
        self.progress_path = self.directory / "practice_progress.json"
        self.active_path = self.directory / "practice_active.json"
        self.curriculum = _curriculum()
        self.index = 0
        self.attempt_counts = {}
        self.saved_count = 0
        self.completed = False
        self.finished = False
        self.recording = False
        self.samples, self.strokes, self.transitions = [], [], []
        self.current_stroke = None
        self.last_timestamp = None
        self.last_trigger = False
        self.metrics = None
        self.trial_id = None
        self.message = "Start a practice attempt, then trace the guide with your index finger."
        self.suggestion = None
        self._checkpoint_time = 0.0
        self._load()

    @property
    def target(self):
        return self.curriculum[min(self.index, len(self.curriculum) - 1)]

    @property
    def can_save(self):
        return not self.finished and any(sample.get("writing", False) for sample in self.samples)

    def state(self):
        return {"target": self.target, "stage": self.target["stage"], "index": self.index,
                "total": len(self.curriculum), "attempts": self.attempt_counts.get(self.target["id"], 0),
                "can_save": self.can_save, "recording": self.recording, "completed": self.completed,
                "saved_count": self.saved_count, "finished": self.finished,
                "samples": len(self.samples), "metrics": self.metrics, "message": self.message,
                "suggestion": self.suggestion}

    def _load(self):
        if self.progress_path.exists():
            value = _read_json(self.progress_path)
            if value.get("version") != 1:
                raise ValueError("Unsupported practice progress version")
            index = value.get("index")
            if type(index) is not int or not 0 <= index < len(self.curriculum):
                raise ValueError("Invalid practice progress index")
            self.index = index
            for field in ("completed", "finished"):
                if type(value.get(field, False)) is not bool:
                    raise ValueError("Invalid practice progress flag")
            self.completed = value.get("completed", False)
            self.finished = value.get("finished", False)
        self._reconcile_recordings()
        if self.active_path.exists() and not self.finished:
            draft = _read_json(self.active_path)
            self._validate_trial(draft)
            if draft.get("target", {}).get("id") == self.target["id"]:
                if (self.recordings_directory / f"{draft['trial_id']}.json").exists():
                    # Recording commit succeeded but progress update may have
                    # failed. Treat that UUID as committed exactly once.
                    self.finished = True
                    self._progress()
                    return
                self.samples = draft.get("samples", [])
                self.strokes = draft.get("strokes", [])
                self.transitions = draft.get("trigger_transitions", [])
                self.trial_id = draft.get("trial_id")
                self.message = "Recovered an interrupted attempt. Save its observed strokes or retry."
                self.recording = False

    def _validate_trial(self, trial):
        _trial_id(trial.get("trial_id"))
        if trial.get("version") != 1 or not isinstance(trial.get("target"), dict):
            raise ValueError("Invalid practice recording metadata")
        if trial["target"].get("id") not in {item["id"] for item in self.curriculum}:
            raise ValueError("Unknown practice exercise")
        rows = trial.get("samples")
        if not isinstance(rows, list) or len(rows) > MAX_TRIAL_SAMPLES:
            raise ValueError("Invalid practice sample list")
        previous = None
        for row in rows:
            if not isinstance(row, dict) or type(row.get("valid")) is not bool or type(row.get("writing")) is not bool:
                raise ValueError("Invalid practice observation")
            for key in ("raw_xy", "mapped_xy", "filtered_xy"):
                _point(row.get(key))
            t = row.get("t")
            if not row.get("event"):
                if not isinstance(t, (float, int)) or not math.isfinite(t) or (previous is not None and t <= previous):
                    raise ValueError("Practice observations must have increasing finite timestamps")
                previous = t
            elif t is not None and (not isinstance(t,(float,int)) or not math.isfinite(t)):
                raise ValueError("Invalid practice event timestamp")
            if row["writing"] and (not row["valid"] or row.get("raw_xy") is None or row.get("filtered_xy") is None):
                raise ValueError("Ink sample lacks valid index coordinates")
        strokes = trial.get("strokes")
        if not isinstance(strokes,list) or any(not isinstance(stroke,list) for stroke in strokes):
            raise ValueError("Invalid practice stroke list")
        for stroke in strokes:
            for point in stroke: _point(point)
        transitions = trial.get("trigger_transitions")
        if not isinstance(transitions,list) or any(not isinstance(item,dict) or
                not isinstance(item.get("t"),(float,int)) or not math.isfinite(item["t"]) or
                type(item.get("pressed")) is not bool for item in transitions):
            raise ValueError("Invalid practice trigger transitions")

    def _reconcile_recordings(self):
        counts = {}
        for path in self.recordings_directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{32}", path.stem) is None:
                continue  # Other explicit exports may share this directory.
            trial = _read_json(path)
            self._validate_trial(trial)
            if trial["trial_id"] != path.stem:
                raise ValueError("Recording identity does not match its filename")
            key = trial["target"]["id"]
            counts[key] = counts.get(key, 0) + 1
        self.attempt_counts = counts
        self.saved_count = sum(counts.values())

    def _progress(self, finished=None):
        _atomic_json(self.progress_path, dict(version=1, index=self.index, attempts=self.attempt_counts,
                     saved_count=self.saved_count, completed=self.completed,
                     finished=self.finished if finished is None else finished))

    def _payload(self):
        return dict(version=1, trial_id=self.trial_id, target=self.target,
                    coordinate_space="mirrored_capture", raw_units="normalized_image_xy",
                    filtered_units="canvas_pixels", landmark=8, config=asdict(self.config),
                    samples=self.samples, strokes=self.strokes, trigger_transitions=self.transitions,
                    metrics=self.metrics, saved_at=time.time())

    def _checkpoint(self, force=False):
        now = time.monotonic()
        if self.trial_id is not None and (force or now-self._checkpoint_time >= 1.0):
            _atomic_json(self.active_path, self._payload())
            self._checkpoint_time = now

    def _reset(self):
        self.samples, self.strokes, self.transitions = [], [], []
        self.current_stroke = None
        self.last_timestamp = None
        self.last_trigger = False
        self.metrics = None
        self.trial_id = None
        self.recording = self.finished = False
        if self.active_path.exists():
            self.active_path.unlink()

    def start(self):
        if self.completed:
            raise ValueError("The curriculum is completed. Retry to repeat the final exercise.")
        if self.recording:
            return self.state()
        if self.can_save:
            raise ValueError("Save the recovered attempt or retry before recording again")
        self._reset()
        self.trial_id = uuid4().hex
        self.recording = True
        self.message = f"Trace {self.target['text']}. Release between separate strokes, then save the attempt."
        self._progress()
        self._checkpoint(force=True)
        return self.state()

    def observe(self, timestamp, raw_xy, filtered_xy, valid, reason, trigger, writing):
        if not self.recording:
            return
        if len(self.samples) >= MAX_TRIAL_SAMPLES:
            self.recording = False
            self.current_stroke = None
            self.message = "This attempt reached its recording limit. Save it and start another attempt."
            self._checkpoint(force=True)
            return
        t = float(timestamp)
        if not math.isfinite(t):
            self.interrupt("invalid_timestamp")
            return
        if self.last_timestamp is not None and t <= self.last_timestamp:
            self.interrupt("out_of_order")
            return
        if self.last_timestamp is not None and (t - self.last_timestamp) * 1000 > self.config.stale_ms:
            self.interrupt("stale_gap")
        raw, filtered = _point(raw_xy), _point(filtered_xy)
        valid = bool(valid and raw is not None)
        writing = bool(writing and valid and filtered is not None)
        if bool(trigger) != self.last_trigger:
            self.transitions.append(dict(t=t, pressed=bool(trigger)))
            self.last_trigger = bool(trigger)
        if not writing:
            self.current_stroke = None
        elif self.current_stroke is None:
            self.current_stroke = len(self.strokes)
            self.strokes.append([])
        if writing:
            self.strokes[self.current_stroke].append(list(filtered))
        mapped = map_reach(raw, self.config) if valid else None
        self.samples.append(dict(t=t, raw_xy=raw, mapped_xy=mapped, filtered_xy=filtered,
                                 valid=valid, reason=str(getattr(reason, "value", reason)),
                                 trigger=bool(trigger), writing=writing, stroke_id=self.current_stroke))
        self.last_timestamp = t
        self._checkpoint()

    def interrupt(self, reason="interrupted"):
        if not self.recording:
            return
        self.current_stroke = None
        if (self.samples and self.samples[-1].get("event") and
                self.samples[-1].get("reason") == str(reason) and
                self.samples[-1].get("t") == self.last_timestamp):
            return
        if len(self.samples) >= MAX_TRIAL_SAMPLES:
            self.recording = False
            self._checkpoint(force=True)
            return
        # An event is distinct from a camera frame; no made-up timestamp/point.
        self.samples.append(dict(t=self.last_timestamp, raw_xy=None, mapped_xy=None,
                                 filtered_xy=None, valid=False, reason=str(reason),
                                 trigger=self.last_trigger, writing=False, stroke_id=None, event=True))
        self._checkpoint(force=reason in ("practice_exit", "practice_stop", "focus_lost"))

    def _measure(self):
        observed = [s for s in self.samples if not s.get("event")]
        ink = [s for s in observed if s["writing"]]
        rejection = 1 - sum(s["valid"] for s in observed) / max(1, len(observed))
        output = {"observed_frames": len(observed), "ink_samples": len(ink),
                  "recorded_strokes": len(self.strokes), "rejection_rate": rejection,
                  "trace_deviation_px": None, "stationary_rms_px": None,
                  "filter_offset_px": None,
                  "note": "Guide deviation measures tracing performance, not fingertip ground-truth accuracy."}
        if not ink:
            return output
        raw = np.asarray([s["mapped_xy"] for s in ink])
        filtered = np.asarray([s["filtered_xy"] for s in ink])
        output["filter_offset_px"] = float(np.linalg.norm(raw - filtered, axis=1).mean())
        if self.target["id"] == "symbols:dot":
            output["stationary_rms_px"] = stationary_jitter(filtered, np.asarray([s["t"] for s in ink]))
        guide_strokes = [np.asarray(points) * (self.config.canvas_width - 1, self.config.canvas_height - 1)
                         for points in self.target["strokes"]]
        distances = []
        for path in guide_strokes:
            if len(path) == 1:
                distances.append(np.linalg.norm(filtered - path[0], axis=1))
            else:
                for a, b in zip(path, path[1:]):
                    direction = b - a
                    squared = float(direction @ direction)
                    amount = np.clip((filtered - a) @ direction / squared, 0, 1) if squared > 0 else np.zeros(len(filtered))
                    distances.append(np.linalg.norm(filtered - (a + amount[:, None] * direction), axis=1))
        if distances:
            output["trace_deviation_px"] = float(np.min(np.asarray(distances), axis=0).mean())
        return output

    def finish(self):
        if not self.can_save:
            raise ValueError("Record at least one valid ink sample before saving")
        self.current_stroke = None
        self.metrics = self._measure()
        self.recording = False
        path = self.recordings_directory / f"{_trial_id(self.trial_id)}.json"
        if not path.exists():
            _atomic_json(path, self._payload())
        self._reconcile_recordings()
        self._progress(finished=True)
        self.finished = True
        if self.active_path.exists():
            self.active_path.unlink()
        self.message = "Attempt saved. Retry for another repetition or continue to the next guide."
        return self.metrics

    def retry(self):
        self._reset()
        self.completed = False
        self._progress()
        self.message = "Ready for another attempt."
        return self.state()

    def next(self):
        if self.recording or not self.finished:
            raise ValueError("Save this attempt or skip it before continuing")
        if self.index == len(self.curriculum) - 1:
            self.completed = True
            self._progress()
            self.message = "Curriculum completed. Your recordings are saved in your profile."
            return self.state()
        self._reset()
        self.index += 1
        self._progress()
        self.message = "Ready for the next guide."
        return self.state()

    def skip(self):
        self._reset()
        self.finished = True
        return self.next()

    def fit(self):
        """Suggest a filter from real repeated trials; never auto-adopt settings.

        This deliberately does not use the older PersonalizationEngine evaluator,
        which reports shape placeholders and cannot establish held-out benefit.
        The narrow objective balances measured dot jitter with moving-filter
        displacement; it is neither handwriting recognition nor sensor latency.
        """
        if self.recording:
            raise ValueError("Finish the active attempt before fitting settings")
        dots, moving = [], []
        for path in self.recordings_directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{32}", path.stem) is None:
                continue
            trial = _read_json(path)
            self._validate_trial(trial)
            name = trial.get("target", {}).get("id", "")
            valid = [s for s in trial.get("samples", []) if s.get("writing") and s.get("valid")]
            if name == "symbols:dot" and len(valid) >= 30:
                dots.append(trial)
            elif name.startswith("symbols:") and "line" in name and len(valid) >= 10:
                moving.append(trial)
        if len(dots) < 2 or len(moving) < 2:
            self.suggestion = "For a measured suggestion, save two steady-dot attempts (30 ink samples each) and two line attempts (10 ink samples each)."
            return {"available": False, "message": self.suggestion}
        dots.sort(key=lambda t: t["saved_at"])
        moving.sort(key=lambda t: t["saved_at"])
        training, validation = [dots[0], moving[0]], [dots[-1], moving[-1]]

        def evaluate(trials, min_cutoff, beta):
            stationary, displacement = [], []
            for trial in trials:
                config = replace(self.config, min_cutoff=min_cutoff, beta=beta)
                filter_ = OneEuro2D(config)
                previous_stroke = None
                raw_points, filtered_points, timestamps = [], [], []
                last_time = None
                for row in trial["samples"]:
                    if not row.get("valid") or not row.get("writing"):
                        filter_.reset()
                        previous_stroke = last_time = None
                        continue
                    t = float(row["t"])
                    if row["stroke_id"] != previous_stroke or (last_time is not None and (t-last_time)*1000 > config.stale_ms):
                        filter_.reset()
                    point = row["mapped_xy"]
                    filtered = filter_.update(point, t)
                    previous_stroke, last_time = row["stroke_id"], t
                    raw_points.append(point)
                    filtered_points.append(filtered)
                    timestamps.append(t)
                raw, output = np.asarray(raw_points), np.asarray(filtered_points)
                if trial["target"]["id"] == "symbols:dot":
                    stationary.append(stationary_jitter(output, np.asarray(timestamps)))
                else:
                    displacement.append(float(np.linalg.norm(raw-output, axis=1).mean()))
            jitter = float(np.mean(stationary))
            offset = float(np.mean(displacement))
            return dict(stationary_rms_px=jitter, moving_filter_offset_px=offset,
                        score=jitter + .25 * offset)

        options = [(self.config.min_cutoff, self.config.beta)]
        options.extend((cutoff, beta) for cutoff in (.6,.9,1.35,2.) for beta in (.005,.02,.05))
        cutoff, beta = min(options, key=lambda p: evaluate(training, *p)["score"])
        current = evaluate(validation, self.config.min_cutoff, self.config.beta)
        candidate = evaluate(validation, cutoff, beta)
        recommended = (candidate["score"] < current["score"] * .95 and
                       candidate["moving_filter_offset_px"] <= current["moving_filter_offset_px"] * 1.1 + .5)
        prefix = "Suggested" if recommended else "Keep current settings; the candidate did not improve the held-out balance. Candidate"
        self.suggestion = (f"{prefix}: min cutoff {cutoff:g} Hz, beta {beta:g}. "
                           f"Held-out dot jitter {current['stationary_rms_px']:.2f} → {candidate['stationary_rms_px']:.2f} px; "
                           f"line filter offset {current['moving_filter_offset_px']:.2f} → {candidate['moving_filter_offset_px']:.2f} px. "
                           "No settings were changed automatically.")
        report = {"available": True, "recommended": recommended, "min_cutoff": cutoff, "beta": beta,
                  "current": current, "candidate": candidate,
                  "training_trial_ids": [t["trial_id"] for t in training],
                  "validation_trial_ids": [t["trial_id"] for t in validation],
                  "message": self.suggestion,
                  "note": "Measured replay of observed pixel coordinates; displacement is not end-to-end latency."}
        _atomic_json(self.directory / "practice_suggestion.json", report)
        return report

