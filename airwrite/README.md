# AirWrite: Tracking, Calibration, Dataset & Training Guide

## Run

Requires `Python 3.10+` (tested with `py -3.11`) and `requirements-airwrite.txt`
for desktop/webcam operation, or `requirements-headless.txt` for headless
dataset QC, splits, and pure-NumPy model training without Qt/OpenGL.

- Native PySide6/QPainter whiteboard: `.\run_airwrite.bat`
- Localhost browser studio (`http://localhost:8765`): `.\run_localhost_web.bat` (or `py -3.11 -m airwrite --web --port 8765`)
- Headless training & 30 Hz feature export: `py -3.11 scripts/train_writer.py --data-root <path>`

Restart any already-running server instance to pick up code changes.

## Core Modules

- `airwrite/tracker.py`: Windows `CAP_MSMF` default capture with automatic `CAP_DSHOW`
  fallback (`LatestFrameCapture`), single capture mirror flip, MediaPipe VIDEO adapter,
  physical-handedness conversion, session hand lock (`LOCKED_HAND`, `ANYONE_HAND`,
  `COLOR_CAP_FINGER`), rigid 5-point palm anchor stabilization, overlap & anatomical gates.
- `airwrite/config.py`: tracking, anatomical, calibration, overlay, and filter defaults
  (`camera_backend="CAP_MSMF"`, `max_tip_jump_palm=1.15`, `stale_ms=150.0`, `hijack_iou=0.15`).
- `airwrite/filters.py`: separate timestamp-driven x/y One-Euro filters, optional 4-point
  homography, depth compensation, and reach-box mapping.
- `airwrite/pen_controller.py`: `HOVER` / `WRITING` / `SUSPENDED` / `PAUSED` state machine
  plus canonical re-exports of `TrimReason`, `TrimOp`, and `TrimResult` from `core.transit.edge_trim`.
- `airwrite/session.py`: camera-independent session orchestration for browser and replay tests.
- `airwrite/whiteboard_ui.py`: native PySide6/QPainter whiteboard and calibration UI.
- `airwrite/web.py`, `airwrite/web.html`, `airwrite/*.js`: localhost studio server,
  Collect Data / Train My Model studios, live finger overlay, and calibration UI.
- `core/calibration.py`: deterministic hold/reach calibration helpers and RMS calculations.
- `core/transit/edge_trim.py`: non-destructive boundary trimming (`RELEASE_TAIL`,
  `ONSET_LEAD_IN`, `TRACKING_SPIKE`, dot preservation) and `path_length_xy`.
- `core/dataset/`: privacy-enforced v2 landmark-only storage (`FORBIDDEN_MEDIA_EXTENSIONS`
  blocks image/video extensions), non-blocking recorder with FPS overflow protection,
  active-ink visibility QC, leak-free split generation, dataset card, and pure-NumPy
  dual-stream DTW + ink geometry model (`combined_model.py`, `training_studio.py`).
- `scripts/train_writer.py`: pure-NumPy headless training, promotion-gate evaluation,
  and fixed-rate 30 Hz feature exporter (`ink_vs_transit` + session-disjoint split manifest).

## Layer 1: Mirroring and Hand Locking

Immediately after each successful `cap.read()`, capture applies `frame = cv2.flip(frame, 1)`
exactly once. MediaPipe, preview, calibration, canvas, and saved PNG exports share this
single mirrored-capture coordinate convention.

MediaPipe Left/Right labels are inverted once in `physical_handedness()`. Validate handedness
on your webcam if its driver pre-mirrors frames.

The lock tracks the rigid 5-point palm anchor (wrist `0` + MCP knuckles `5, 9, 13, 17`).
Any second detected hand whose landmark bounding-box IoU exceeds `0.15` invalidates tracking
and clears the lock. Missing hands and stale frames (`> 150 ms`) also invalidate tracking and
require recovery plus a fresh trigger before new ink starts.

## Layer 2: Anatomical and Kinematic Gates

Supported tips are thumb `4`, index `8`, middle `12`, ring `16`, and little `20`.
Index extension checks prevent substituting the middle finger when index is curled, and the
anatomical chain guard rejects impossible fingertip dislocations relative to palm scale
(distance `0` to `9`).

Fingertip motion relative to the rigid palm anchor is checked in units of palm scale with
default `max_tip_jump_palm=1.15` per nominal 30 FPS interval (tolerating brisk handwriting
while rejecting single-frame blur teleports). For 1–2 blurred frames while the palm remains
solid, `stabilized_tip` carries using `palm_anchor + last_valid_tip_rel`; switching
`tracking_anchor` to `whole_hand` tracks a weighted knuckle/palm point directly.

## Layer 3: Calibration and Filtering

Optional four-step calibration (Acquire → Steady Hold → Reach Box → Review & Save) measures
2D normalized RMS jitter and comfortable reach without blocking access to the whiteboard.
Separate One-Euro x/y filters operate on actual capture timestamps with configurable
`min_cutoff`, `beta`, and `d_cutoff`.

## Layer 4: Pen State, Edge Trim & Privacy-First Dataset Training

Triggers support `space` (hold Space), `toggle_space` (press to start/stop), and `pinch`
(hysteresis `0.28` / `0.38` normalized by palm scale). Invalid tracking ends active ink,
resets x/y filters, and requires `recovery_frames=3` valid frames plus a fresh trigger edge.

`core/transit/edge_trim.py` provides non-destructive boundary trimming returning
`TrimResult(kept_start_idx, kept_end_idx, trimmed_start_idx, path_removed_px, raw_points_unchanged=True)`
while preserving single-point dots (`.`, `i`, `j`).

Dataset collection writes **only** landmarks, 2D strokes, trigger signals, timestamps, and
metadata under the gitignored `data/dataset/` folder. `FORBIDDEN_MEDIA_EXTENSIONS` rejects
raw image/video formats at storage time. Because `data/dataset/` is not committed to Git,
copy or mount it separately when running `scripts/train_writer.py` on remote ML workers.

## Verification and Honest Limits

Run the full unfiltered verification suites from the repo root:

```powershell
py -3.11 -m pytest -q
node --test tests/test_collect_studio_ui.js tests/test_studio_ui.js tests/test_training_studio_ui.js tests/test_typography.js tests/test_wizard.js
```

Current verified suite counts: **453 pytest tests** + **32 Node.js tests**.
Real-camera FPS, detection latency, and accuracy depend on hardware, driver buffering,
lighting, and camera placement. Measure real-hardware performance locally with
`py -3.11 scripts/measure_tracking_and_toggle.py`.

The required MediaPipe model is `assets/hand_landmarker.task`
(`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`).
