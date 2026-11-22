# Airwrite: native tracking and calibration

## Run

From the project directory, run `run_airwrite.bat` using
Python 3.10+ and dependencies in `requirements-airwrite.txt`. The installed Python
3.11 is selected by the batch launcher. Native PySide6/QPainter is the default.
The optional browser interface starts with `run_airwrite.bat --web --open-browser`.
Restart any already-running instance to load these changes.

## Updated files

- `airwrite/tracker.py`: DirectShow capture, single capture flip, MediaPipe VIDEO,
  physical-handedness conversion, hand lock, overlap and anatomical gates.
- `core/calibration.py`: deterministic acquisition/hold/reach/review wizard,
  normalized RMS analysis, filter tuning, atomic setup save and startup load.
- `airwrite/whiteboard_ui.py`: native QPainter canvas, wizard controls and guide,
  trigger handling, anti-bridge transitions, filtering and cached rendering.
- `airwrite/config.py`: all tracking, anatomical, calibration and filter defaults.
- `airwrite/filters.py`: separate timestamp-driven x/y One-Euro filters and mapping.
- `airwrite/pen_controller.py`: HOVER/WRITING/SUSPENDED/PAUSED state machine.
- `airwrite/main.py`: CLI, automatic setup load, native/default and browser routes.
- `airwrite/session.py`: camera-independent session orchestration for browser/replay.
- `airwrite/web.py`, `airwrite/web.html`: optional browser controls using the same
  calibration wizard and mirrored coordinates.
- `core/__init__.py`: lightweight package marker. Legacy suite modules have been
  removed from the active project.
- `tests/airwrite/`: synthetic tracking, calibration, Qt and HTTP regressions.

## Layer 1: mirroring and background-hand rejection

Immediately after each successful `cap.read()`, capture applies
`frame = cv2.flip(frame, 1)` exactly once. MediaPipe, preview, calibration, canvas
and saved PNG all use this mirrored-capture coordinate system. There is no second
preview flip and no output-x inversion. User-right motion therefore increases
canvas x for an ordinary front-facing, unmirrored camera feed.

MediaPipe Left/Right labels are inverted once in the adapter as specified by the
capture convention. Validate physical handedness on the actual camera, especially
if its driver already mirrors frames. The software cannot infer driver pre-flips.
The old `--no-mirror` setting is rejected. Legacy configuration files without a
coordinate-space marker have their reach-box x bounds migrated once on load;
new saves explicitly use `coordinate_space: mirrored_capture`.

The lock follows the midpoint of wrist 0 and middle MCP 9. Any other detected
hand whose landmark-box IoU exceeds 0.15 invalidates tracking and immediately
clears the lock. Missing hands and stale frames also clear it. The pen state
machine still requires recovery and a new trigger before new ink can start.
This rejects detected overlapping hands; it does not perform scene segmentation
or guarantee identity if MediaPipe misses another hand.

## Layer 2: anatomical and kinematic gates

Selected tips are thumb 4, index 8, middle 12, ring 16 and little 20.
For index tracking, distance(8,0) must exceed distance(6,0). A failed check returns
ANATOMY; the application never substitutes landmark 12 for landmark 8.

Fingertip motion relative to the palm center is compared in units of palm scale
(distance 0 to 9). A change above `max_tip_jump_palm=0.8` per nominal 30 FPS
interval returns TIP_JUMP. The time allowance is based on consecutive evaluated
frames and does not grow throughout a series of rejected samples. Palm-relative
coordinates are used only for this sanity test. Output mapping always uses
absolute mirrored-image XY, with no wrist-relative normalization.

These are anatomical heuristics. A mislabeled landmark that satisfies both gates
can still pass. Deliberately curled index pinches may fail the extension check;
choose another pen tip or Space mode if needed.

## Four-step calibration

Click **Calibrate**, or press **Shift+C**. Drawing is paused during the wizard.

1. **Acquire:** select the pen fingertip and place it inside the green guide box
   `(0.25, 0.15, 0.75, 0.85)`.
2. **Steady hold:** keep it steady for at least 2.0 continuous seconds and collect
   60 valid samples. Tracking loss, stale/duplicate samples or movement more than
   0.04 normalized units from the hold anchor restarts the measurement. The
   latest 60 actual observations are retained; frames are not fabricated.
3. **Reach box:** trace the comfortable writing rectangle with the tracked pen.
   Click **Finish trace** after covering its four edges. At least 20 samples and
   a span of 0.10 in both image axes are required. Accepted sample minima/maxima
   define `(xmin,ymin,xmax,ymax)`.
4. **Review and save:** inspect the displayed RMS and box, then click **Save setup**.
   The wizard atomically writes `my_setup.json` with 60 timestamped samples,
   sample count, hold duration, RMS x/y, total RMS, reach box, pen/trigger selection,
   coordinate convention and filter settings. No synthetic calibration is installed
   as a user's measured setup. Cancel/Escape exits without overwriting a setup.

Changing the selected tip during calibration restarts acquisition. Normal startup
loads `my_setup.json` when present; `--setup path.json` selects a different setup.
Explicit CLI fingertip/trigger/beta options override loaded settings. Recalibrate
when changing tip, camera placement, resolution or writing posture.

RMS is computed in normalized image coordinates:

`rms = sqrt(mean((x - mean(x))**2 + (y - mean(y))**2))`

This measures detector noise and hand position variation together. It is not a
medical diagnosis or a frequency-specific physiological tremor measurement.

## Layer 3: adaptive filtering

The reach box clamps/maps mirrored-image XY into the entire canvas. Separate
One-Euro x/y filters use actual capture timestamps, filtered derivatives and
`cutoff = min_cutoff + beta * abs(filtered_velocity)`.

Calibration chooses the base cutoff:

| Normalized 2D RMS | min_cutoff |
| --- | --- |
| <= 0.003 (explicit rock-steady threshold) | 1.35 Hz |
| Between 0.003 and 0.008 | Linear transition from 1.35 to 0.90 Hz |
| > 0.008 | 0.90 Hz |

At exactly 0.008, the transition reaches 0.90 Hz. `d_cutoff=1.0` and pixel-unit
`beta=0.02` remain configurable. The RMS-based choice is the requested heuristic;
it does not promise zero lag or a universally optimal filter.

## Layer 4: pen state and rendering

Hold Space to draw, release to end. Pinch activates below the palm-normalized ratio
0.28 and releases above 0.38. Thumb/index pinch uses their midpoint and discards
its first two onset samples; a dot in that mode needs a third accepted sample.

Invalid tracking ends the active stroke, resets x/y filters, and requires a new
trigger. Recovery needs three valid samples and an observed valid OFF before a
later ON. A held trigger never resumes the old stroke after a loss.

Capture and inference run off the GUI thread. Latest-result delivery has a latched
interruption counter, preserving invalid periods and pinch-release events even
when a later result replaces them before the GUI polls. The independent GUI
watchdog rejects frames older than 150 ms. Space key-up ends ink and resets the
filters in the event handler without waiting for another camera frame. Pinch
release ends ink on its observed frame, before filtering/appending its coordinate.
Python/Qt/Windows scheduling is not hard real-time: an exact-millisecond response
deadline and zero end-to-end latency are not guaranteed.

QPainter draws only the latest live segment into a cached image. Finished strokes
use bounded centripetal Catmull-Rom interpolation split at >=60-degree corners.
Single-point and <2 px strokes become filled circles of radius pen_width/2.
Original filtered points are retained; smoothing cannot reconstruct unsampled
corners. Undo/redo, clear, pause/resume and PNG export are available.

## Controls

- Space: hold to write in Space mode.
- P: pause/resume; release the trigger before restarting.
- C: clear. Shift+C: calibration wizard. Escape: cancel calibration.
- Ctrl+Z / Ctrl+Y: undo / redo. S: save PNG.
- Fingertip and trigger selectors: choose the pen and activation mode.

## Verification and limits

**70 tests passed** with Python 3.11 during cleanup verification on 2026-11-18.
Use the verification commands in [the root README](../README.md), which select
the correct Python installation. Coverage includes offscreen
QPainter rendering, a complete Qt calibration/save/load flow, exact single-flip
capture, label conversion, reach mapping, index extension and teleport rejection,
overlap lock release, sample/time requirements, movement resets, RMS thresholds,
mailbox-preserved invalid/release events, and no appended tail on either trigger's
release. No physical-camera handwriting or fixed 30 FPS guarantee was measured.

`tune_filter.py` and `tests/airwrite/sequences/` retain reproducible synthetic
filter measurements. The prior beta=0.02 fixture run measured 64.493322% jitter
reduction and 5.264066 px mean spatial lag at min_cutoff=1.0. These do not measure
real-camera performance or validate the new user-specific cutoff settings.

The official model is `assets/hand_landmarker.task`. Its source is
https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python
and the linked model download at
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Lighting, occlusion, monocular depth, blur, camera-driver buffering and 30 FPS
sampling still limit performance. The reach box provides stable absolute mapping;
it cannot recover 3D motion caused by wrist rotation.

## Cleanup and next improvements

Legacy source/configuration files were archived in `.cleanup-backups/` before
removal. Generated Node dependencies and the unused Python 3.8 environment were
removed. Saved notes remain in `data/notes/`; model assets and measurement fixtures
remain in place. See `docs/cleanup-20261118.json` for the removal manifest and
`docs/IMPROVEMENTS.md` for prioritized, unimplemented feature improvements.
