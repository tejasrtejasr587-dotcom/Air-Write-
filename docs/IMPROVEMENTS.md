# Air-writing improvement roadmap

This roadmap follows the source audit during the project cleanup. These are proposed follow-up changes; the cleanup does not implement them. Removing unused applications and dependencies improves structure and installation size. It does not establish a higher frame rate: that requires measurements with the real camera.

## 1. Correct index tracking and pen transitions first

- **Confirmed: pinch mode can track a midpoint instead of the index tip.** In `airwrite/tracker.py`, `HandTracker.update()` uses the thumb/index midpoint when `pinch_conflict` is true. For the requested index-only experience, always output landmark 8. Make Hold-Space the initial writing control so closing a pinch does not move the writing finger. If pinch remains optional, use it only to control pen state. Remove the fingertip selector from that simplified mode.
- **Confirmed: ordinary pinch release is treated as tracking loss in the native UI.** `TrackingWorker.publish()` increments `invalid_epoch` on release, and `WhiteboardWindow.consume()` sends an invalid tracking event to the pen controller. This unnecessarily invokes suspended-state recovery and can suppress a quick next stroke. Preserve release events separately from loss events; release should end ink and reset filtering, while actual loss must also require a fresh trigger. Verify rapid dots, short letters, and release/re-press events that occur between UI polls.
- **Confirmed: saved calibration is insufficiently validated.** `core/calibration.py:load_setup()` checks summary metadata but does not validate the recorded samples. Missing required keys can raise `KeyError` instead of a clear setup error. Validate the complete schema, finite numeric values, sample dimensions/count, elapsed time, reach bounds, and recorded RMS consistency. Reject malformed settings with an understandable message and preserve the last working setup.
- **Confirmed: the browser timeout depends on inference returning.** Stale-frame handling in `airwrite/web.py:WebRuntime._run()` shares the inference loop. A blocked detector call delays the 150 ms suspension. Add an independent watchdog and test delayed inference, camera disconnects, overlapping hands, and held-trigger re-entry. Keep the native and browser pen rules consistent.

## 2. Add guided practice that measures personal movement

The existing wizard acquires a hand, measures a steady hold, collects a reach box, and saves settings. It does not yet present a handwriting curriculum or train a personal recognition model.

Proposed progression:

1. **Symbols:** dots, straight lines, circles, arcs, and zigzags at several comfortable speeds. Measure stationary jitter, overshoot, corner accuracy, and delay separately.
2. **Letters:** large lowercase and uppercase examples, then smaller examples. Include dotted letters and repeated pen lifts.
3. **Words:** short familiar words, then longer words; assess spacing, stroke continuity, and tracking losses.
4. **Sentences:** comfortable practice with line guides; assess sustained accuracy, speed, and fatigue.

Show the target before recording, give a clear start/stop control, allow retries, and explain the measured result. Record timestamped raw index coordinates, validity/rejection reasons, trigger transitions, and filtered coordinates. Do not save camera video by default. Measure holds at multiple positions and wrist angles so one stationary sample does not define every movement.

Treat initial personalization as tuning tracking and filtering parameters. Recognizing letters or words is a separate feature requiring labeled examples and independent evaluation; it should not be implied by calibration alone.

## 3. Give controls distinct, understandable meanings

| Control | Intended effect |
| --- | --- |
| Reach / sensitivity | How much physical movement covers the canvas; calibrate the comfortable reach box first. If adding gain, show any resulting clipping or unreachable edges. |
| Responsiveness | How quickly the pen follows motion; expose a bounded setting mapped to One-Euro speed sensitivity (`beta`). |
| Steady-hand smoothing | Reduce small stationary fluctuations through the minimum cutoff, with a live comparison. Avoid smoothing that erases dots or corners. |
| Practice speed | Change the pace of demonstrations or a tracing guide, independently of cursor movement. |
| Pen size | Change ink width without changing tracking or smoothing. |

Include reset-to-default and restore-last-profile controls. Avoid one ambiguous “pen speed” slider that changes both gain and lag. Start with One-Euro tuning before adding additional filters; each extra stage needs evidence that it improves the result without excessive delay.

## 4. Evaluate and save profiles reliably

Use repeated practice examples for tuning and different held-out repetitions for evaluation. Compare against the default profile on stationary RMS, path error, corner overshoot, pen lag, rejection frequency, and missed dots. Report tradeoffs instead of claiming one setting is universally best.

Save versioned profiles with camera resolution, coordinate convention, reach box, filter parameters, measurement quality, and timestamps. Keep a known-good profile for rollback. Allow users to review or delete practice records. Avoid promising detector retraining when only filter parameters are being optimized.

## 5. Reduce browser work and benchmark the camera path

`WebRuntime.snapshot()` currently renders and encodes the canvas and camera preview while holding the shared session lock on each poll. This can delay pen commands and tracking updates. Cache images by frame/canvas revision, take short consistent snapshots under the lock, and encode outside it. Reuse encoded results across clients and avoid transmitting unchanged canvas images. Measure before deciding whether binary image transport is necessary.

Run a real-camera benchmark on the user's machine with representative short and long writing sessions. Record capture/inference/display rates separately, capture-to-ink latency, dropped/stale frames, CPU use, and memory growth. Include native and localhost modes, long strokes, calibration, undo/redo, and multiple browser clients. Target 30 FPS and report observed results and conditions; no real-camera performance benchmark is established by this audit.

Keep anti-bridge tests as a release requirement: loss or overlap must end the stroke, filtering must reset on loss or release, and re-entry with a held trigger must never draw a connecting line.
  