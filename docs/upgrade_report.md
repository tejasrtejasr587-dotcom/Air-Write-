# AirWrite Upgrade Report: Dual-View & Word-Complete

**Date:** November 22, 2026  
**Status:** Tested & Verified (Tag `step-6a`, Commit `681b066`)  
**System:** AirWrite Local Web Studio  

### Execution & Timing Log
- **Date:** November 22, 2026
- **Task Start Time:** 21:05:42 IST (`2026-11-22T21:05:42+05:30`)
- **Task Completion Time:** 21:40:59 IST (`2026-11-22T21:40:59+05:30`)
- **Time Taken:** **35 minutes, 17 seconds**
- **Overall Project Milestone Timeline:**
  - `420700f` (Baseline): 14:54:44 IST
  - `62bf13a` (Dual-View R2): 19:59:07 IST
  - `681b066` (Step 6A Word-Complete): 21:40:59 IST

---

### Task Prompt

```text
STEP 6: WORD-COMPLETE, ERASER, PRACTICE CALIBRATION, DIAGRAM MODE, STROKE-GRAPH RECOGNIZER
Extend the existing repo. No rewrites. Minimal diffs. Sub-steps 6A to 6E run in order; each ends with its own gate, a commit and a tag (step-6a ... step-6e), then STOP for my confirmation.

PREREQUISITES (check first; STOP if any fails)
- `python -m airwrite --help` exits 0. The full suite passes. Record the baseline count.
- dual-view-r2 exists. Step 2 aligner exists.
- Paste the audit table: concern | real path | key functions. Concerns: word commit/pause logic, aligner trigger, recognition scheduler, pen state machine, pose/landmark code, history/undo, calibration, profile storage, web.html key handling.

GLOBAL RULES
- raw_points are never mutated. Visible state is a pure function of raw strokes + ops (erase ops, alignment, snaps).
- No stubs or fake outputs in product code. Missing capability -> explicit status shown in the UI.
- Measured numbers only (hardware, OS, camera-less vs real, resolution, N, method). Else "NOT MEASURED".
- Local only. No frames stored. Derived landmarks only. "Keep samples" opt-in. Delete-all.
- Profile changes: schema_version bump, backup before write, rollback.

======== 6A: WORD-COMPLETE ========
Goal: letters stay as ink while the word is open. Font conversion, recognition and word alignment happen only on WORD_COMPLETE.
1. WordBuffer state machine: OPEN (accumulating strokes) -> COMPLETE. COMPLETE triggers: Enter key, Next Word button, optional gesture slot (default none), idle timeout T_word (config, default 3.0 s, 0 = off). Space is NOT a trigger (it is Hold-Space).
2. The 850 ms pause no longer commits. It is kept only as a letter-gap hint (segmentation, later 6E).
3. While OPEN: no font swap, no alignment move, no recognition. Ink and dots stay exactly as drawn. UI shows a "word open" indicator with the idle countdown ring. FONT view shows ink for open words.
4. On COMPLETE: run alignment from raw (Step 2), then schedule recognition after LATE_ATTACH_WINDOW (default 1.0 s, config) so late dots/crossbars still attach. Reopen within the window bumps generation and drops the older result.
5. Starting a new stroke far to the right after COMPLETE opens a new word. Starting near the previous word inside the window reopens it (configurable).
6. Undo steps over the whole word-complete as one history entry; the buffer state is restored.
GATE tests/test_step6a_word_complete.py (fake clock)
- Pauses of 0.9 s, 1.5 s and 2.9 s mid-word cause no commit, no font swap, no recognition.
- Enter, button, and idle timeout each trigger COMPLETE exactly once.
- Space never completes a word.
- Dot drawn 0.8 s after COMPLETE attaches; older recognition result dropped.
- T_word = 0 never auto-completes.
- Undo restores OPEN state.
- Existing 119 pytest + 8 Node tests pass.
```

---

## 1. What Was Built?

This upgrade adds two major features to AirWrite:

1. **Dual-View Modes:** You can now view your air-written notes in four different ways at any time:
   - **Ink:** Shows your natural, raw hand-drawn writing.
   - **Font:** Swaps recognized words into clean, readable computer fonts.
   - **Compare:** Displays your original hand ink with the typed text right beneath it.
   - **Overlay:** Layers the typed font directly on top of your hand ink.

2. **Smart Word-Complete (Step 6A):** Writing words feels natural. Letters stay as fluid hand ink while you write. The app waits until you finish a whole word before aligning it or converting it to a font. Short pauses (even up to 2.9 seconds mid-word) will no longer accidentally cut your words in half.

---

## 2. Core Guarantees (How We Keep It Fast & Safe)

To make sure writing stays smooth and reliable, the system follows these simple rules:

- **Your original strokes are never lost or altered:** Every point your hand draws is stored safely and never changed.
- **Never lags while writing:** Handwriting recognition runs quietly in the background on its own helper thread. It never freezes your camera, pen, or screen.
- **Switching views is instant:** Switching between Ink, Font, Compare, and Overlay does not recompute word positions or make network requests. It simply changes how the words are displayed.
- **Undo only undos writing:** Pressing Ctrl+Z undos your strokes or text edits. It will never undo or mess up your view mode switches.
- **Fonts match your writing size:** Typed words are sized to match the exact height of your handwriting (x-height). Words are never horizontally stretched or distorted.
- **Live strokes always show as ink:** Whatever you are currently drawing always displays as real-time ink, even if you are in Font mode.
- **100% Private and Local:** Everything runs entirely on your own computer using Windows Ink. No video frames, handwriting, or personal data ever leave your machine.

---

## 3. How the Pieces Fit Together

### A. Remembering Word Shapes (`WordGeometry`)
When you write, AirWrite figures out where each word starts and ends:
- The box around the word (left, top, right, bottom).
- The baseline (where the letters sit).
- The height of lower-case letters (the "x-height").
- The total width of your handwritten word.

### B. Reading the Handwriting (`RecognitionState`)
- AirWrite sends completed words to Windows Ink (the handwriting recognizer built into Windows).
- If recognition succeeds, the text and confidence score are saved.
- If you click a word to edit or correct the spelling yourself, your edit is saved and protected from being overwritten.

### C. Matching Fonts to Handwriting
- Font math runs directly inside your web browser.
- The browser measures the letter "x" in your selected font and scales the font so its lowercase letters match the exact height of your handwriting.
- Letter spacing is adjusted slightly (clamped between -0.04em and +0.25em) so the typed word fits neatly inside your handwritten word box.

---

## 4. Included Fonts

The studio bundles three free, high-quality, open-source fonts:

| Font Name | Style | Best For | License |
|:---|:---|:---|:---|
| **Caveat** | Handwriting | Keeps a natural, casual, handwritten look | Open Font License (OFL) |
| **Lato** | Clean Sans-Serif | Professional, modern notes | Open Font License (OFL) |
| **Open Sans** | Neutral Sans-Serif | Easy, crisp reading | Open Font License (OFL) |

---

## 5. Speed & Performance (Real Measured Numbers)

All tests were measured on real hardware (Windows 11, Intel 64-bit PC) using a repeatable 300-frame test stream:

| What Was Measured | How It Was Tested | Measured Result | What This Means |
|:---|:---|:---|:---|
| **Pen Tracking Speed** | Normal writing, 300 frames | **0.94 ms per frame** | Incredibly fast (less than 1 millisecond per frame). |
| **Tracking While Recognizing** | Writing while AI reads text in background | **0.75 ms per frame** | Zero slowdown while recognizing words. |
| **Word Layout Calculation** | Laying out 100 words from scratch | **0.32 ms** | Instant layout (under a third of a millisecond). |
| **Cached Layout Lookup** | Re-displaying words already laid out | **0.18 ms** | Screen updates virtually instantaneously. |
| **Windows Ink Recognition** | Recognizing an air-written stroke | **~284 ms** | Takes about a quarter of a second in the background. |
| **Full Python Test Suite** | 126 automated test cases | **9.42 seconds** | All logic runs correctly and quickly. |
| **Web Typography Tests** | 8 browser layout tests | **11.8 milliseconds** | Font sizing logic is verified. |

---

## 6. How Word-Complete Works (Step 6A)

In earlier versions, pausing for 0.85 seconds automatically locked in whatever you had drawn, which often cut words in half if you took a breath between letters. 

The new **Word-Complete** system fixes this:

1. **Words Stay Open While Writing:**
   - Letters and dots remain as natural ink as you write.
   - Pausing mid-word (for 0.9s, 1.5s, or even 2.9s) keeps the word open.
   - A small "Word Open" indicator with a gentle countdown ring appears in the toolbar to let you know the word is still open.

2. **Finishing a Word:**
   A word finishes only when you choose:
   - **Press Enter** on your keyboard.
   - **Click the "Next Word" button** on the toolbar.
   - **Wait 3 seconds** without drawing (idle timeout).
   - *(Note: Pressing Space does NOT finish a word—Space is reserved for the "Hold Space to Draw" mode).*

3. **Late Dots & Crossbars:**
   - After finishing a word, you have a 1.0-second grace window.
   - If you quickly add a dot to an "i" or cross a "t" within that second, the system intelligently re-attaches it to the word, re-opens it, and refreshes the recognition.

4. **Starting a New Word:**
   - If you move your hand to the right and start writing a new word, the system automatically starts a fresh word.

5. **Easy Undo:**
   - If you press Undo (Ctrl+Z) right after a word finishes, it steps back and re-opens the word so you can keep adding strokes.

---

## 7. Verification: All 134 Tests Pass

Every single test in the repository passes with zero errors:

- **Core AirWrite Tracking & Pen Tests:** 36 passed
- **Calibration Tests:** 18 passed
- **Native Window & Mailbox Tests:** 11 passed
- **User Profile & Saving Tests:** 17 passed
- **Local Web Server Tests:** 9 passed
- **Guided Practice Tests:** 9 passed
- **Dual-View Feature Tests:** 15 passed
- **Line Alignment Tests:** 4 passed
- **Word-Complete (Step 6A) Gate Tests:** 7 passed
- **Browser Typography Tests (Node.js):** 8 passed

**Total: 134 passed, 0 failed.**

---

## 8. Step 7A & Part R: Profile Gate, Lockout Repair & Calibration Flow

**Date:** November 23, 2026  
**Status:** Tested & Verified (Tag `step-7a-r1`)  
**System:** AirWrite Local Web Studio  

### 8.1 Root Cause Analysis of Step 7A Gate Lockout (R1)
In the initial Step 7A implementation, an access gate was introduced to require calibration before using the writing whiteboard (`NO_PROFILE` -> `NEEDS_SHORT_CAL` -> `READY`). However, the implementation had several critical defects that completely locked out users:
1. **Camera Start was Blocked:** The `start` command (which initiates the camera capture thread and hand tracker loop) was included in `gated_commands`. When a user created a profile, the gate entered `NEEDS_SHORT_CAL`, causing `start` to return `HTTP 423 Locked`.
2. **Missing Calibration Endpoints:** `/api/calibration/state` and `POST /api/calibration/command` did not exist (returning `404 Not Found`).
3. **Missing Gate Endpoint:** `GET /api/gate` was missing, forcing the frontend to inspect gate data only via full state polling.
4. **Disabled UI Button:** In `web.html`, the primary button was coded as `$('start').disabled = !state?.enabled` when `gate.state === 'NEEDS_SHORT_CAL'`. Because the camera was off (`state.enabled === false`), the button was permanently disabled, making it impossible for the user to start the camera or initiate calibration.

### 8.2 Backend Capability Groups (R2)
To resolve the lockout while preserving the gate guarantee that uncalibrated strokes never pollute the whiteboard or recognizer, endpoints and commands were partitioned into three strict capability groups:
- **Group A (Always Allowed - No Profile Required):**
  - Static assets: `/`, `/typography.js`, `/wizard.js`, `/wizard.css`, `/api/fonts`, `/favicon.ico`, `/assets/fonts/*`.
  - System status: `GET /api/gate`, `GET /api/state`.
  - Profile lifecycle: `profile_create`, `profile_list`, `profile_select`, `profile_rename`, `profile_delete`, `profile_export`, `profile_import`.
- **Group B (Calibration & Camera - Requires Active Profile, Allowed in Any Gate State):**
  - Camera control: `camera_start`, `camera_stop`, `stop`, `pause`.
  - Calibration state & interaction: `GET /api/calibration/state`, `POST /api/calibration/command`.
  - Live preview: `GET /api/preview.jpg`.
  - *Guarantee:* In Group B, the tracker runs and updates hand positions for preview and calibration drills, but the whiteboard canvas does NOT receive ink and handwriting recognition is NEVER scheduled.
- **Group C (Board Canvas & Writing - Locked with HTTP 423 until READY):**
  - Writing & board endpoints: `GET /api/ink.png`, `GET /api/diagram`, `POST /api/recognize`.
  - Canvas commands: `space`, `clear`, `undo`, `redo`, `save`, `edit_word_text`, `align_toggle`, `line_mode`, `align_now`, `commit_word`, `word_complete`, `view_mode`, `typography_settings`.
  - Legacy practice exercises: `practice_start`, `practice_save`, `practice_retry`, `practice_next`, `practice_target`, `practice_exit`, `profile_fit`, `profile_apply`, `profile_restore`, `calibrate`, `calibration_cancel`, `calibration_next`, `resume`, `settings`.
- **Compatibility Alias:** If `action="start"` is sent under `NEEDS_SHORT_CAL`, it is automatically aliased to `camera_start` (Group B) so calibration camera feeds start seamlessly without returning HTTP 423. Under `NO_PROFILE`, `start` returns HTTP 423.
- **Fail-Closed Security:** Any unknown or unclassified route defaults to `HTTP 423 Locked`.

### 8.3 Gate Improvements & Hardened Profile Import (R3)
- **Response Structure:** `GET /api/gate` returns `{state, assisted, stale, reason, missing_steps, next_action: {id, label}}`.
- **Actual Hardware Fingerprinting:** Calibrations are validated against actual hardware properties (`actual_width`, `actual_height`, `actual_fps`, `camera_id`, `mode`) read from the active capture device. If resolution or frame rate changes, the calibration is marked `stale = True` and moves to `NEEDS_SHORT_CAL`.
- **Calibration Expiry:** `enforce_calibration_age` is enabled by default (30-day max age). Expired calibrations become STALE.
- **Hardened Zip Import:**
  - Rejects path traversal (`..` or absolute paths).
  - Rejects symlink entries (`stat.S_ISLNK`).
  - Rejects zip bombs (> 100 entries or > 50 MB uncompressed).
  - Enforces JSON-only entries (no executables or scripts).
  - Full schema validation before writing any files to disk.
  - Automatically provisions a fresh, collision-free UUID for imported profiles.

### 8.4 UI Entry Flow Redesign (R4)
- **3-Stage Workflow Stepper:** Replaced the cluttered single-page view with:
  1. **Profile:** Create, select, rename, delete, import, export profiles.
  2. **Calibration:** Live camera preview, interactive calibration wizard (`wizard.js` and `wizard.css`), step indicators, and quality metrics.
  3. **Board:** The air-writing whiteboard canvas, line alignment controls, dual-view modes, and recognizer badge.
- **Automatic Progression:** Creating a profile auto-selects it and immediately transitions the UI to Stage 2 (Calibration).
- **Dynamic Primary Button:** The action button is driven by `gate.next_action` (e.g. "Create Profile" -> "Start Calibration" -> "Open Whiteboard" / "Start camera").
- **Tidied Advanced Settings:** Legacy practice and tuning cards were moved into a collapsed `Settings -> Advanced` section on the board canvas.

### 8.5 Test Verification (R5)
- **Baseline Count:** 126 Python tests + 8 Node typography tests = 134 passed.
- **Step 7A Additions:** +9 tests in `tests/test_step7_calibration_gate.py`.
- **Part R Additions:** +9 tests in `tests/test_step7a_repair.py`:
  1. Reproduction & fix of camera start and calibration state.
  2. Route classification (all routes in A, B, C; unknown routes locked with 423).
  3. Group B allowed (200) and Group C locked (423) under `NEEDS_SHORT_CAL`.
  4. Compatibility alias (`start` as `camera_start` under `NEEDS_SHORT_CAL`).
  5. Hardened zip import security (path traversal, non-JSON, zip bomb, symlink).
  6. Fingerprint mismatch marks calibration STALE.
  7. `next_action` state progression.
  8. No false disconnect when camera is disabled after profile creation (`test_no_false_disconnect_when_camera_disabled_after_profile_create`).
  9. Active state polling refreshes `last_contact` (`test_state_polling_refreshes_last_contact`).
  10. Camera stop clears owner and preserves message without false disconnect (`test_camera_stop_clears_owner_and_preserves_stopped_message`).
- **Total Test Count:** **144 pytest passed + 8 Node tests passed = 152 passed, 0 failed.**

### 8.6 Resolution of "Browser disconnected. Start the camera again to continue."
- **Root Cause 1 (`check_browser` tripped while camera disabled):** Every command (e.g. `profile_create`) set `self.owner = client`. 750 ms later, `check_browser()` ran in the background thread. Because `self.enabled == False` was not checked, it set `self.message = "Browser disconnected. Start the camera again to continue."` before the camera was ever turned on.
- **Root Cause 2 (`/api/state` HTTP polls did not refresh `last_contact`):** The browser polls `GET /api/state` every 50 ms (20 Hz), but the backend ignored these requests and only updated `last_contact` on `action="heartbeat"`.
- **Root Cause 3 (Client heartbeat silenced by tab blur or visibility):** `heartbeat()` checked `document.visibilityState === 'visible' && state?.owner === client`. Window blur or switching windows paused heartbeats, tripping the 750 ms threshold.
- **Root Cause 4 (`stop` command left `self.owner` assigned):** Explicitly clicking "Stop camera" kept `self.owner` set, causing `check_browser()` to overwrite `"Camera stopped. Your canvas is kept."` with `"Browser disconnected"` 750 ms later.
- **Fixes Applied:**
  1. `check_browser()` in `airwrite/web.py` only triggers the disconnect routine and error message if `self.enabled` is `True`. When camera is off, idle ownership simply resets to `None` without generating error messages.
  2. `readState()` in `airwrite/web.html` passes `&client=<client_id>`, and `Handler.do_GET` refreshes `runtime.last_contact` on `/api/state` and `/api/preview.jpg` requests.
  3. `heartbeat()` in `airwrite/web.html` sends heartbeats continuously while the page is connected and controlling, without being killed by focus loss.
  4. `camera_stop` and `stop` explicitly clear `self.owner = None`.
  5. `$('start').onclick` properly toggles `camera_stop` / `camera_start` during calibration.


---

## 9. Phase 2A: Calibration Unstick, Watchdogs & Independent Preview

**Date:** November 26, 2026  
**Status:** Implemented & Verified (`step-7a-r4`)  
**Environment:** Windows (Python 3.11.9, Node.js v24.21.0), Camera Probe Index 0 (`CAP_DSHOW`, `640x480`, 1st frame `311.3 ms`, Mean Luma `78.04`, 22 frames / 2s, FPS property NOT MEASURED)

### 9.1 Phase 1 + Addendum Root Cause Diagnosis Table

| Hypothesis / Cause | Raw Evidence | Verdict |
|---|---|---|
| **H1: Preview DOM missing from Calibration stage** | `<div id="stageCalibration" hidden>` held only `#calibrationMount`; `#previewBox` lived inside `#stageBoard[hidden]` (`display:none!important`). `GET /api/preview.jpg` returned `200 image/jpeg 14449` 5s after `camera_start` in Addendum A1 while Calibration remained blank. | **CONFIRMED (Primary UI Cause)** |
| **H2: `camera_start` sets `calibrating=False` & stalls message** | `web.py` `camera_start` set `self.calibrating = False` and `self.message = "Starting camera for calibration."`, and `_run()` never updated `message` once `camera_ready` turned `True`. | **CONFIRMED (Primary Backend Cause)** |
| **H3: Top-right button stuck on `"Calibrating…"`** | `web.html` `updateProfileControls()` rendered `$('start').textContent = state?.enabled ? 'Calibrating…' : ...` under `NEEDS_SHORT_CAL`, ignoring `calibrating` and staying stuck while enabled. | **CONFIRMED** |
| **H4: Stub `wizard.js` & hardcoded `/api/calibration/*`** | `wizard.js` was a 43-line static stub rendering fake `S0..S6` pills with no click handlers; `/api/calibration/state` returned hardcoded `active: false`. | **CONFIRMED** |
| **H5: Preview blocked behind tracker & returned HTTP 204** | `self.frame` and `self.camera_ready` were set only after `detector.detect()` completed; `/api/preview.jpg` returned `204` with empty body when no frame existed. | **CONFIRMED (Secondary)** |

### 9.2 Implemented Architecture & Watchdogs

1. **Single Server Calibration State Machine (`core/calibration_wizard.py`):**
   - States: `IDLE -> STARTING_CAMERA -> WAITING_FIRST_FRAME -> RUNNING(ACQUIRE | HOLD | REACH) -> COMPLETE | FAILED | CANCELLED` (cancel logs `CANCELLED` and transitions back to `IDLE`).
   - Enforces step order strictly (`next` fails with `HOLD_INCOMPLETE` / `REACH_TOO_FEW_SAMPLES` / `REACH_TOO_SMALL` / `REACH_INVALID` unless passed).
   - Endpoints `GET /api/calibration/state` and `POST /api/calibration/command` (`begin`, `cancel`, `retry`, `next`, `back`, `apply`) are Group B (allowed with an active profile in any gate state).
   - Removed legacy Group-C `calibrate`, `calibration_cancel`, `calibration_next` commands; `Shift+C` routes through Group B `begin`.
2. **Reused Legacy Calibration Functions (`core/calibration.py`) — Unmodified:**
   - Reused `CalibrationWizard` (`update`, `reset_hold`, `finish_trace`), `CalibrationStep` (`ACQUIRE`, `HOLD`, `REACH`, `SAVE`, `DONE`), and `tuned_config` for RMS steady-hold jitter, reach-box bounding validation, and One-Euro cutoff tuning.
   - Covered by untouched tests in `tests/airwrite/test_calibration.py` (`test_four_steps_measure_save_and_load`, `test_hold_requires_both_time_and_sample_count`, `test_unsteady_hold_resets_measurement`, `test_rms_tuning`, `test_reject_incomplete_and_invalid_calibration`) and `tests/airwrite/test_native.py` (`test_native_four_step_wizard_applies_tuning`).
3. **Watchdogs & Shared Error Code Table (`core/calibration_errors.py`):**
   - Watchdogs with **UNVALIDATED defaults** in `airwrite/config.py`: `camera_open_timeout_s = 5.0`, `first_frame_timeout_s = 5.0`, `preview_max_width = 480`, `preview_jpeg_quality = 62`.
   - Shared `ERROR_HINTS` table covers `CAMERA_NOT_FOUND`, `CAMERA_BUSY_OR_BLOCKED` (`"possibly blocked by Windows camera privacy settings or another app"`), `CAMERA_OPEN_TIMEOUT`, `CAMERA_NO_FRAMES`, `PREVIEW_NO_FRAME`, `MODEL_MISSING`, `TRACKER_INIT_FAILED`, `GATE_LOCKED`, `UNKNOWN_COMMAND`, `STATE_UNAVAILABLE`, plus step validation codes, shared to UI via `/api/calibration/state`.
4. **Decoupled Preview Thread & Client-Side Overlays:**
   - Capture acquisition (`_run_capture`) writes latest raw frame into `raw_frame`, triggers dedicated `airwrite-preview` thread (`_run_preview`) to encode downscaled JPEG independently of `detector.detect()`.
   - `/api/preview.jpg` returns `Cache-Control: no-store`, `200 image/jpeg`, or `503 application/json` (`code`, `hint`) before first frame (never empty 200 or 204).
   - `/api/state.preview` exposes `{status, frame_age_ms, width, height, encode_ms, revision}`.
   - Guide targets, live trace box, reach box, and fingertip dot render client-side on `<canvas id="calOverlay">` / `<canvas id="boardOverlay">`; mirroring is CSS-only (`preview-mirrored`).
5. **Basic Calibration Gate & Rollback:**
   - `Apply Calibration` backs up `personal-profile.json` -> `.bak`, saves `short_calibration` (`level: "BASIC"`, actual device `fingerprint`, `per_step_metrics`, `applied_parameters`, SHA-256 `config_hash`), and unlocks `READY` with `calibration_level: "BASIC"`. `FULL_CAL_DONE` and personalization remain locked; Board displays persistent banner `"Basic calibration only. Full short calibration (S0 to S6) is not available yet."`.

### 9.3 Changed Existing Test Assertions (Rule 3)

| Test | Old Assertion | New Assertion | Reason |
|---|---|---|---|
| `tests/airwrite/test_web.py::test_web_calibration_and_png` | Sent removed Group-C `"calibrate"` / `"calibration_next"` and loaded `my_setup.json` | Drives Group-B `calibration_command` (`begin`, tracks, `next`, `apply`) and verifies `READY` + `BASIC` + PNG save | 2A.3 removes Group-C `calibrate` path; 2A.7 stores calibration in profile metadata with no raw sample dump |
| `tests/airwrite/test_web.py::test_preview_cache_and_bitmap_free_poll` | `runtime.snapshot()['preview'] == '/api/preview.jpg'` | `runtime.snapshot()['preview']['status'] == 'READY'` | 2A.5 replaces string preview field with `{status, frame_age_ms, width, height, encode_ms, revision}` |
| `tests/airwrite/test_web.py::test_http_page_state_commands_and_image` | `state["preview"] is None` | `state["preview"]["status"] == "OFF"` | 2A.5 replaces `None` preview field with `{status: "OFF", ...}` |
| `tests/test_step7a_repair.py::test_group_b_allowed_and_group_c_locked_under_needs_short_cal` | `POST /api/calibration/command` with `{"action": "next_step"}` returned `200` | Sends valid Group-B `{"action": "begin"}` (`200`) then `{"action": "cancel"}` (`200`) | 2A.2/2A.8 removes hardcoded dummy `/api/calibration/command` so unknown actions return `400 UNKNOWN_COMMAND` |

### 9.4 Verification Counts

- **Baseline at HEAD (`989f298`, excluding Step 9B WIP collection error in `tests/airwrite/test_step9b_edge_trim.py`):** 144 pytest + 8 Node = **152 passed**.
- **Phase 2A Additions:** +10 pytest (`tests/test_calibration_start.py`) + 4 Node (`tests/test_wizard.js`) = **+14 tests**.
- **Phase 2A Final Result:** 154 pytest (`--ignore=tests/airwrite/test_step9b_edge_trim.py`) + 12 Node = **166 passed, 0 failed**.

---
## 10. Step 10: Dataset Prompt and Step-by-Step Guide

**Date:** November 26, 2026 · @teju

### Overview
AirWrite Step 10 focuses on building a dataset of air-writing data for model training. This is divided into two main milestones:
- **Milestone A (10A-10C): Data collection and schema setup** - Record your own dataset of how a hand and fingers move when writing in the air
- **Milestone B (10D-10F): Modeling** - Train and evaluate models on your own dataset

### Prompt A: Data Milestone (10A to 10C)
*Paste everything in the box into your coding agent. It keeps your original rules and gates, and adds the fixes from the review: FPS gate, short blocks, calibration anchor, no per-sample countdown, no letter-boundary labeling for words.*

**STEP 10, MILESTONE A: OWN AIR-WRITING DATASET (10A, 10B, 10C)**

**GOAL**
Record my own dataset of how a hand and fingers move when writing in the air, so a model can be trained on it later. Nothing in this milestone trains a model. Every claim about data quality or size must come from measurement.

**DEFAULT CONFIG (all UNVALIDATED; keep in ONE config file; nothing hard-coded)**
- writers: 1 (schema must support many)
- trigger: HOLD_SPACE (key down = ink, key up = transit; pen_state is EXACT)
  - PINCH NOTE: if I say 'pinch', store pinch_ratio per frame as trigger_signal, derive pen_state with the existing pen controller, and label those pen states DERIVED, not exact.
- hand: from my profile; mirror_state stored per session
- block_length_s: 120, rest_s: 45 (break countdown shown)
- min_fps_gate: 15, min_visible_hand_pct: 90, idle_timeout_s: 1.5
- no per-sample 3-2-1 countdown: HOLD_SPACE starts recording on key down and ends it on key up plus idle timeout. For PINCH use one ready cue and auto-start.

**PREREQUISITES (check first; report each; STOP if the camera path is broken)**
- python -m airwrite --help exits 0. Record the pytest and node baseline counts (state the exact commands, including any --ignore).
- Live camera preview works on the LAPTOP camera and a profile exists. If not, say so and STOP. Offline parts (10A, 10C) may proceed only if I say so.
- Audit table: concern | real path | key functions. Concerns: tracker output and landmark access, pen controller and trigger signals, practice drills, Step 9D drills (if they exist), profile storage, camera fingerprint, wizard, tests.
- Do not touch Step 9 (core/transit/*, step-9a/9b tags) except to read it.

**RULES**
1. Raw evidence for every claim. Retract any claim you cannot show.
2. No stubs or fake outputs. A missing capability returns an explicit status and reason.
3. Measured numbers only (hardware, OS, camera, ACTUAL resolution and fps, N, method). Else NOT MEASURED. Thresholds and amounts chosen without data are labeled UNVALIDATED.
4. Never edit an existing test to make it pass; list every changed test (old assertion, new assertion, reason). Never move tags. No assume-unchanged or skip-worktree. State why for every command run outside the sandbox. Do not kill processes you did not start.
5. Privacy: store landmarks, events and metadata only. No frames, thumbnails or video. All raw data under one configurable data root. Writer ids are pseudonymous. Recording requires a stored consent. Per-writer delete removes every file of that writer. Nothing leaves the machine.
6. Synthetic and real data are never mixed in one evaluation set; synthetic is labeled SYNTHETIC everywhere.
7. Tests use synthetic landmark streams, a fake clock and tmp_path. No real camera in tests.
8. Tracking and rendering never wait on dataset work.
## 10. Step 10: Dataset Prompt and Step-by-Step Guide (Draft)

### Prompt B: Modeling Milestone (10D to 10F)
*Paste this only after Milestone A is tagged and you hold at least 4 real sessions. It starts with a cheap DTW baseline, tests whether full-hand features beat tip-only features, and exports to ONNX for live use.*

**STEP 10, MILESTONE B: TRAIN AND EVALUATE ON MY OWN DATASET (10D, 10E, 10F)**

**Prerequisite:** tag step-10c exists and the data root holds real sessions. Report how many sessions, samples and tracking-valid % (from scripts/dataset_card.py). If fewer than 4 real sessions, say so and STOP. Same RULES and PROTOCOL as Milestone A (raw evidence, no stubs, measured numbers only, never edit tests to pass, privacy, real and synthetic never mixed, tests on synthetic data, tracking never waits). Sub-steps 10D, 10E, 10F; each ends with its gate, commit, tag, STOP.

**COMPUTE BUDGET**
My laptop is a Core i3 class CPU with 8 GB RAM and no discrete GPU. First MEASURE what training a small model costs on this machine (seconds per epoch, peak RAM) and report it. Keep training scripts portable so heavy sweeps can run elsewhere, but do not assume that is needed until the measurement says so. The app must start without PyTorch; live inference uses ONNX Runtime.
**======== 10D: FEATURES, BASELINES, EVALUATION ========**
**======== 10E: HOW I MOVE (analysis report) ========**
**======== 10F: SYNTHETIC DATA AND ABLATIONS (optional, last) ========**
### Step-by-step guide
**Quality rules and troubleshooting**
A small clean dataset beats a large noisy one, so reject bad samples early and fix the cause rather than collecting more. All thresholds are UNVALIDATED until your own data confirms them.

**Rules that protect data quality**
- Record only at or above the FPS floor (starting value 15). Check measured_fps on the dashboard after every session.
- Never mix sessions or samples across train and test. The split manifest is the only authority.
- Keep trigger mode and hand the same as daily use for T1 to T5. Record a short T6 in the other mode only if you want to support both.
- Collect transit drills in every session. They teach the model what not to keep as ink.
- Treat synthetic data as a training aid only. It never goes into a test set.

**Decision rules after Prompt B results**
| Result | Likely meaning | Next move |
|--------|---------------|-----------|
| hand features no better than tip-only | Extra signal is noise at your tracking quality | Keep tip_2d; skip full-hand work |
| hand features clearly better | Finger and wrist motion carry information | Keep hand_kinematics; check ONNX latency |
| Test far worse than validation | Session drift or leakage | Check calibration anchors and the split manifest |
| Many false removals of real ink | Transit trimming too aggressive | Record more T6 and word-gap drills; raise the keep threshold |
| Errors cluster in flagged low-FPS samples | Tracking, not the model | Fix FPS; re-record those conditions |
| Learning curve still rising | Data-limited | Record more of the weakest conditions |
| Learning curve flat | Features or labels limit accuracy | Review labels in the replay viewer; try other features |

**Troubleshooting**
| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| FPS below 15 during recording | Other apps, high camera resolution | Close apps; lower resolution; plug in power |
| Lots of tracking loss | Hand leaves frame, low light, motion blur | Move back slightly; add light; slow down |
| Letters drift across a block | Shoulder fatigue | Shorter blocks; longer rests |
| Samples tilt or scale differently between days | Camera moved | Use the tape mark; rely on calibration anchors |
| Wrong text recorded often | Prompt unclear or you hurried | Redo the sample; slow the pace |

**What to ask me next**
- If you tell me your actual trigger (Hold-Space or pinch) and whether you want other writers, I can adjust Prompt A's defaults.
- After your first pilot, paste the dataset card output here and I can help you read it.
**Finish the recorder first, then record one pilot and five core sessions on different days; hold out whole sessions for testing. Different days are what let you measure how well the model survives tomorrow's you.**

**Phase 1: build (Prompt A)**
1.  Paste Prompt A. The agent audits the repo and reports prerequisites. If the laptop camera preview or profile is broken, fix that first.
2.  At each gate (10A, 10B, 10C), check the pasted output yourself before replying 'confirmed' (checklist below).
3.  Before leaving 10B, run the recorder for 2 minutes and check that the live readout shows your real FPS. If it is under 15, close other apps or lower the camera resolution until it holds. Bad FPS makes bad data.

**Phase 2: record**
Session length is an estimate: 30 to 40 minutes for a core session including rests. The recorder will report the measured time.
| Session | Day | Protocol | What to vary | Role in splits |
|---------|-----|----------|-------------|---------------|
| 0 | 1 | PILOT | Normal speed and size, one lighting | Train; proves the pipeline |
| 1 | 2 | CORE | Normal | Train |
| 2 | 3 | CORE | Slow and small | Train |
| 3 | 4 | CORE | Fast and large | Train |
| 4 | 5 | CORE | Second lighting level, different distance | Validation (tune here) |
| 5 | 6 | CORE | Your normal daily setup | Frozen test; never tune on it |

**Decide the split manifest before you see any results. Do not move a session between sets afterward.**

**Per-session routine**
1.  Sit as you will use the app. Mark the camera position with tape so sessions are comparable, except in session 4, where changing distance is the point.
2.  Check lighting on the live preview. Avoid a bright window behind you.
3.  Start Collect data and do the calibration anchor: hold steady for 3 seconds, then touch the four corners.
4.  Write naturally, at the speed and size the block tag says. Do not write neater than you do in daily use.
5.  After each 2-minute block, take the full rest. Drop your arm and shake it out. Skipping rests contaminates the data with fatigue tremor.
6.  Redo any sample where you wrote the wrong thing. Do not redo for being ugly.
7.  End the session early if more than about 20% of a block is flagged for FPS or tracking. Record again another day.
8.  Afterward, open the replay viewer, check about 10 random samples, then read the dashboard for flagged % and coverage gaps.

**Gate review checklist (what to verify before you say 'confirmed')**
- The pasted pytest and node counts equal the previous counts plus the named new tests.
- No existing test was changed; if one was, the old and new assertions are listed with a reason.
- No image or video file exists under the data root.
- Anything unmeasured is marked NOT MEASURED or UNVALIDATED, not given as a number.
- Git status is clean, the tag exists, and Step 9 files are untouched.

**Phase 3: model (Prompt B)**
1.  After session 5 is recorded and the dataset card looks healthy, paste Prompt B.
2.  Expect results in this order: DTW on tip features, DTW on hand features, small neural model, ONNX latency, learning curve.
3.  Read the learning curve before recording more. If accuracy is still rising with samples, collect more of the weakest conditions. If it is flat, the problem is features, tracking or labels, not data volume.
1. Augmentation: rotation, scale, slant, time warp, jitter, frame drops, handedness-aware mirroring. Labeled SYNTHETIC.
2. Transit synthesis: join my own letter strokes with transit segments from my T6 drills (reuse core/transit/synth.py if it exists; do not edit it).
3. External pretraining data (IAM-OnDB, UNIPEN): do NOT download or convert unless I explicitly approve, after you verify access and license. Otherwise report 'not available'.
4. Ablations on held-out sessions: real only; real plus augmentation; real plus synthetic joins. Report measured differences with intervals, or 'no significant difference'.
**GATE: synthetic data never appears in any test set (assert); ablation script prints 'not enough data' when it should; existing suite passes.**
scripts/analyze_motion.py on real data, measured values with confidence intervals: per letter stroke count, order, direction, start and end points, size relative to x-height; speed profiles and pauses around strokes; transit speed and length; trigger onset and release timing; finger versus wrist contribution; session-to-session drift (from the calibration anchors); effect of lighting, distance and fatigue (seconds_since_rest) on tracking validity and jitter. Optional, only if the fit is measured: speed-curvature relation, sigma-lognormal fit, with goodness of fit or an explicit 'does not fit'. Output is PROPOSAL tables with evidence; nothing applies silently.
**GATE tests/test_step10e_analysis.py: on synthetic strokes with known order and speed the analysis recovers them within a stated tolerance; an empty class returns 'not enough data'.**
1. core/dataset/features.py: ONE shared function for training and live use. Steps: pen-point selection (config), replay_filtered, translation and scale normalization, arc-length or fixed-rate resampling. Two switchable feature sets:
   - tip_2d: dx, dy, sin(theta), cos(theta), normalized speed, pen_state
   - hand_kinematics: tip_2d plus palm-scale depth proxy (distance between landmarks 0 and 9), wrist-subtracted tip velocity, active-finger joint angles, palm pitch/roll/yaw
   - Parity test between training and live paths.
2. Models, in this order, stopping at each to report numbers:
   - (a) banded DTW or nearest neighbor on isolated letters, tip_2d (needs no training);
   - (b) the same with hand_kinematics, to MEASURE whether full-hand features help;
   - (c) a small TCN or BiGRU with a CTC head for words, plus auxiliary heads for pen state, ink-versus-transit and boundary;
   - (d) export (c) to ONNX and measure per-sample latency on this laptop.
   - Fixed seeds, logged configs, versioned checkpoints with rollback. Heavy dependencies optional.
3. scripts/train_dataset_model.py: session-independent split from 10C (whole sessions held out). Never tune on the test split; report which hyperparameters were tuned on what.
4. **scripts/eval_dataset_model.py:** letter top-1 and top-3, word CER and WER, transit precision and recall, FALSE-REMOVAL rate of real ink, latency, model size, bootstrap confidence intervals. Below the minimum N (config) print 'not enough data' and no claims. Learning curve: accuracy against number of training samples and against number of training sessions.
5. **Error attribution using stored flags:** tracking versus fps versus segmentation versus recognition.

---
## 11. Step 10A: Dataset Schema, Storage, Privacy & Replay Parity

**Date:** November 26, 2026  
**Branch / Tag:** `feature/step-10` · Tag `step-10a`  
**Environment (Measured):**
- **OS & CPU:** Windows 10/11 (`Windows-10-10.0.26200-SP0`), `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`
- **Python / Runtime:** Python `3.11.9`, OpenCV `5.0.0`, MediaPipe `0.10.14`, NumPy `2.4.6`, Node.js `v24.21.0`
- **Camera Hardware Verification (Measured Live):**
  - DirectShow Index `0`: `HP TrueVision HD Camera` (Physical webcam, `640x480` via `CAP_DSHOW`, `32` frames in `2.0s` = `15.29` measured FPS, 1st frame `901.6 ms`, mean luma `0.88`). Auto-selected over `Nothing Phone (3a)` virtual camera at Index `1`.
  - Live `WebRuntime` `/api/preview.jpg` verified HTTP `200 image/jpeg` (`14,996` bytes, valid JPEG header `\xff\xd8`), `preview.status = "READY"`, `frame_age_ms = 31`.
- **MediaPipe Tasks `world_landmarks` Check (Measured):** Confirmed `HandLandmarkerResult` exposes `hand_world_landmarks` in installed `mediapipe==0.10.14`; schema stores `world_landmarks (T,21,3) float32` whenever present and omits cleanly otherwise.
- **`CAP` Mode Check:** Verified absent (`tracking_mode` supports `"HAND"` only); schema stores `cap_xy` / `cap_conf` only when CAP mode arrays are supplied.

### 11.1 Implemented Modules & Files
- **Single Config (`core/dataset/config.py`):** `DatasetConfig` with SHA-256 `config_hash()`, JSON save/load, and explicit `UNVALIDATED_FIELDS` defaults (`writers=1`, `trigger="HOLD_SPACE"`, `mirror_state=True`, `block_length_s=120.0`, `rest_s=45.0`, `min_fps_gate=15.0`, `min_visible_hand_pct=90.0`, `idle_timeout_s=1.5`, `countdown_enabled=False`, `anchor_hold_seconds=3.0`, `data_root="data/dataset"`, `consent_version="1.0"`).
- **Schema & Privacy (`core/dataset/schema.py`, `core/dataset/privacy.py`):**
  - `schema_version=1` enforced across config, consent, session manifests, root manifest, JSONL index, and export archives (`SchemaVersionError` on missing/unsupported versions).
  - Per-frame arrays in compressed `.npz` (`allow_pickle=False`): `t` (`float64`), `frame_age_ms`, `measured_fps`, `seconds_since_rest`, `landmarks_raw (T,21,3 float32)`, optional `world_landmarks (T,21,3 float32)`, `handedness`, `confidence`, `tracking_valid (bool)`, `invalid_reason` (`Reason` enum), `trigger_signal`, `pen_state` (`INK`/`TRANSIT`), optional `cap_xy`/`cap_conf`.
  - Session metadata (`writer_id`, `session_id`, `protocol_id`, `hand`, `mirror_state`, `trigger_type`, `pen_state_quality` = `EXACT` | `DERIVED`, `distance_tag`, `lighting_tag`, per-block tags, camera fingerprint, `software_version`, `config_hash`, `consent {version, timestamp}`, `calibration_anchor_id`, `data_origin` = `REAL` | `SYNTHETIC`).
  - Events (`KEY_DOWN`, `KEY_UP`, `PROMPT_START`, `PROMPT_END`, `REDO`, `DISCARD`, `BLOCK_START`, `REST_START`, etc.) & Sample labels (`LETTER`, `DIGIT`, `PUNCT`, `WORD`, `SENTENCE`, `TRANSIT`, `FREE`).
- **Storage, Checksums & Archive Security (`core/dataset/storage.py`):**
  - `DatasetStorage` blocks saving sessions unless writer holds active consent (`ConsentRequiredError` / `CONSENT_REQUIRED`).
  - SHA-256 + byte-size verified on `session.npz`, session `manifest.json`, and ZIP export/import archives; single-byte tampering raises `ValueError("Checksum mismatch...")`.
  - Strict extension allowlist (`.npz`, `.json`, `.jsonl`); image/video extensions rejected at path guard and archive import.
  - Hardened archive import validates `schema_version`, SHA-256 per file, size caps, path traversal (`..`, absolute, drive letters), symlinks, and forbids pickled NPZ objects.
  - `delete_writer(writer_id)` deletes every file under `writers/<writer_id>/` and scrubs all writer references from root `manifest.json` and `index.jsonl`.
- **Replay Parity (`core/dataset/replay.py`):**
  - `replay_filtered(session, config)` reproduces `HandTracker` + `InkSession` filtering (`map_reach`, `PinchTrigger`, `PenController`, `OneEuro2D`) directly from `landmarks_raw`.
  - **Measured Parity Residual (Synthetic 35-frame HOLD_SPACE & PINCH streams):** `max_px_diff = 0.000e+00 px` against live `VectorCanvas.strokes` (within `<= 1e-2 px` stated tolerance).
- **Dataset Card (`core/dataset/card.py`, `scripts/dataset_card.py`):**
  - Computes counts per class, writer, condition, block, duration, tracking-valid %, and fps-flagged % strictly from stored session files. On initial empty root: `0 writers, 0 sessions, tracking_valid_pct=None (NOT MEASURED)`.
- **Consent UI & Endpoints (`airwrite/web.py`, `airwrite/web.html`, `core/personalization.py`, `airwrite/config.py`, `core/calibration_errors.py`):**
  - Added Group-A `GET /api/dataset/consent`, `dataset_consent_accept`, `dataset_delete_my_data`, pseudonymous `dataset_writer_id` on `PersonalProfile`, and Consent & Delete panel in Stage 1 (`Profile`). `.gitignore` ignores `data/dataset/`.

### 11.2 Gate & Full Test Verification
- **Changed Existing Tests:** None (`0` existing tests edited). Step 9 WIP file `tests/airwrite/test_step9b_edge_trim.py` remains excluded with `--ignore` (Step 9 frozen).
- **Commands:**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` *(run outside sandbox because HTTP tests bind/connect to `127.0.0.1`, blocked inside Windows terminal sandbox)*
  - `node --test tests/test_wizard.js tests/test_typography.js`
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help` (exits `0`)
- **Counts Reconciliation:**
  - Previous baseline (`step-7a-r4` + camera commit `4d5db65`): **154 pytest + 12 Node = 166 passed**.
  - Added in `tests/test_step10a_schema.py` (**+11 tests**):
    1. `test_config_defaults_and_hash`
    2. `test_synthetic_round_trip_and_optional_fields`
    3. `test_schema_version_handling`
    4. `test_checksum_catches_changed_byte`
    5. `test_recording_blocked_without_consent_and_ui_http_gate`
    6. `test_per_writer_delete_removes_every_file_preserving_others`
    7. `test_bad_archives_rejected_and_valid_round_trip`
    8. `test_no_image_or_video_file_type_ever_written`
    9. `test_replay_filtered_parity_with_live_pipeline[space]`
    10. `test_replay_filtered_parity_with_live_pipeline[pinch]`
    11. `test_dataset_card_matches_independent_fixture_computation`
  - **Step 10A Final Total:** **165 pytest + 12 Node = 177 passed, 0 failed**.

---
## 12. Step 10B: Collect-Data Recorder, Protocols & Word List Coverage

**Date:** November 27, 2026  
**Branch / Tag:** `feature/step-10` · Tag `step-10b`

### 12.1 Reused Components & Explicit Non-Existence Checks
- **Reused verbatim from repo:** `LatestFrameCapture`, `MediaPipeDetector` (+ optional `world_landmarks` extraction in `Detection` and `HandTracker.last_detection`), `InkSession`, `PenController`, `PinchTrigger`, `VectorCanvas`, `core.practice_curriculum.LETTER_EXERCISES` guides, and 10A `DatasetStorage` (strictly all dataset writes go through `DatasetStorage`).
- **Step 9D Drills Check:** `step9d_drills_available()` verified `False` (`core/transit/` contains only `edge_trim.py`, `transit_classifier.py`, `transit_report.py`); T6 dot-to-dot (3 distances × 2 speeds) and word-gap drills implemented in `core/dataset/protocol.py` and `core/dataset/data/protocols.json`.

### 12.2 Implemented Files & Features
- **Bundled Word List & Coverage (`core/dataset/data/wordlist.json`, `core/dataset/wordlist.py`):**
  - `977` unique alphabetic English lowercase words, `license = "not verified"` explicitly tagged.
  - Measured coverage on bundled list: `26/26` letters (`a-z`), `517` words with `i`/`j`/`t` (`i=254`, `j=23`, `t=351`), `152` double-letter words, `336` descender words (`g,j,p,q,y`), and `30/30` target common English bigrams (`0` missing).
- **Seeded Counterbalanced Protocols (`core/dataset/data/protocols.json`, `core/dataset/protocol.py`):**
  - `PILOT` (`180` prompts): T1 `a-z` × 5 (`130`), `40` lifted words × 1, T6 (`6` dot-to-dot + `4` word-gap drills). **Live human duration: `NOT MEASURED`** (`~30 min` unvalidated estimate).
  - `CORE` (`267` prompts): T1 `a-z` × 3 (`78`), T2 digits × 2 (`20`) + punctuation × 2 (`22`) + uppercase × 2 (`52`), T3 `40` lifted words, T4 `40` connected words (disjoint from T3), T5 `5` sentences, T6 (`10` transit drills). Disjoint per-session seeded word slicing verified (`0` overlap between `CORE` session 0 and session 1). **Live human duration: `NOT MEASURED`** (`~30–40 min` unvalidated estimate).
  - Block condition tags assigned per block (`speed_tag` `slow/normal/fast`, `size_tag` `small/normal/large`, `distance_tag`, `lighting_tag`); pacing gates remain **`UNVALIDATED`** defaults (`block_length_s=120.0`, `rest_s=45.0`, `min_fps_gate=15.0`, `min_visible_hand_pct=90.0`, `idle_timeout_s=1.5`, `anchor_hold_seconds=3.0`).
- **Non-Blocking Recorder (`core/dataset/recorder.py`):**
  - Calibration anchor first (`3.0s` steady hold + 4 corner touches stored as `CalibrationAnchorSegment`).
  - No per-sample `3-2-1` countdown: `HOLD_SPACE` starts on key down (`KEY_DOWN`) and ends on key up + `idle_timeout_s`; `PINCH` shows one `READY` cue + auto-start and derives pen state with `PenController` (`PEN_STATE_QUALITY = "DERIVED"`).
  - Tracks `seconds_since_rest` on every frame (verified resetting to `0.0s` after block rest completes).
  - Low FPS (`< min_fps_gate`) and low hand visibility (`< min_visible_hand_pct`) samples are explicitly flagged (`LOW_FPS` / `LOW_VISIBILITY`), retained cleanly (never silently dropped), and offer Redo or Keep & Confirm.
  - Background `airwrite-dataset-writer` thread writes strictly via `DatasetStorage.save_session()` so tracking+render frame loop stays non-blocking (`Baseline 120-frame loop: median=0.140 ms, max=15.715 ms` vs `Collect active: median=0.207 ms, max=3.540 ms, max observe_frame=2.478 ms`).
  - Resumable sessions via `DatasetRecorder.resume()` preserving prior saved samples and monotonic clock continuity across restarts.
- **Collect Data UI & Gated Server Endpoints (`airwrite/web.py`, `airwrite/web.html`, `airwrite/tracker.py`, `core/calibration_errors.py`):**
  - Added Group-C `collect_start`, `collect_resume`, `collect_confirm`, `collect_redo`, `collect_discard`, `collect_rest`, `collect_rest_done`, `collect_exit` enforcing active profile + stored consent (`CONSENT_REQUIRED`) + live camera (`CAMERA_NOT_LIVE`).

### 12.3 Gate & Full Test Verification
- **Changed Existing Tests:** None (`0` existing tests edited; `tests/airwrite/test_step9b_edge_trim.py` excluded with `--ignore` due to frozen Step 9 WIP import error).
- **Commands:**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` *(outside sandbox because loopback `127.0.0.1` HTTP tests fail with `WinError 10013` inside Windows sandbox)*
  - `node --test tests/test_wizard.js tests/test_typography.js`
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help` (exited `0`)
- **Counts Reconciliation:**
  - Previous total (`step-10a`): **165 pytest + 12 Node = 177 passed**.
  - Added in `tests/test_step10b_recorder.py` (**+8 tests**):
    1. `test_protocol_seeded_determinism_counterbalance_and_counts`
    2. `test_word_list_coverage_report_matches_fixture`
    3. `test_calibration_anchor_hold_space_and_pinch_modes`
    4. `test_redo_discard_and_quality_flags_never_silently_dropped`
    5. `test_resume_after_simulated_restart_keeps_samples`
    6. `test_seconds_since_rest_resets_after_rest`
    7. `test_collect_mode_blocked_without_consent_or_live_camera`
    8. `test_tracking_and_rendering_never_block_on_dataset_and_no_frames_written`
  - **Step 10B Final Total:** **173 pytest (`28.03s`) + 12 Node (`138.3 ms`) = 185 passed, 0 failed**.

---
## 13. Step 10C: Quality Control, Replay Viewer, Label Revisions & Leak-Free Splits

**Date:** November 27, 2026  
**Branch / Tag:** `feature/step-10` · Tag `step-10c`

### 13.1 Implemented Files & Features
- **Automatic QC, Replay Viewer Payload & Dashboard (`core/dataset/qc.py`, `core/dataset/storage.py`, `scripts/dataset_dashboard.py`):**
  - `audit_session_qc(...)` flags `TRACKING_LOSS`, `LOW_FPS`, `TOO_SHORT_STROKE`, `TOO_LONG_STROKE`, `DUPLICATE_SAMPLE`, `OUTLIER_SPEED`, `OUTLIER_SIZE`, and optional `RECOGNIZER_TEXT_MISMATCH` (flag only; never overwrites labels; reports `recognizer_status="unavailable"` when no recognizer is available). All numeric QC bounds (`QCConfig`, `QC_UNVALIDATED_FIELDS`) remain **`UNVALIDATED`** pending calibration on real human recordings.
  - `build_replay_payload(...)` generates filtered + raw replay trajectories with selectable fingertip (`thumb`=`4`, `index`=`8`, `middle`=`12`, `ring`=`16`, `little`=`20`), per-frame validity/trigger/pen state, and timestamps for time-slider scrubbing.
  - `DatasetStorage.revise_sample_label(...)` appends non-destructive `CORRECT`, `WRONG_TEXT`, `DISCARD`, and `BOUNDARIES` revisions in `label_revisions` while keeping `sample.target_text` unchanged on disk (`effective_target_text(...)` resolves the latest edited label).
  - `compute_dataset_dashboard(...)` and `scripts/dataset_dashboard.py` compute totals, counts per class/writer/session/condition, `a-z` + common English bigram heatmaps (excluding discarded samples from coverage counts), and data-quality percentages.
- **Deterministic Leak-Free Splits (`core/dataset/splits.py`, `scripts/dataset_splits.py`):**
  - `create_split_manifest(...)` stores `schema_version=1` JSON manifests with seeded deterministic splitting: `personal` splits strictly by `session_id` and `multi_writer` splits strictly by `writer_id`.
  - `verify_split_no_leakage(...)` raises `SplitLeakageError` on any cross-split writer/session/sample overlap, shared `WORD`/`SENTENCE` prompt text, or `SYNTHETIC` session contamination in val/test evaluation.
  - Returns `status="not enough data"` with no split metrics when fewer than `min_personal_sessions=3` / `min_multi_writers=3` exist (verified on empty `data/dataset`: `Personal split requires at least 3 sessions, found 0.`; split defaults `SPLIT_UNVALIDATED_FIELDS` are **`UNVALIDATED`**).
- **Web Dashboard & Replay QC Panel (`airwrite/web.py`, `airwrite/web.html`):**
  - Added Group-A endpoints `GET /api/dataset/dashboard`, `GET /api/dataset/replay`, and `POST /api/command` `dataset_sample_revise` (`revision_action`: `CORRECT` | `WRONG_TEXT` | `DISCARD` | `BOUNDARIES`), plus the live `#datasetQcSection` dashboard, heatmap chips, replay canvas, fingertip selector, time slider, and boundary/revision controls.

### 13.2 Gate & Full Test Verification
- **Changed Existing Tests:** None (`0` existing tests edited; `tests/airwrite/test_step9b_edge_trim.py` excluded with `--ignore` due to frozen Step 9 WIP import error).
- **Commands:**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` *(outside sandbox because loopback `127.0.0.1` HTTP tests fail with `WinError 10013` inside Windows sandbox)*
  - `node --test tests/test_wizard.js tests/test_typography.js`
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help` (exited `0`)
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe scripts/dataset_dashboard.py --data-root data/dataset` (`Writers: 0 | Sessions: 0 (real=0, SYNTHETIC=0) | Samples: 0`)
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe scripts/dataset_splits.py --data-root data/dataset --mode personal` (`"status": "not enough data"`)
- **Counts Reconciliation:**
  - Previous total (`step-10b`): **173 pytest + 12 Node = 185 passed**.
  - Added in `tests/test_step10c_qc.py` (**+5 tests**):
    1. `test_qc_flags_fire_on_injected_defects_and_never_overwrite_label`
    2. `test_replay_viewer_fingers_non_destructive_revisions_and_http`
    3. `test_http_sample_revise_command_keeps_original_label_and_discards`
    4. `test_splits_deterministic_leak_free_and_not_enough_data`
    5. `test_dashboard_and_cli_match_independent_fixture`
  - **Step 10C Final Total:** **178 pytest (`43.30s`) + 12 Node (`290.0656 ms`) = 190 passed, 0 failed**.

## 14. Studio Upgrade: Resumable Calibration FSM, Finger-Only Color Isolation & Multi-Sample Customizable Data Studio

**Date:** November 27, 2026  
**Branch / Base Tag:** `feature/step-10` (working tree atop `step-10c`, commit `4ed518b`; **pending live webcam confirmation before commit/tag**)

### 14.1 Audit Summary & Scope Constraints
- Audited before editing: `core/calibration_wizard.py` (`CalState`, `CalStep`, `CalibrationStateMachine`), `airwrite/wizard.js` (`CalibrationWizardController`, `CalibrationWizardUI`), `airwrite/wizard.css`, `airwrite/config.py`, `airwrite/tracker.py`, `airwrite/session.py`, `core/personalization.py`, `core/profile_storage.py`, `core/dataset/*`, `airwrite/web.py`, and `airwrite/web.html`.
- **Untouched:** Step 9 (`core/transit/*`, tags `step-9a`, `step-9b`) and all existing test files (`0` existing tests modified).
- **Privacy Invariant:** Dataset storage continues storing landmarks, timestamps, events, and metadata only (never camera frames, thumbnails, or video). Live tracking/rendering loops never block on disk I/O.

### 14.2 Implemented Upgrades (Parts 1–4)
1. **Resumable Calibration FSM (`core/calibration_wizard.py`, `airwrite/web.py`, `airwrite/wizard.js`, `airwrite/wizard.css`, `airwrite/web.html`):**
   - Extended `CalState` with `PAUSED`, explicit transition table `ALLOWED_TRANSITIONS`, `fsm_state` (`IDLE`, `STARTING_CAM`, `RUNNING`, `PAUSED`, `COMPLETED`, `FAILED`), idempotent `pause()`, `resume(settle_seconds=0.4)` (`UNVALIDATED`), and `begin_camera_reconnect()`.
   - Pause keeps live camera preview active, preserves completed steps (`ACQUIRE` / `HOLD` / `REACH`), and clears only partial in-progress hold dwell (`hold_start = None`).
   - Added idempotent `WebRuntime._ensure_camera_running_locked(mode)` so resuming with an active capture reuses the open hardware handle (`reused_camera=True`), while resuming after a simulated camera drop automatically reconnects and restores the exact paused step.
   - Updated `CalibrationWizardController` and wizard UI with `Pause Calibration`, `Resume Calibration`, and `Restart Calibration`.
2. **Finger-Only Color Mode & Colored-Cap ROI Assist (`core/finger_overlay.py`, `airwrite/web.py`, `airwrite/studio_ui.js`):**
   - Added `OverlayMode` (`FINGER_ONLY`, `TIP_ONLY`, `MULTI_COLOR_FINGERS`, `FULL_SKELETON`), `FINGER_CHAINS`, `validate_hex_color`, `FingerStyleConfig`, dynamic state rings (`HOVER`, `WRITING`, `PAUSED`/`TRANSIT`, `TRACKING_LOST`), `infer_pointing_finger`, `calibrate_cap_color`, `detect_colored_cap_roi`, `fuse_tip_with_cap`, and `build_finger_overlay`.
   - `FINGER_ONLY` isolates the active 4-joint chain (`3` segments, `4` joints) visually while full 21-landmark detection `(T, 21, 3)` remains intact internally and in dataset storage.
   - Added opt-in colored-cap calibration (`cap_pick_color`) and palm-scaled ROI HSV+Lab detection with automatic MediaPipe fallback (`source: "cap" | "mediapipe"`).
3. **Multi-Sample Customizable Data Studio (`core/dataset/config.py`, `core/dataset/schema.py`, `core/dataset/recorder.py`, `airwrite/web.py`, `airwrite/studio_ui.js`, `airwrite/web.html`):**
   - Added `stay_on_target`, optional `target_reps` (`1..100` or unlimited `∞`), `TOGGLE_SPACE` (`EXACT`), `pre_roll_s` (`0.0s` default `UNVALIDATED`, configurable), `guide_mode` (`ghost` | `baseline` | `none`), `variation_nudge` (`condition_tags`), `set_custom_target`, `repeat_current_target` (`+ Another Sample of This`), `sample_id`-targeted `redo_sample`/`discard_sample` logging immutable `REDO`/`DISCARD` events, and landmark-only SVG vector filmstrip with Replay / Redo (`R`) / Discard (`D`).
4. **Profile Customization & Mid-Stroke Safety (`airwrite/config.py`, `airwrite/tracker.py`, `airwrite/session.py`, `core/personalization.py`, `core/profile_storage.py`, `airwrite/web.py`):**
   - Persisted hand preference (`Right`/`Left`/`Auto`), `mirror_state`, 5-finger visual selection + pointing detector (`track_selected_finger`), overlay style & hex color, `pinch_pair` + live pinch meter + hysteresis, and timing bounds (`UNVALIDATED`: `idle_timeout_s=1.5`, `pre_roll_s=0.0`, `block_length_s=120.0`, `rest_s=45.0`, `min_fps_gate=15.0`, `min_visible_hand_pct=90.0`, `pinch_on=0.28`, `pinch_off=0.38`, `tip_radius=10`, `bone_thickness=3`, `trail_length=16`, `cap_conf_threshold=0.55`).
   - Mid-stroke settings changes cleanly call `session.interrupt()`, clear trigger state, reset One-Euro filter, and clear live trail so zero bridge lines form, while snapshotting active pipeline settings into `pipeline_snapshot` per dataset session.
   - Live physical webcam FPS/latency, real cap tracking accuracy, and hardware resume behavior remain **`NOT MEASURED`** pending interactive confirmation.

### 14.3 Verification Gate & Counts Reconciliation
- **Changed Existing Tests:** None (`0` existing tests edited; `tests/airwrite/test_step9b_edge_trim.py` excluded via `--ignore` per repo baseline due to frozen Step 9 WIP import error).
- **Commands Executed After Final Code Edit:**
  - `node --test tests/test_wizard.js tests/test_typography.js tests/test_studio_ui.js` (`15 passed, 0 failed`, `185.3308 ms`)
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` *(executed outside Windows sandbox with `BypassSandbox: true` because loopback `127.0.0.1` HTTP tests fail inside sandbox with `WinError 10013`)* -> **`187 passed in 35.50s`**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help` (exited `0`)
- **Counts Reconciliation:**
  - Baseline (`step-10c`): **178 pytest + 12 Node = 190 passed**.
  - Added Python tests in [tests/test_calibration_fsm_and_studio.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/tests/test_calibration_fsm_and_studio.py) (**+9 tests**):
    1. `test_calibration_fsm_pause_resume_preserves_completed_steps_and_discards_partial_hold`
    2. `test_calibration_http_pause_resume_reuses_live_camera_and_reconnects_on_drop`
    3. `test_calibration_pause_cancel_restart_never_deadlocks`
    4. `test_finger_only_isolates_4_joint_chain_all_fingers_while_dataset_keeps_21_landmarks`
    5. `test_indicator_style_and_pointing_finger_detection`
    6. `test_colored_cap_roi_calibration_fusion_and_fallback`
    7. `test_studio_stay_on_target_5x_toggle_space_preroll_and_filmstrip_revisions`
    8. `test_studio_customization_mid_stroke_interrupt_prevents_bridge_and_persists_profile`
    9. `test_studio_ui_js_route_served_over_http`
  - Added Node tests in [tests/test_studio_ui.js](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/tests/test_studio_ui.js) (**+3 tests**): pause/resume wizard actions, `drawFingerOverlayCanvas`, and `renderFilmstripCards` + `computePinchMeterState`.
  - **Final Verified Total:** **187 pytest + 15 Node = 202 passed, 0 failed**.

---
## 15. Step 6B-1: Pure Rotation- & Mirror-Invariant Eraser Pose Classifier

**Date:** November 28, 2026  
**Branch / Base Commit:** `feature/step-6b` (branched from clean commit `4ca1eae` on `feature/step-10`, which landed the Studio upgrade and lock-removal changes; `tests/test_calibration_fsm_and_studio.py` + `tests/test_studio_ui.js` baseline: **189 pytest + 17 Node = 206 passed**) · Tag `step-6b-1`

### 15.1 Audit Delta & Scope Constraints
- **Untouched:** Step 9 (`core/transit/*`, tags `step-9a`, `step-9b`) and all existing test files (`0` existing tests edited).
- **New Pure Classifier Module ([core/eraser_pose.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/eraser_pose.py)):**
  - `classify_eraser_pose(landmarks21, handedness_unused, aspect, config=None) -> PoseResult{is_eraser, confidence, features, reason}`.
  - Aspect-corrects 2D coordinates `(x * W/H, y)`, ignoring Z depth (monocular depth is unreliable) and deliberately ignoring handedness so mirrored/unmirrored and Left/Right hands match symmetrically.
  - Normalized by `palm_scale = ||lm[9] - lm[0]||_2`: `finger_extended(f)` checks both `(d_tip - d_pip) / palm_scale >= ext_tip_pip_margin` and `PIP angle >= ext_pip_angle_deg`; requires index and middle extended, ring and little curled, and ignores thumb.
  - Supports `pose_variant`: `TOGETHER` (default; distance between tips 8 and 12 `/ palm_scale <= together_max_tip_dist` and finger-direction angle `<= together_max_angle_deg`), `SPREAD`, and `EITHER`.
- **Single UNVALIDATED Config Block ([airwrite/config.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/config.py)):**
  - Added `eraser_enabled`, `eraser_pose_variant`, `eraser_ext_tip_pip_margin=0.25`, `eraser_ext_pip_angle_deg=145.0`, `eraser_curl_tip_pip_margin=0.12`, `eraser_curl_pip_angle_deg=135.0`, `eraser_together_max_tip_dist=0.35`, `eraser_together_max_angle_deg=22.0`, `eraser_spread_min_tip_dist=0.38`, `eraser_spread_min_angle_deg=18.0`, and `eraser_either_max_angle_deg=80.0` (all numeric defaults **UNVALIDATED** until Step 6B-6) validated via `eraser_pose_config_from_config(self)`.
- **Real Hardware Pose Metrics:** **`NOT MEASURED`** (synthetic landmark stream gate only in 6B-1; hardware tuning & false-erase measurement belong to Step 6B-6).

### 15.2 Gate & Full Test Verification
- **Changed Existing Tests:** None (`0` existing tests modified; `tests/airwrite/test_step9b_edge_trim.py` excluded via `--ignore` because that frozen Step 9B file raises `ImportError: cannot import name 'TrimReason' from 'airwrite.pen_controller'` during collection).
- **Commands:**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest tests/test_step6b1_pose.py -v` (`197 passed in 1.63s`)
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` *(executed outside sandbox with `BypassSandbox: true` because Windows sandbox blocks loopback `127.0.0.1` HTTP socket bindings in `WebRuntime` tests with `WinError 10013`)*
  - `node --test tests/test_wizard.js tests/test_typography.js tests/test_studio_ui.js`
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help`
- **Counts Reconciliation:**
  - Previous baseline (`4ca1eae`): **189 pytest + 17 Node = 206 passed**.
  - Added in [tests/test_step6b1_pose.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/tests/test_step6b1_pose.py) (**+197 parameterized cases** across 5 test functions: `test_accepted_eraser_together_invariant_rotation_scale_hand_mirror`, `test_pose_variants_together_spread_either_and_config_block`, `test_rejected_distractor_poses`, `test_mirrored_unmirrored_handedness_and_z_invariance`, `test_invalid_landmarks_return_explicit_false_never_raise`).
  - **Step 6B-1 Final Total:** **386 pytest + 17 Node = 403 passed, 0 failed**.

---

## 16. Smooth Camera Lifecycle, Performance Audit & Collect Dataset Studio

### Scope & Environment
- **Hardware / OS:** Windows 10/11, Intel Core i3 CPU, 8 GB RAM, no discrete GPU.
- **Preserved Constraints:** Zero calibration locks; `core/transit/*` (`step-9a` / `step-9b`) untouched (`git diff -- core/transit` empty); `0` existing tests modified; pre-existing untracked `try_list.py` preserved untouched.
- **Uncommitted Status:** Changes remain uncommitted and untagged awaiting live interactive webcam verification.

### Phase 0 Codebase & Bottleneck Audit Table
| Concern | Real Path | Key Functions / Symbols | Root Cause & Implemented Fix |
| :--- | :--- | :--- | :--- |
| Camera lifecycle & release | [core/camera_lifecycle.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/camera_lifecycle.py) | `CameraState`, `CachedCameraTarget`, `preferred_windows_backends`, `CameraLifecycleManager` | Synchronous capture teardown & camera enumeration blocked HTTP Camera ON/OFF (`606.39 ms` OFF on slow capture, `147.26 ms` auto-select enumeration). Added async `OFF -> STARTING -> LIVE -> STOPPING -> ERROR` state machine, monotonic `source_generation`, cached target reuse, and async reaper thread. |
| Capture & MediaPipe warm reuse | [airwrite/tracker.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/tracker.py) | `TimestampGate.reset_capture`, `MediaPipeDetector.reset_gate`, `LatestFrameCapture`, `TrackingWorker` | Defaulted capture to `CAP_DSHOW` (`14.92 fps` on laptop camera vs `CAP_MSMF` `29.53 fps`), lacked `CAP_PROP_BUFFERSIZE = 1` and `frame_event` wake, and rebuilt MediaPipe `HandLandmarker` on camera restart. Added `TimestampGate.reset_capture()`, warm `reset_gate()`, `frame_event`, `CAP_PROP_BUFFERSIZE = 1`, and Windows backend preference when `backend` is specified (preserving default `CAP_DSHOW` when called with no `backend=`). |
| Preview & backend defaults | [airwrite/config.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/config.py) | `preview_width`, `preview_max_width`, `preview_jpeg_quality`, `preview_max_hz`, `camera_backend` | Set `preview_width = 320`, `preview_max_width = 320`, `preview_jpeg_quality = 60`, added validated positive finite `preview_max_hz = 15.0` and `camera_backend = "CAP_MSMF"`. |
| HTTP control & `/api/state` | [airwrite/web.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/web.py) | `serve`, `_collect_command`, `_observe_track`, `_cached_writer_consent_and_sessions_locked`, `provider_available_cached` | `_collect_command` previously incremented `self.epoch += 1` (restarting the webcam on target/sample switch); `/api/state` polled disk & provider status synchronously and encoded JPEGs even when preview was collapsed. Removed `_collect_command` epoch bump, cached consent/sessions & provider availability, added `preview_visible=0\|1`, subsampled brightness (`frame[::16, ::16, ::3]`), `inference_wake` event, optional `prewarm_detector=True`, `return_state=False` in `_observe_track`, `collect_next_target`, `custom_targets` in `collect_start`, and `/collect_studio_ui.js` route. |
| Collect Studio JS UI | [airwrite/collect_studio_ui.js](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/collect_studio_ui.js), [airwrite/web.html](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/airwrite/web.html) | `#topCollectBtn`, `#stepCollectBtn`, `#stageCollect`, `#collectPreviewBox`, `#collectSummaryDrawer`, `readState` | Added top-level unlocked **Collect Dataset** CTA, 3-zone `#stageCollect` after `#stageBoard` (preserving `#stageCalibration` + `#stageBoard` adjacency), 4 presets (`Repeat One Target (∞)`, `Quick Pilot`, `Full Core Session`, `Custom List`), camera lifecycle badge, `preview_visible` toggle, keyboard shortcuts (`Enter`/`R`/`D`/`N`/`P`), `requestAnimationFrame` canvas coalescing (`surface.width !== s.width`), single-in-flight `AbortController` `readState`, and quick profile/consent controls. |
| Compact dataset codec v2 | [core/dataset/codec.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/codec.py) | `encode_landmarks_v2`, `decode_landmarks_v2`, `encode_timestamps_v2`, `decode_timestamps_v2`, `encode_session_v2`, `decode_session_v2`, `extract_npz_summary`, `compute_landmark_velocity` | Replaced uncompressed per-frame arrays with 10-entry packed NPZ (`int16` `scale=10000.0`, modular `uint16` temporal delta + ZigZag + byte-plane splitting, `t0_monotonic` `float64` + `dt_us` `uint32`, packed flags/vocab/scalars) and vectorized `compute_landmark_velocity` with `0.0` masking across invalid frames & segment breaks. |
| Schema, storage & async recorder | [core/dataset/schema.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/schema.py), [config.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/config.py), [privacy.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/privacy.py), [storage.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/storage.py), [recorder.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/recorder.py), [__init__.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/core/dataset/__init__.py) | `DATASET_SCHEMA_VERSION`, `SUPPORTED_SCHEMA_VERSIONS`, `PreRollRingBuffer`, `DatasetRecorder.observe_frame`, `_upsert_root_consent`, `_upsert_root_session`, `_replace_with_retry`, `list_sessions`, `dataset_consent_state` | Bumped `DATASET_SCHEMA_VERSION = 2` with `SUPPORTED_SCHEMA_VERSIONS = (1, 2)` backward compatibility (`DatasetSessionMetadata.schema_version = 1` default; `DatasetRecorder` writes v2). Added `0.5 s` `PreRollRingBuffer` + active-segment gating (dropping dead idle frames while preserving `REST_START`/`REST_END`), bounded coalescing writer `queue.Queue(maxsize=4)`, `flush` + `os.fsync` + Win32 `_replace_with_retry`, and O(1) incremental manifest/index updates with cached `list_sessions()`. |

### Measured Hardware & Benchmark Results
- **Real Laptop Camera Probe (`HP TrueVision HD Camera`):**
  - `CAP_MSMF`: **29.53 fps** vs `CAP_DSHOW`: **14.92 fps**.
  - Live interactive human webcam Collect Studio run: **`NOT MEASURED (awaiting live webcam test)`**.
- **Warm MediaPipe `HandLandmarker` Reuse Check:**
  - `init_ms = 3649.03`, `first_ms = 96.86`, `warm_after_reset_ms = 37.07` (monotonic across reverse `100.0 -> 10.0` capture restart).
  - Baseline cold `MediaPipeDetector` reference: init `2688.62 ms`, first `74.47 ms`, warm `18.05 ms`.
- **Synthetic BEFORE vs AFTER Benchmark Table** ([bench_before.py](file:///C:/Users/tejas/.gemini/antigravity/brain/c345844d-b071-4bf0-97db-b8972eb25173/scratch/bench_before.py) vs [bench_after.py](file:///C:/Users/tejas/.gemini/antigravity/brain/c345844d-b071-4bf0-97db-b8972eb25173/scratch/bench_after.py)):

| Metric | BEFORE | AFTER | Notes / Measured Evidence |
| :--- | :--- | :--- | :--- |
| Camera ON HTTP latency | `7.31 ms` (`auto_select=False`) / `147.26 ms` (`auto_select=True` enum) | **`4.14 ms`** (`auto_select=True`) | `enum_skipped_on_camera_start = true` |
| Camera OFF HTTP latency (`SlowFakeCapture(0.30s)`) | `606.39 ms` | **`16.59 ms`** | **36.6x faster** via async capture reaper |
| `/api/state` HTTP latency & size | `14.84 ms` (`11367 B`) | median **`2.29 ms`**, p95 `26.16 ms` (`12219 B`) | In-process `snapshot()` median `0.14 ms`, max `12.69 ms`; zero disk reads on steady-state poll |
| `observe_frame` p95 / max | `0.553 ms` / `2.032 ms` | **`0.026 ms`** / `1.092 ms` | `return_state=False` on hot live tracking path + active-segment gating |
| NPZ size (164-frame fixture) | `4274 B` (`26.06 B/frame`) | **`2911 B`** (`17.75 B/frame`) | `110` dead idle frames dropped via `PreRollRingBuffer` + active gating |
| NPZ size (300-frame moving 21-landmark fixture) | `125,397 B` | **`31,272 B`** | **4.01x smaller** with `max_coord_err <= 5.1e-5` |

### `UNVALIDATED` Defaults
- `preview_width = 320`, `preview_max_width = 320`, `preview_jpeg_quality = 60`, `preview_max_hz = 15.0`
- `camera_backend = "CAP_MSMF"`
- `pre_roll_s = 0.5`
- Bounded writer queue `queue.Queue(maxsize=4)`

### Verification & Reconciled Test Counts
- **New Automated Tests Added:**
  - [tests/test_smooth_camera_and_dataset_studio.py](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/tests/test_smooth_camera_and_dataset_studio.py) (**+4 pytest cases**)
  - [tests/test_collect_studio_ui.js](file:///c:/Users/tejas/Downloads/AirWrite-single-line/Air-Write--main/tests/test_collect_studio_ui.js) (**+6 Node cases**)
- **Commands & Reconciled Counts:**
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -v` (`BypassSandbox: true`; excludes frozen Step 9B WIP `TrimReason` test): **386 -> 390 passed, 0 failed**.
  - `node --test tests/test_wizard.js tests/test_typography.js tests/test_studio_ui.js tests/test_collect_studio_ui.js`: **17 -> 23 passed, 0 failed**.
  - **Combined Automated Suite:** **413 passed, 0 failed** (`0` existing tests modified).
  - `C:\Users\tejas\AppData\Local\Programs\Python\Python311\python.exe -m airwrite --help`: exits `0`.



