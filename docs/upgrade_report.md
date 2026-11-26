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
