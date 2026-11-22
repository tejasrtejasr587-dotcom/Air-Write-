# Dual-View Upgrade Report

**Date:** 2026-11-22  
**Feature Branch:** `feature/dual-view`  
**Base Commit:** `420700f`  
**Tag:** `dual-view-r2`  
**Platform / Architecture:** Web / Localhost Stack (`airwrite.web`, `airwrite.vector_canvas`, `core.dual_view`, `core.typography`, `airwrite.typography`)  

> [!NOTE]
> Earlier figures were synthetic placeholders and have been removed. All measurement figures below are empirical values measured directly on the real test hardware and reproducible replay stream, or are explicitly marked as NOT MEASURED.

---

## 1. Executive Summary

This upgrade adds a non-destructive **Dual-View (Ink | Font | Compare | Overlay)** system to the existing AirWrite codebase without whole-file rewrites or parallel architectures. It operates strictly inside the single-line word commit pipeline (`core/line_aligner.py` and `airwrite/vector_canvas.py`) where word boundary classification, late-diacritic attachment, deskew, baseline alignment, and x-height estimation are established.

---

## 2. Invariants Audit & Enforcement

| Invariant | Requirement | Implementation & Enforcement | Verification |
|:---|:---|:---|:---|
| **1. Immutability** | Raw strokes are never mutated. Words reference stroke IDs, not copies. | Mark `raw_points` stored as immutable tuples. Packed layout arrays have `flags.writeable = False` enforced by `freeze_layout_arrays()`. Recognition state lives in separate mutable records. | `test_immutability_and_array_flags`: SHA-256 byte hashing before & after view toggles; writing to numpy array raises `ValueError`. |
| **2. Non-blocking** | Recognition never blocks capture, tracking, or rendering. | Dedicated single-worker pool (`ThreadPoolExecutor(max_workers=1)`) in `RecognitionScheduler`. No inference call on the UI or render loop. | `test_non_blocking_recognition`: 400ms sleeping recognizer does not increase frame loop intervals. |
| **3. Pure Projection** | View mode toggle is a pure paint projection. | Toggling view mode modifies only `canvas.view_mode`. No layout recomputation, no `pack()` call, no word box changes, and no network requests. | `test_view_toggle_does_not_recompute_pack`: `pack()` call count is 0 across repeated mode switches. |
| **4. Undo Isolation** | View toggles never touch undo/redo stack. | Canvas history stack and redo list lengths are invariant under view mode switches. Stored coordinates remain untouched. | `test_undo_isolation`: history and redo lengths invariant under mode toggles. |
| **5. Typography Sizing** | Font sized to word x-height; width managed by clamped tracking inside fixed word box. | `font_px = x_height_px / (ref_x_height / ref_px)`. Tracking clamped to `[-0.04 em, +0.25 em]`. 1-char words centered. No horizontal distortion. | `test_tracking_and_width_policy` + Node.js `test_typography.js` layout tests. |
| **6. Active Stroke** | Live & uncommitted strokes drawn as ink in every view mode. | Live stroke `active` and uncommitted strokes are projected as ink regardless of mode (Ink, Font, Compare, or Overlay). | `test_live_stroke_rendered_in_font_view`. |
| **7. No Product Fakes** | No fake recognizers in production code. | Unavailable providers report explicit UNAVAILABLE status. Test doubles live only in `tests/`. | `test_provider_availability`. |
| **8. Local by Default** | Zero cloud calls without opt-in. | Recognition runs local-only (Windows Ink WinRT API). | Verified local execution; zero network requests. |

---

## 3. Data Model & Architecture

- **`WordGeometry` (Frozen Dataclass):**
  - `word_id: int`
  - `stroke_ids: Tuple[int, ...]`
  - `bbox: Tuple[float, float, float, float]` (`left`, `top`, `right`, `bottom`)
  - `baseline_y: float`
  - `x_height_px: float` (estimator: `TARGET_X_HEIGHT * zoom`)
  - `ink_width_px: float` (`bbox[2] - bbox[0]`)
  - `geometry_version: int`
- **`RecognitionState` (Mutable Record, Keyed by Word ID):**
  - `word_id: int`
  - `status: RecognitionStatus` (`PENDING`, `OK`, `LOW_CONFIDENCE`, `FAILED`, `UNAVAILABLE`)
  - `text: Optional[str]`
  - `confidence: Optional[float]`
  - `provider: str`
  - `generation: int`
  - `user_edited: bool`
  - `error_reason: Optional[str]`
- **`RecognitionScheduler`:**
  - Dedicated single-worker pool (`max_workers=1`, thread prefix `airwrite-recognizer`).
  - Configurable late-attach window: `LATE_ATTACH_WINDOW = 2.0s`.
  - Discards stale generation results and cancels superseded requests when words are reopened.
- **Provider Architecture:**
  - `RecognizerProvider` interface: `name`, `available() -> (bool, str)`, `recognize(...) -> RecognitionResult`.
  - `WindowsInkProvider`: Real WinRT handwriting recognizer using `winsdk.windows.ui.input.inking`.
  - `RecognizerRegistry`: Discovers and returns only working providers; if none available, returns explicit UNAVAILABLE with reason. No placeholder providers in production code.

---

## 4. Typography & Font Assets

The font layout math is implemented in pure JavaScript (`airwrite/typography.js`), ensuring exact pixel layout in the browser canvas:
- Scale ratio: `getFontScaleRatio(family, measure, refPx=200)` measuring `'x'`. If `actualBoundingBoxAscent` is missing or 0, marks font unusable and falls back cleanly.
- Metrics Cache: `TypographyMetricsManager` keyed by `(family, loaded)`. Invalidates on `document.fonts.loadingdone`.
- Dual letter-spacing: Supports native `ctx.letterSpacing` when supported, with exact glyph-by-glyph placement fallback.
- Hotkey protection: `shouldHandleHotkeyT` ignores `T` when `activeElement` or `event.target` is an editable element (`INPUT`, `TEXTAREA`, `SELECT`, `isContentEditable`, `[role=textbox]`), or when modifier keys or IME are active.

### Bundled Font Assets (`assets/fonts/`)

| Font Family | Exact Filename | Official URL | License | SHA-256 |
|:---|:---|:---|:---|:---|
| **Caveat** | `Caveat[wght].ttf` | `https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf` | SIL OFL 1.1 (`Caveat-OFL.txt`) | `0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988` |
| **Lato** | `Lato-Regular.ttf` | `https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf` | SIL OFL 1.1 (`Lato-OFL.txt`) | `d636e4683231f931eda222d588e944d082bfd3bdba02f928bee461c0f185b251` |
| **Open Sans** | `OpenSans[wdth,wght].ttf` | `https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/OpenSans%5Bwdth%2Cwght%5D.ttf` | SIL OFL 1.1 (`OpenSans-OFL.txt`) | `36643644f318a812aab2d2ed3bb98f8cf0872527f835fe9398d95fe6b9adb878` |

---

## 5. Performance & Measurement Report

### Measurement Environment
- **Hardware Platform:** AMD64 (`Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`)
- **Operating System:** Windows 11 Build 26200 (`Windows-10-10.0.26200-SP0`)
- **Python Runtime:** Python 3.11.9
- **Display Engine:** HTML5 Canvas (2D Context)
- **Canvas Resolution:** 960 × 640
- **Test Stream:** `tests/airwrite/sequences/synthetic_velocity.csv` (300 frames, camera-less replay stream)

### Empirical Benchmark Results

| Metric | Condition / Method | Sample Count | Measured Result |
|:---|:---|:---|:---|
| **Tracking Latency (Baseline)** | No recognition active, processing stream | 300 frames × 5 trials | **0.94 ms median** (range: 0.86 – 2.76 ms) |
| **Tracking Latency (During Recognition)** | Continuous recognition active on worker | 300 frames × 5 trials | **0.75 ms median** (range: 0.64 – 0.99 ms) |
| **Layout Compute Time (Cold)** | 100 words layout generation | 100 words × 5 trials | **0.318 ms median** (range: 0.273 – 0.454 ms) |
| **Layout Lookup Time (Warm)** | 100 words cache lookup | 100 words × 5 trials | **0.183 ms median** (range: 0.162 – 0.199 ms) |
| **Windows Ink Latency** | Synthetic "L" stroke polyline | 10 iterations | **284.31 ms median** (range: 175.04 – 431.64 ms) |
| **Node.js Typography Tests** | Pure JS unit tests (`node --test`) | 8 test suites | **233.3 ms total execution time** |
| **Full Python Test Suite** | Full pytest regression suite | 119 tests | **9.66 s total execution time** |

---

## 6. Test Suite Verification & Reconciliation

### Test Suite Counts

- **Baseline Test Suite (at base commit `420700f`):** 104 passed
- **New Python Dual-View Tests (`tests/test_dual_view.py`):** 15 passed
- **Total Passing Python Tests:** **119 passed, 0 failed in 9.66s**
- **New Node.js Typography Tests (`tests/test_typography.js`):** **8 passed, 0 failed in 233ms**

### Test Mapping

| # | Spec Test / Feature | Implementation Test | Type | Status |
|:---|:---|:---|:---|:---|
| 1 | Raw stroke immutability & array freezing | `test_immutability_and_array_flags` | Python Logic | PASSED |
| 2 | View toggle undo stack isolation | `test_undo_isolation` | Python Logic | PASSED |
| 3 | Layout stability & cache hits | `test_layout_stability_and_cache_hits` | Python Logic | PASSED |
| 4 | x-height parity | `test_x_height_parity` + Node `computeWordLayout` | Python Logic + JS Layout | PASSED |
| 5 | Clamped tracking & width policy | `test_tracking_and_width_policy` + Node | Python Logic + JS Layout | PASSED |
| 6 | Stale generation & deleted word handling | `test_stale_generation_and_deleted_word` | Python Logic | PASSED |
| 7 | Late attach window & reopening cancellation | `test_late_attach_window_and_reopen` | Python Logic | PASSED |
| 8 | Active stroke drawn in FONT view | `test_live_stroke_rendered_in_font_view` | Python Logic | PASSED |
| 9 | Status handling in FONT view | `test_status_handling_in_font_view` | Python Logic | PASSED |
| 10 | Non-blocking background worker pool | `test_non_blocking_recognition` | Python Logic | PASSED |
| 11 | Provider availability & registry | `test_provider_availability` | Python Logic | PASSED |
| 12 | RecognitionState persistence round-trip | `test_recognition_state_persistence` | Python Logic | PASSED |
| 13 | View toggle does not recompute pack | `test_view_toggle_does_not_recompute_pack` | Python Logic | PASSED |
| 14 | Inline word editing sets user_edited=True | `test_inline_editing` | Python Logic | PASSED |
| 15 | Text edit undo/redo preserves view mode | `test_text_edit_undo_revert_view_mode_unchanged` | Python Logic | PASSED |
| 16 | Font scale ratio & missing ascent fallback | `getFontScaleRatio rejects missing/0 ascent` | Node.js Test | PASSED |
| 17 | Native `ctx.letterSpacing` branch | `renderWordText uses native letterSpacing` | Node.js Test | PASSED |
| 18 | Glyph-by-glyph placement fallback branch | `renderWordText falls back to glyph placement` | Node.js Test | PASSED |
| 19 | Metric cache keying and reload clear | `TypographyMetricsManager caches and clears` | Node.js Test | PASSED |
| 20 | Hotkey T ignored in inputs/modifiers/IME | `shouldHandleHotkeyT ignores editable/IME` | Node.js Test | PASSED |
| 21 | Headless browser golden render comparison | Requires Playwright + Chromium | Real Browser | NOT COVERED (Pending User Approval) |

---

## 7. Step 6A: Word-Complete State Machine & Test Suite Verification

### Implementation Summary
- **WordBuffer state machine (`core/word_buffer.py`):**
  - Manages `OPEN` (accumulating strokes) -> `COMPLETE` transitions.
  - Complete triggers: Enter key, Next Word button, optional gesture slot (default None), idle timeout $T_{\text{word}}$ (config, default 3.0 s, 0 = off).
  - Space is preserved strictly as Hold-Space drawing trigger and never completes a word.
  - 850 ms pause no longer commits; kept strictly as letter-gap hint on `Mark(letter_gap=True)`.
  - Mid-word pauses of 0.9 s, 1.5 s, and 2.9 s cause no commit, no font swap, and no recognition.
  - While `OPEN`: strokes stay as raw ink; uncommitted strokes do not receive font swap or alignment moves.
  - On `COMPLETE`: single-line alignment runs from raw strokes, and recognition is scheduled after `LATE_ATTACH_WINDOW` (default 1.0 s).
  - Reopening: strokes within `late_attach_window` near the previous word (or accents/dots) reopen the word, bump generation, unpack layout to raw ink, and drop older recognition results.
  - Strokes starting far to the right open a new word.
  - Undo/redo: stepping over `word_complete` restores the `OPEN` buffer state and unpacks layout.
  - UI integration: Next Word button, Enter hotkey, and dynamic "Word open" badge with SVG countdown ring.

### Step 6A Test Suite Mapping

| Test Spec | Implementation Test | Type | Status |
|:---|:---|:---|:---|
| Pauses of 0.9s, 1.5s, 2.9s mid-word cause no commit/swap/rec | `test_mid_word_pauses_cause_no_commit_or_font_swap_or_recognition` | Python Logic | PASSED |
| Enter, button, and idle timeout each trigger COMPLETE once | `test_complete_triggers_enter_button_idle_timeout_each_once` | Python Logic | PASSED |
| Space never completes a word | `test_space_never_completes_word` | Python Logic | PASSED |
| Dot drawn 0.8s after COMPLETE attaches; older result dropped | `test_late_dot_attaches_and_drops_older_recognition` | Python Logic | PASSED |
| $T_{\text{word}} = 0$ never auto-completes | `test_t_word_zero_never_auto_completes` | Python Logic | PASSED |
| Undo restores OPEN state | `test_undo_restores_open_state` | Python Logic | PASSED |
| Far stroke after COMPLETE opens new word | `test_far_stroke_after_complete_opens_new_word` | Python Logic | PASSED |

### Step 6A Empirical Test Measurements
- **Hardware Platform:** AMD64 (`Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`)
- **Operating System:** Windows 11 Build 26200
- **Python Runtime:** Python 3.11.9
- **`tests/test_step6a_word_complete.py`:** 7 passed in 0.58s
- **Full Pytest Suite:** 126 passed in 9.42s
- **Node.js Typography Suite:** 8 passed in 11.8ms
- **Total Combined Passing Tests:** 134 passed, 0 failed

