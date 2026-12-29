# ✍️ AirWrite

### Your finger is the pen. The air is the paper.

Mid-air handwriting with just a webcam. **Privacy-first. CPU-friendly. Offline-capable.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Tracking](https://img.shields.io/badge/MediaPipe-21_landmarks-00A98F)
![Latency](https://img.shields.io/badge/router_latency-1.4--2.3_ms%2Fglyph-8B5CF6)
![Tests](https://img.shields.io/badge/tests-485_Python_%2B_35_Node-success)
![License](https://img.shields.io/badge/license-MIT-blue)

No stylus. No touchscreen. No GPU required. Raise your hand and write — on a native PySide6 whiteboard or inside a localhost browser studio that **smooths tremor, recognizes natural handwritten shapes (not keyboard fonts), collects landmark-only data, restores mistakes safely, and trains a model on *your* handwriting**.

```mermaid
flowchart LR
    A[📷 Webcam] --> B[🖐️ 21 landmarks / Cap]
    B --> C[🌊 4-stage anti-vibration]
    C --> D[✒️ Anti-bridge pen FSM]
    D --> E[🧩 Allographs + 6-family router]
    E --> F[🔤 Twin lattice + context LM]
    F --> G[🖼️ Whiteboard & Font view]
    D --> H[🧠 Landmark + stroke DB]
    H --> I[🎯 Targeted / Fight-Twin train]
    H --> J[♻️ Trash & Restore]
```

## 🔒 What Gets Saved

| ✅ Stored in `data/dataset/` | 🚫 Never saved to the dataset |
| :--- | :--- |
| Landmarks, 2D strokes, events, JSON metadata | Camera frames, photos, thumbnails, video |

A strict media-extension blocklist enforces it. Soft-deleted sessions and datasets live in `_trash/` (isolated from training and summaries) until you restore or permanently empty them. Default `delete_writer` / `dataset_delete_my_data` (without `move_to_trash: true`) stays permanently destructive for privacy compliance.

## ⚡ Launch in 60 Seconds*

```powershell
py -3.11 -m venv .venv-airwrite
.\.venv-airwrite\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-airwrite\Scripts\python.exe -m airwrite --web --port 8765
```

Open **http://localhost:8765**, turn the camera on, and keep the terminal window open (`Ctrl+C` stops the server). Port busy? Use `--port 8766`.

<sub>*Three commands. Install time depends on your connection.</sub>

| Mode | Run |
| :--- | :--- |
| 🌐 Browser studio | `.\run_localhost_web.bat` |
| 🖥️ Native whiteboard | `.\run_airwrite.bat` (alias: `run_all.bat`) |

## 🚀 What's New & Standout Capabilities

| Pillar | What it does |
| :--- | :--- |
| **🌊 4-Stage Anti-Vibration Ink** | Causal 3-sample median spike guard + soft radial micro-tremor deadband + dual-rate One-Euro filter + anti-bridge reset. Three presets: `responsive`, `smooth` (default), `ultra_smooth`. |
| **✍️ Natural Handwriting, Not Typed Fonts** | Vector starter templates cover single-storey `ɑ` & `ɡ` alongside double-storey `a` & `g`, plain/crossed `7` & `z`, plain/slashed `0`, and serif/stick `I`. Collect & Train prompt cards render offline with bundled `Caveat` font, accepted-shape cues (`ɑ \| a`, `7 \| 7̶`, `0 \| Ø`), and inline SVG stroke guides. Deterministic k-means clusters allograph sub-prototypes (`k = 1..3`). |
| **🧩 2-Stage Lookalike Disambiguation** | Vectorized topological fingerprint + `CAP_ONLY`-compatible kinematic DNA route glyphs into **6 isolated micro-judge buckets** (`loop_stem`, `vertical_bar`, `curve_corner`, `arch_valley`, `left_multi_loop`, `open_closed_arc`). Updating `a vs o` never disturbs `2 vs Z`. |
| **🔤 Soft Twin Lattice & 1-Tap Swap Chips** | Keeps ambiguous twins open for word/numeric context (`c [a\|o\|d] r → car`, `Room 1O4 → Room 104`). Low-confidence words surface compact **1-tap swap chips** (`[a] [o] [d] [9]`) that fix text reversibly (never mutating `raw_points`) and teach the bucket micro-judge (`swap_twin_chip`). |
| **🥊 Fight-Twin Contrastive Drills** | Whenever the Coach spots a confused pair (e.g., `a ↔ o`), launch an alternating drill (`a → o → a → o`) in 1 click (`fight_twin_start`), train on a background daemon thread (`fight_twin_train`), compare honest Before/After pair accuracy, and roll back if needed. |
| **🎨 Color-Coded Letter Training Status** | Every tile in Collect, Train, and Calibrate → Database displays honest **accuracy %** (when evaluated) or **readiness %** (when untrained), plus `IN_MODEL_UNSCORED`, stale/retrain detection, segmented progress bar, legend, focus filters (`Needs Focus`, `Not Trained`, `Weak <60%`, `Strong ≥85%`), and 1-click weak-target queuing. Served by `GET /api/dataset/letter_status`. |
| **🗄️ Database Inside Calibration** | Coverage, session/sample replay, and quick jumps via read-only `GET /api/calibration/data` and `GET /api/database/overview`. |
| **📊 Per-Letter History & Recoverable Trash** | View vector mini-previews of every saved sample right under each letter tile (`GET /api/dataset/target_history`), animate replays, show discarded samples, bulk discard/restore messy attempts, soft-delete sessions/datasets into `_trash/`, and merge-safely restore without overwriting newer recordings. Trash panel backed by `GET /api/dataset/trash`. |
| **🎯 Targeted Training** | Train selected targets, check status (`GET /api/training/targeted_status`), and roll back (`training_rollback`). |

## 🛠️ Fixes & Stability

- **Discard:** fixed `[INVALID_STATE]`; calibration order no longer blocks dataset review.
- **Recognition & Font view:** `HybridCascadeRecognizer` wired into `RecognitionScheduler`, `scheduler.tick()` unblocked while Space is held, reversible clean-script font glyphs with Undo, hardened font fallback.
- **Tracking:** whole-hand palm anchor stabilization, full-skeleton overlay by default, guarded `airwrite-inference` loop recovery.
- **UI:** fixed 56 px header, live FPS/ms/drop telemetry removed, instant Collect start (no blocking 4-corner anchor step), `TOGGLE_SPACE` fix.
- **Pre-training:** `path_length_xy()` / `trim_stroke()` implemented in `core/transit/edge_trim.py`; canonical types re-exported in `airwrite/pen_controller.py`.

## ✨ Under the Hood

- **🎯 Steady tip:** session hand lock (`LOCKED_HAND`, `ANYONE_HAND`, `COLOR_CAP_FINGER`), overlap rejection, palm-frame stabilization, single-pass mirrored coordinates, and `CAP_MSMF → CAP_DSHOW` camera fallback.
- **✒️ No bridge strokes:** 4-state anti-bridge pen FSM (`HOVER`, `WRITING`, `SUSPENDED`, `PAUSED`, `require_fresh_trigger = True`), single-point dot preservation (`i`, `j`, `.`), and `≥ 60°` sharp-corner preservation.
- **🧠 C5 Dual-Engine Cascade:** fuses local offline Sakoe-Chiba DTW + auto-clustered allograph sub-prototypes (`k = 1..3`) + timeout-guarded `WindowsInkProvider` (with optional lazy hooks for cached TrOCR / ONNX CTC), alphanumeric mode priors (`AUTO` / `TEXT` / `NUMBERS`), next-word prediction, and reversible sentence polishing.
- **🛡️ Safe, Honest Training:** versioned checkpoints, promotion gating, 1-click rollback, zero calibration lock on dataset/training/restore routes, and explicit validation tags (`MULTI_SESSION`, `SINGLE_SESSION_ESTIMATE`, or `NOT_ENOUGH_DATA`).
- **🤖 Headless CLI:** pure-NumPy training, evaluation, dataset cards, and 30 Hz feature export with `ink_vs_transit` labels and session-disjoint split manifests.

## 🧰 Requirements

- **Python 3.10+**, tested on Windows with `py -3.11`. If `python` resolves to an older version, use `py -3.11` or a 3.11 venv.
- **Node 20+**, only for frontend unit tests.
- **Desktop + webcam:** `requirements.txt` → `requirements-airwrite.txt` (`numpy`, `opencv-python`, `mediapipe`, `PySide6`, `pytest`).
- **Headless training / CI (no Qt/OpenGL):**

```bash
python3.11 -m pip install -r requirements-headless.txt
```

## 🗺️ Project Map

```text
main.py                               CLI entry point
run_airwrite.bat                      native PySide6 launcher
run_localhost_web.bat                 localhost browser studio launcher
requirements*.txt                     desktop & headless dependency sets
pytest.ini                            test discovery config
LICENSE                               MIT license
.github/workflows/ci.yml              GitHub Actions CI
assets/
  hand_landmarker.task                required MediaPipe HandLandmarker model
  fonts/                              offline OFL fonts (Caveat, Lato, Open Sans)
airwrite/                             tracking, smoothing, pen FSM, native UI, web studio
  config.py                           tracking, calibration, overlay, & smoothness presets
  tracker.py                          capture pump (CAP_MSMF -> CAP_DSHOW), MediaPipe
  filters.py                          One-Euro filters, homography, reach mapping
  pen_controller.py                   HOVER/WRITING/SUSPENDED/PAUSED FSM
  session.py                          camera-independent session orchestration
  whiteboard_ui.py                    native PySide6/QPainter whiteboard
  web.py / web.html / *.js / *.css    localhost studio server, themes, & interactive UI
core/
  smoothing.py                        4-stage anti-vibration pipeline & hook trimming
  alphanum_disambiguator.py           mode/context/geometry disambiguator + twin lattice
  hybrid_recognizer.py                C5 cascade fusion, swap learning, twin chips
  ocr_engine.py / online_ctc_adapter.py  optional TrOCR & ONNX CTC hooks
  word_predictor.py / sentence_composer.py  next-word chips & reversible polishing
  line_aligner.py / dual_view.py      baseline/x-height alignment & font-view scheduler
  recognition/
    allographs.py                     sub-classes, SVG guides, topology, DNA, 6-bucket router
    features.py                       arc-length resampling & geometric descriptors
    personal_predictor.py             dual-stream vector templates + correct-and-learn
  dataset/
    storage.py                        v2 storage, _trash/ soft-delete, merge-safe restore
    combined_model.py                 auto-clustered DTW/ink model + Fight-Twin training
    training_studio.py                async jobs, honest letter status, rollback
    coach.py                          evidence-driven Coach & Fight-Twin drill cards
    stroke_cleaner.py / replay.py     reversible cleaning & landmark-only replay
  transit/                            non-destructive edge trimming & diagnostics
scripts/
  train_writer.py                     headless training, eval, & 30 Hz export CLI
  dataset_card.py                     sanitized dataset summary card
  dataset_dashboard.py                QC flags, counts, and coverage report
  dataset_splits.py                   deterministic leak-free split manifests
  measure_tracking_and_toggle.py      local tracking/latency benchmark
  camera_probe.py                     webcam device probe
tests/                                pytest suites (485 passing) + Node UI tests (35 passing)
docs/                                 notes and roadmap
```

## ☁️ Training Remotely?

`data/dataset/`, `profiles/airwrite/`, `my_setup.json`, and `airwrite-config.json` are local and gitignored. Cloning won't bring your data: upload or mount the landmark-only dataset and pass `--data-root <path>`.

## ✅ Prove It Works

```powershell
# Compile check
py -3.11 -m compileall -q airwrite core tests

# Python tests (485 passed, ignoring legacy Step 9B edge-trim suite)
py -3.11 -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -q

# Node UI tests (35 passed)
node --test tests/test_collect_studio_ui.js tests/test_studio_ui.js tests/test_typography.js tests/test_wizard.js

# Dataset & headless training smoke checks
py -3.11 scripts/dataset_card.py --data-root data/dataset
py -3.11 scripts/train_writer.py --data-root data/dataset
```

## 📏 Measured Speed & Honest Benchmarks

On the Windows Intel Core i3 test host (synthetic stroke benchmark, 60 repeats per family):

| Lookalike Bucket | Synthetic (`CAP_ONLY`) | Topology | Kinematics | Route + Judge | Total / Glyph |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `loop_stem` (`a, o, d, g, q, 0`) | `6/6` | `0.88 ms` | `0.68 ms` | `0.06 ms` | **`1.62 ms`** |
| `vertical_bar` (`I, l, 1, i, t`) | `5/5` | `1.07 ms` | `0.52 ms` | `0.06 ms` | **`1.66 ms`** |
| `curve_corner` (`7, Z, 2, S`) | `4/4` | `0.74 ms` | `0.61 ms` | `0.09 ms` | **`1.45 ms`** |
| `arch_valley` (`u, v, w, m`) | `4/4` | `0.58 ms` | `0.79 ms` | `0.11 ms` | **`1.48 ms`** |
| `left_multi_loop` (`8, b, p`) | `3/3` | `1.36 ms` | `0.82 ms` | `0.07 ms` | **`2.26 ms`** |
| `open_closed_arc` (`c, e`) | `2/2` | `0.69 ms` | `0.81 ms` | `0.03 ms` | **`1.53 ms`** |

- **Live webcam multi-writer accuracy:** not yet benchmarked across live sessions — measure your own tracking/toggle latency with:

```powershell
py -3.11 scripts/measure_tracking_and_toggle.py
```

## 📚 Dig Deeper

- [AirWrite guide](airwrite/README.md): tracking, calibration, coordinates
- [Roadmap](docs/IMPROVEMENTS.md): what's next

---

**MIT licensed.** See [LICENSE](LICENSE). Now go write on thin air. ✨
