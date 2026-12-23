# AirWrite

Privacy-first, CPU-friendly mid-air handwriting with MediaPipe 21-landmark hand
tracking, a native PySide6/QPainter whiteboard, and a localhost browser studio
for writing, dataset collection, quality control, and dual-stream model training.

## Requirements & Setup

- **Python:** `Python 3.10+` (tested on Windows with `py -3.11`; on machines where
  generic `python` points to Python 3.8, invoke `py -3.11` or activate a 3.11 venv).
- **Node.js:** `Node 20+` is used only for running frontend JavaScript unit tests
  (`tests/test_*.js`); runtime apps serve static assets directly from Python.
- **Desktop + webcam runtime:** `requirements.txt` delegates to
  `requirements-airwrite.txt` (`numpy`, `opencv-python`, `mediapipe`, `PySide6`, `pytest`).
- **Headless ML / dataset training & CI (zero Qt/OpenGL):** `requirements-headless.txt`
  (`numpy`, `pytest`).

```powershell
py -3.11 -m venv .venv-airwrite
.\.venv-airwrite\Scripts\python.exe -m pip install -r requirements.txt
```

For a headless training worker without Qt/OpenGL libraries:

```bash
python3.11 -m pip install -r requirements-headless.txt
```

## Quick Start

- **Localhost browser studio (`http://localhost:8765`):**
  ```powershell
  .\run_localhost_web.bat
  # or directly:
  py -3.11 -m airwrite --web --port 8765
  ```
  Start the camera from the browser page and keep the server terminal open. Pass
  `--port 8766` to run on another port.
- **Native PySide6 whiteboard:**
  ```powershell
  .\run_airwrite.bat
  ```
  `run_all.bat` is a compatibility alias for the native launcher.

## Features

- Single mirrored-capture coordinate convention, session hand lock (`LOCKED_HAND`,
  `ANYONE_HAND`, `COLOR_CAP_FINGER`), overlap rejection, and rigid palm-frame tip stabilization.
- One-Euro filtering, optional calibration (reach box / homography + jitter RMS),
  and anti-bridge fresh-trigger recovery (`space`, `toggle_space`, `pinch`).
- Browser Collect Data & Train My Model studios storing **only** landmarks, 2D strokes,
  events, and metadata under `data/dataset/` (strict media-extension blocklist — zero
  camera frames, photos, or video saved).
- Dual-stream pure-NumPy predictor (`core/dataset/combined_model.py`): 7D hand-movement
  kinematics (Sakoe-Chiba banded DTW) fused with 80-D 2D whiteboard ink geometry,
  versioned checkpoints, promotion gate, rollback, and leak-free session/writer splits.
- Headless CLI (`scripts/train_writer.py`) for training, evaluation, and fixed-rate 30 Hz
  feature export (with `ink_vs_transit` labels and session-disjoint split manifests).

## Project Layout

```text
main.py                        CLI entry point
run_airwrite.bat               native PySide6 launcher
run_localhost_web.bat          localhost browser studio launcher
requirements.txt               delegates to requirements-airwrite.txt
requirements-airwrite.txt      desktop + webcam runtime dependencies
requirements-headless.txt      pure-NumPy headless training/QC/test dependencies
pytest.ini                     test discovery config
LICENSE                        MIT license
.github/workflows/ci.yml       GitHub Actions CI (AST, pytest, Node tests, CLI smoke)
assets/hand_landmarker.task    required MediaPipe HandLandmarker model
airwrite/                      tracking, filters, pen state machine, native UI, web studio
  main.py                      CLI entry point
  config.py                    tracking, calibration, overlay, and filter defaults
  tracker.py                   capture pump (CAP_MSMF -> CAP_DSHOW fallback), gates, MediaPipe
  filters.py                   One-Euro filters, homography, reach mapping
  pen_controller.py            HOVER/WRITING/SUSPENDED/PAUSED FSM + edge-trim re-exports
  session.py                   camera-independent session orchestration
  whiteboard_ui.py             native PySide6/QPainter whiteboard
  web.py / web.html / *.js     localhost studio server and browser UI
core/
  calibration.py               guided reach/jitter calibration helpers
  dataset/                     privacy-guarded v2 storage, recorder, QC, splits, card, DTW model
  transit/                     non-destructive edge trimming & transit diagnostics
scripts/
  train_writer.py              headless pure-NumPy training, evaluation, & 30 Hz export CLI
  dataset_card.py              measured dataset summary card (sanitized FPS stats)
  dataset_dashboard.py         QC flags, counts, and coverage report
  dataset_splits.py            deterministic leak-free split manifest generator
  measure_tracking_and_toggle.py  local tracking/latency benchmark script
  camera_probe.py              webcam device probe
tests/                         pytest suites (453 tests) and Node.js UI tests (32 tests)
docs/                          project notes and improvement roadmap
data/notes/                    preserved notes
```

> **Note on user data & remote ML training:** `data/dataset/`, `profiles/airwrite/`,
> `my_setup.json`, and `airwrite-config.json` are local user data and are gitignored.
> Remote/cloud training hosts will not receive `data/dataset/` from Git — mount or
> upload your landmark-only dataset directory separately and pass `--data-root <path>`.

## Verify

```powershell
# Python AST check (in-memory)
py -3.11 -c "import ast, pathlib; files=[p for d in ('airwrite','core','scripts','tests') for p in pathlib.Path(d).rglob('*.py')]; [ast.parse(p.read_text(encoding='utf-8'), filename=str(p)) for p in files]; print(f'AST_OK files={len(files)}')"

# Full unfiltered Python test suite (453 tests)
py -3.11 -m pytest -q

# Full Node.js UI test suite (32 tests)
node --test tests/test_collect_studio_ui.js tests/test_studio_ui.js tests/test_training_studio_ui.js tests/test_typography.js tests/test_wizard.js

# Dataset card & headless training CLI smoke checks
py -3.11 scripts/dataset_card.py --data-root data/dataset
py -3.11 scripts/train_writer.py --data-root data/dataset
py -3.11 scripts/train_writer.py --data-root data/dataset --out-dir artifacts/model --export-features artifacts/features_30hz.npz
```

Real-camera FPS and end-to-end latency depend heavily on CPU load, lighting, and
webcam backend drivers; measure them on your own machine with
`py -3.11 scripts/measure_tracking_and_toggle.py` rather than relying on synthetic
fixture replays.

Detailed tracking, calibration, and coordinate conventions are in
[the AirWrite guide](airwrite/README.md). See [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)
for the prioritized roadmap.
