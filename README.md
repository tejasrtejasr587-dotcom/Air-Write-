# ✍️ AirWrite

### Your finger is the pen. The air is the paper.

Mid-air handwriting with just a webcam. **Privacy-first. CPU-friendly.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Tracking](https://img.shields.io/badge/MediaPipe-21_landmarks-00A98F)
![Tests](https://img.shields.io/badge/tests-453_Python_%2B_32_Node-success)
![License](https://img.shields.io/badge/license-MIT-blue)

No stylus. No touchscreen. Raise your hand and write, on a native PySide6 whiteboard or in a localhost browser studio that also collects data, checks its quality and trains a model on your writing.

```mermaid
flowchart LR
    A[📷 Webcam] --> B[🖐️ 21 hand landmarks]
    B --> C[🎯 Stabilize + filter]
    C --> D[✒️ Pen state machine]
    D --> E[🖼️ Whiteboard]
    D --> F[🧠 Landmark + stroke dataset]
    F --> G[🏋️ Your model]
```

## 🔒 What gets saved

| ✅ Stored in `data/dataset/` | 🚫 Never saved to the dataset |
|---|---|
| Landmarks, 2D strokes, events, metadata | Camera frames, photos, video |

A strict media-extension blocklist enforces it.

## ⚡ Launch in 60 Seconds*

```powershell
py -3.11 -m venv .venv-airwrite
.\.venv-airwrite\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-airwrite\Scripts\python.exe -m airwrite --web --port 8765
```

Open **http://localhost:8765**, start the camera and keep the terminal open. Port busy? Use `--port 8766`.

<sub>*Three commands. Install time depends on your connection.</sub>

| Mode | Run |
|---|---|
| 🌐 Browser studio | `.\run_localhost_web.bat` |
| 🖥️ Native whiteboard | `.\run_airwrite.bat` (alias: `run_all.bat`) |

## 🧰 Requirements

- **Python 3.10+**, tested on Windows with `py -3.11`. If `python` points to 3.8, use `py -3.11` or a 3.11 venv.
- **Node 20+**, only for frontend unit tests.
- **Desktop + webcam:** `requirements.txt` → `requirements-airwrite.txt` (`numpy`, `opencv-python`, `mediapipe`, `PySide6`, `pytest`).
- **Headless training / CI (no Qt/OpenGL):** `numpy`, `pytest`:

```bash
python3.11 -m pip install -r requirements-headless.txt
```

## ✨ Under the Hood

- **🎯 Steady tip:** session hand lock (`LOCKED_HAND`, `ANYONE_HAND`, `COLOR_CAP_FINGER`), overlap rejection, palm-frame stabilization, one mirrored coordinate convention.
- **🌊 Smooth ink:** One-Euro filtering with optional calibration (reach box / homography + jitter RMS).
- **✒️ No bridge strokes:** anti-bridge fresh-trigger recovery (`space`, `toggle_space`, `pinch`).
- **🧠 Dual-stream brain:** pure-NumPy predictor fusing 7D hand kinematics (Sakoe-Chiba banded DTW) with 80-D ink geometry.
- **🛡️ Safe training:** versioned checkpoints, promotion gate, rollback, leak-free session/writer splits.
- **🤖 Headless CLI:** training, evaluation and 30 Hz feature export with `ink_vs_transit` labels and session-disjoint split manifests.

## 🗺️ Project Map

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

## ☁️ Training Remotely?

`data/dataset/`, `profiles/airwrite/`, `my_setup.json` and `airwrite-config.json` are local and gitignored. Cloning won't bring your data: upload or mount the landmark-only dataset and pass `--data-root <path>`.

## ✅ Prove It Works

```powershell
# AST check
py -3.11 -c "import ast, pathlib; files=[p for d in ('airwrite','core','scripts','tests') for p in pathlib.Path(d).rglob('*.py')]; [ast.parse(p.read_text(encoding='utf-8'), filename=str(p)) for p in files]; print(f'AST_OK files={len(files)}')"

# Python tests (453)
py -3.11 -m pytest -q

# Node UI tests (32)
node --test tests/test_collect_studio_ui.js tests/test_studio_ui.js tests/test_training_studio_ui.js tests/test_typography.js tests/test_wizard.js

# Smoke checks
py -3.11 scripts/dataset_card.py --data-root data/dataset
py -3.11 scripts/train_writer.py --data-root data/dataset
py -3.11 scripts/train_writer.py --data-root data/dataset --out-dir artifacts/model --export-features artifacts/features_30hz.npz
```

## 📏 Real-World Speed

FPS and latency depend on CPU load, lighting and webcam drivers. Measure on your machine:

```powershell
py -3.11 scripts/measure_tracking_and_toggle.py
```

## 📚 Dig Deeper

- [AirWrite guide](airwrite/README.md): tracking, calibration, coordinates
- [Roadmap](docs/IMPROVEMENTS.md): what's next

---

**MIT licensed.** See [LICENSE](LICENSE). Now go write on thin air. ✨
