# Airwrite

Local air-writing with MediaPipe hand tracking, a native PySide6/QPainter canvas,
and an optional localhost browser interface.

## Start

```powershell
.\run_airwrite.bat
```

This starts the native whiteboard. For the browser interface:

```powershell
.\run_localhost_web.bat
```

The browser URL is http://localhost:8765. Start the camera from the page.
Keep the launcher's window open while using the browser. Closing it stops the
local server. If the page cannot connect, run `run_localhost_web.bat` again;
opening the URL alone does not start the application. Startup failures remain
visible in the launcher window so their error message can be read.
For another port, pass `--port 8766` to the localhost launcher.
`run_all.bat` is a compatibility alias for the native launcher.

The launcher uses `.venv-airwrite`, an existing per-user Python 3.11 installation,
or the Windows Python launcher. The obsolete Python 3.8 `.venv` was removed.
A clean install requires Python 3.10+. On this computer, use the installed
Python 3.11 directly (the generic `python` command selects an older version):

```powershell
$airwritePython = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
& $airwritePython -m venv .venv-airwrite
.\.venv-airwrite\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-airwrite\Scripts\python.exe -m airwrite
```

`requirements.txt` delegates to `requirements-airwrite.txt`. Runtime dependencies
are NumPy, OpenCV, MediaPipe and PySide6; pytest is used for verification. No Node,
Vite, Torch, ONNX, anatomy engine or legacy gesture classifier is needed.

## Current features

- Single capture mirroring, session hand lock, overlap and anatomical rejection.
- One-Euro filtering, calibrated reach mapping, and fresh-trigger recovery.
- Pinch or Hold-Space drawing; selectable fingertip.
- QPainter live ink, corner-preserving finished strokes, dots, undo/redo and PNG.
- Four-step calibration measuring hold jitter and comfortable reach.
- Optional localhost UI sharing the tracking/calibration primitives.

The proposed index-only personalization curriculum (symbols → letters → words →
sentences) is not implemented yet. Current index pinch mode can use a thumb/index
midpoint. Use `--trigger space --finger index` for direct index-tip control today.
See [the prioritized improvement plan](docs/IMPROVEMENTS.md).

## Focused project layout

```text
main.py                       CLI entry point
run_airwrite.bat               native launcher
run_localhost_web.bat          localhost launcher
run_all.bat                   compatibility launcher
requirements*.txt             focused dependency setup
pytest.ini                    active test discovery
assets/hand_landmarker.task    required MediaPipe model
airwrite/                     tracking, filters, controller, rendering and UI
  main.py                     CLI only
  session.py                  browser/replay session orchestration
  whiteboard_ui.py            native Qt window and canvas
  web.py / web.html           optional local browser interface
core/calibration.py           guided reach/jitter calibration
tests/airwrite/                active tests and synthetic fixtures
docs/                         cleanup manifest and improvement roadmap
data/notes/                   preserved existing notes
.cleanup-backups/             local recovery archive (Git-ignored)
```

Calibration (`my_setup.json`, `airwrite-config.json`), recordings and exports are
local user data. The required model, synthetic measurement fixtures, and existing
notes were preserved. Workspace/editor configuration and the external Python
installation were left in place.

## Verify

```powershell
$airwritePython = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
if (Test-Path '.\.venv-airwrite\Scripts\python.exe') {
    $airwritePython = '.\.venv-airwrite\Scripts\python.exe'
}
& $airwritePython -m pytest
& $airwritePython -m airwrite --help
& $airwritePython -m airwrite.tune_filter --beta 0.02
```

The test suite covers tracking, bridge prevention, filtering, rendering, native
Qt controls, calibration, profile loading, and local HTTP behavior. The default
pytest discovery is restricted to the active Airwrite tests.

Cleanup verification on 2026-11-18: **70 tests passed** using Python 3.11.
Both entry-point help checks passed. The synthetic filter replay at `beta=0.02`
measured 64.49% stationary jitter reduction and 5.26 px mean lag on its velocity
fixture. These fixture measurements are not a real-camera performance benchmark.

## Cleanup and recovery

Unused anatomy, sign-language, gesture-classification, model-training, medical
viewer, older UI, and Vite source/dependency files were removed from the working
project. The unused Tk interface and its two obsolete UI-specific tests were
removed; key-repeat coverage now exercises the real Qt handler.

Since the old files were not tracked in Git, a source/configuration recovery ZIP
was created and checked before removal. Its exact path and the removal list are
in [the cleanup manifest](docs/cleanup-20261118.json). Generated dependencies and
caches are reproducible and are not included in that source archive.

The cleanup removed approximately **1.94 GiB** of source, dependencies, and caches;
the recovery ZIP is approximately 293 KiB. See the manifest for exact byte counts.

Removing unused files reduces project and installation clutter. It does not by
itself prove a higher camera FPS or lower latency. Real-camera performance and
personalized movement improvements still require measurement.

Detailed controls, calibration behavior, model source and limitations are in
[the Airwrite guide](airwrite/README.md).
