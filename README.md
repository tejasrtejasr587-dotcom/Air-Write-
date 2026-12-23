<div align="center">

# ✍️ AirWrite

### Precision Mid-Air Writing, Real-Time Hand Kinematics & Privacy-First Dataset Studio

**Write naturally in mid-air using a standard webcam — engineered to solve jump-lines, hand tremor, second-hand hijacking, and CPU lag on everyday laptops.**

[![Python](https://img.shields.io/badge/Python-3.10%2B%20(3.11%20Verified)-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe Tasks](https://img.shields.io/badge/MediaPipe-HandLandmarker%20VIDEO-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-Zero--Backlog%20Capture-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Localhost](https://img.shields.io/badge/100%25%20Local-localhost%3A8765-10B981?style=for-the-badge&logo=shield&logoColor=white)](#privacy--local-first-design)
[![Tests](https://img.shields.io/badge/Tests-390%2B%20Pytest%20%7C%2023%20Node-success?style=for-the-badge&logo=pytest&logoColor=white)](#verification--testing)

[Quick Start](#-quick-start) • [What Makes AirWrite Different](#-why-airwrite-is-different) • [Architecture](#-system-architecture) • [Dataset Studio](#-zero-video-dataset-studio-schema-v2) • [Project Structure](#-project-structure) • [Roadmap](#-roadmap)

---

<!-- 💡 Tip: Replace this line with a 10-second GIF or screenshot of your localhost:8765 canvas in action -->
<!-- <img src="docs/assets/airwrite-demo.gif" alt="AirWrite Live Demo" width="850" /> -->

</div>

## ✨ Why AirWrite Is Different

Most webcam air-writing demos break down within seconds in real-world use: raw coordinates jitter, lifting a finger leaves trailing "apostrophe" hooks, a second hand hijacks the cursor, and dropped frames draw giant stray lines across the screen.

**AirWrite** treats mid-air writing as a strict **real-time systems & HCI engineering problem**:

| Real-World Air-Writing Failure | Standard Toy Scripts | How **AirWrite** Solves It |
| :--- | :--- | :--- |
| **Stray Jump-Lines & "Apostrophe" Hooks** | Connects old and new points after tracking drops or pen lifts | **4-State Anti-Bridge Controller** (`HOVER → WRITING → SUSPENDED → PAUSED`) enforces `require_fresh_trigger = True` on any tracking loss, overlap, camera switch, or stale frame (`> 150 ms`). |
| **Hand Tremor vs. Tracking Lag** | Raw coordinates (jagged) or simple EMA (sluggish drag) | **Timestamp-Driven 2D One-Euro Filter** suppresses stationary physiological tremor (`64.49%` jitter reduction on synthetic fixtures) while keeping fast curves responsive. |
| **Second-Hand Hijacking** | Swaps cursor to any new hand entering the camera view | **Single-Hand Session Lock** tracks palm centroid continuity and drops tracking immediately on bounding-box overlap (`IoU > 0.15`), with **5-Fingertip Selection** (Thumb, Index, Middle, Ring, Little). |
| **Missing Dots & Blunted Corners** | Discards 1-point clicks and over-smooths sharp letters | **Centripetal Catmull–Rom Splines** with sharp-corner preservation plus dedicated **Single-Point Dot Preservation** for `i`, `j`, and periods. |
| **Webcam Lag & CPU Bottlenecks** | Processes stale frame queues on heavy blocking loops | **Zero-Backlog Capture** (`CAP_PROP_BUFFERSIZE = 1`), stateful MediaPipe `VIDEO` mode, monotonic `TimestampGate`, and non-blocking threads tuned for integrated-graphics CPUs (no GPU required). |
| **Bloated, Privacy-Invasive Datasets** | Saves massive `.mp4` videos containing the user's face | **Zero-Video Schema v2 `.npz` Codec** stores only quantized 21-point raw 3D landmarks & events with SHA-256 integrity and zero camera images on disk. |

---

## 🏗️ System Architecture

AirWrite cleanly decouples **camera acquisition**, **hand landmark inference**, **deterministic pen control**, **browser rendering**, and **background dataset I/O** so live ink never stalls.

```mermaid
flowchart LR
    A[📷 Webcam Capture Thread<br/>Latest-Frame Slot · Mirrored Once] --> B[🖐️ MediaPipe HandLandmarker<br/>21 3D Landmarks · VIDEO Mode]
    B --> C[⏱️ TimestampGate & Hand Lock<br/>150ms Stale Guard · IoU Overlap Check]
    C --> D[🎯 Reach-Box Mapper &<br/>2D One-Euro Filter]
    D --> E[🖊️ Pen State Machine<br/>Hold-Space / Normalized Pinch]
    E --> F[🎨 Vector Canvas<br/>Catmull–Rom · Dot Preservation · Undo/Redo]
    F --> G[🌐 Localhost Web Studio<br/>http://localhost:8765]

    C -.->|0.5s Pre-Roll RAM Ring Buffer| H[💾 Async Background Writer<br/>Schema v2 .npz · SHA-256 Manifest]
```

### Core Engineering Invariants
- **Single-Pass Mirroring:** Frames are horizontally mirrored exactly once at capture so natural Left-to-Right writing matches what you see on screen.
- **Deterministic State Machines:** Pen control (`pen_controller.py`) and filtering (`filters.py`) are pure, timestamp-driven state machines with zero hidden clock dependencies—making every edge case 100% unit-testable.
- **Scale-Normalized Pinch Hysteresis:** Pinch detection normalizes fingertip distance against palm scale ($\Vert{}\mathbf{p}_9 - \mathbf{p}_0\Vert{}$) with separate start (`0.28`) and release (`0.38`) thresholds so moving closer or farther from the webcam doesn't cause false pen triggers.
- **Zero-Torch Core Runtime:** Core drawing, tracking, calibration, and dataset recording run without heavy ML frameworks installed.

---

## 🧬 Zero-Video Dataset Studio (Schema v2)

Generic pen-and-paper handwriting datasets don't capture mid-air kinematics, imperfect pen-up transitions, or tracking noise. AirWrite includes a built-in **Collect Studio** to build your own privacy-safe air-writing dataset directly from your browser:

- **Active-Segment Gating + 0.5 s RAM Pre-Roll:** A pre-allocated circular buffer captures the exact onset before each stroke and skips dead idle air completely.
- **Repeat-One-Target (`∞` Mode):** Hands-free rapid collection—trigger release + idle timeout auto-saves and resets so you can record dozens of repetitions without touching the mouse.
- **Compact Schema v2 `.npz` Codec (`core/dataset/codec.py`):**
  - **Landmarks & Events Only:** Zero `.mp4` video frames or `.png` thumbnails are ever written to disk.
  - **High-Precision Compression:** Auto-scaled `int16` fixed-point quantization ($\text{scale} = 10000.0$, max error $\le 5 \times 10^{-5}$), overflow-proof modular `uint16` temporal delta encoding, ZigZag encoding, and byte-plane splitting inside `np.savez_compressed`.
  - **Compact Monotonic Timing:** Single `float64` anchor (`t0_monotonic`) + `uint64` microsecond deltas (`dt_us`).
  - **Zero Redundant Derived Arrays:** Velocities and filtered trajectories are never duplicated on disk—`replay_filtered(session, config)` reproduces filtered paths deterministically from raw landmarks on load.
- **Crash-Safe Persistence & Consent:** Dedicated daemon `queue.Queue` writer with atomic `.tmp → os.replace()` writes, SHA-256 checksum verification (`manifest.json`), explicit writer consent gating, and 1-click **Delete My Data**.

---

## 🎯 Personalization & Calibration

- **Guided Calibration Wizard:** Measures baseline hand steadiness and maps your comfortable mid-air writing region to the full canvas so your arm never has to overreach.
- **Replay Parameter Optimization (`core/personalization.py`):** Uses recorded practice trials with a train/validation split to grid-search One-Euro parameters (`min_cutoff`, `beta`, `d_cutoff`) against stationary RMS jitter, lag, corner preservation, and dot preservation—only promoting a profile when it improves held-out validation, with 1-click **Rollback**.

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+** *(validated on Python 3.11)*
- A standard built-in or USB webcam
- Modern browser (Chrome / Edge / Firefox)

### 1. Clone the Repository
```bash
git clone [https://github.com/tejasrtejasr587-dotcom/Air-Write-.git](https://github.com/tejasrtejasr587-dotcom/Air-Write-.git)
cd Air-Write-
```

### 2. Install Dependencies
```bash
py -3.11 -m pip install -r requirements.txt
```

### 3. Launch AirWrite Studio
**Option A — Python CLI (Cross-Platform / Git Bash / PowerShell):**
```bash
py -3.11 -m airwrite --web --port 8765
```

**Option B — Windows One-Click Launcher:**
```powershell
.\run_airwrite.bat
# or
.\run_localhost_web.bat
```

### 4. Start Writing in Mid-Air
1. Open **`http://localhost:8765`** in your browser.
2. Click **Start Camera** and place one hand clearly in view.
3. Choose your preferred fingertip (**Index**, **Thumb**, **Middle**, **Ring**, or **Little**) and trigger mode:
   - **Hold Spacebar** *(recommended for crisp stroke boundaries)*
   - **Pinch Gesture** *(thumb-to-fingertip with normalized hysteresis)*
4. Run **Calibrate** to fit the writing area to your natural reach.
5. Write in mid-air, undo/redo freely, export clean PNGs, or switch to **Collect** to record your personal kinematic dataset.

---

## 📂 Project Structure

```text
Air-Write-/
├── airwrite/
│   ├── __main__.py              # CLI entry point (`python -m airwrite`)
│   ├── config.py                # Typed 125+ field configuration, validation & JSON I/O
│   ├── tracker.py               # Zero-backlog capture, TimestampGate, MediaPipe & Hand Lock
│   ├── filters.py               # 2D One-Euro filter & reach-box coordinate mapping
│   ├── pen_controller.py        # Deterministic 4-state anti-bridge pen controller
│   ├── session.py               # InkSession orchestrator (tracker → pen → filter → canvas)
│   ├── canvas.py                # Vector strokes, Catmull–Rom smoothing, dots, Undo/Redo, PNG
│   ├── web.py                   # Multi-threaded localhost HTTP runtime & API endpoints
│   ├── web.html                 # Interactive browser studio interface
│   ├── collect_studio_ui.js     # Zero-friction Dataset Collect UI & vector sample filmstrip
│   ├── studio_ui.js             # Studio controls & state synchronization
│   ├── wizard.js                # Guided calibration wizard flow
│   └── typography.js            # Text & typography layout utilities
├── core/
│   ├── camera_lifecycle.py      # Non-blocking camera startup, teardown & switching
│   ├── calibration.py           # Reach-box & tremor calibration routines
│   ├── personalization.py       # Replay grid-search optimizer with validation & rollback
│   └── dataset/
│       ├── codec.py             # Schema v2 int16 delta + ZigZag + byte-plane .npz codec
│       ├── recorder.py          # 0.5s RAM pre-roll ring buffer & active-segment recorder
│       ├── schema.py            # Versioned dataset contracts & deterministic replay
│       ├── storage.py           # Background queue writer, atomic saves & SHA-256 manifest
│       ├── protocol.py          # Prompted collection protocols (PILOT / CORE, T1–T7)
│       └── privacy.py           # Consent enforcement & per-writer data deletion
├── scripts/                     # Dataset cards, training, evaluation & motion analysis tools
├── tests/                       # 390+ Python pytest tests & 23 Node.js UI tests
└── docs/                        # Architecture notes & measured upgrade reports
```

---

## 🧪 Verification & Testing

AirWrite is verified using deterministic synthetic landmark streams, fake monotonic clocks, and isolated temporary directories (`tmp_path`)—so the full test suite runs **without a physical camera** and never touches real user profiles.

```bash
# 1. Bytecode & import sanity check
py -3.11 -m compileall -q airwrite core tests

# 2. Run Python test suite (tracking, anti-bridge, filters, calibration, Schema v2 codec, web API)
py -3.11 -m pytest --ignore=tests/airwrite/test_step9b_edge_trim.py -q

# 3. Run Frontend JS unit tests
node --test tests/test_collect_studio_ui.js tests/test_studio_ui.js tests/test_typography.js tests/test_wizard.js
```

<details>
<summary><b>📊 Measured Synthetic Filter Baseline (One-Euro, <code>beta = 0.02</code>)</b></summary>

| Metric | Raw Input | Filtered Output | Improvement |
| :--- | :---: | :---: | :---: |
| **Stationary Jitter** | `2.196 px` | `0.780 px` | **`-64.49%`** |
| **Mean Spatial Lag** | — | `5.264 px` | Bounded low-lag tracking |

*Measured on supplied deterministic synthetic fixtures in `tests/airwrite/`.*

</details>

---

## 🔒 Privacy & Local-First Design

- **100% Localhost (`127.0.0.1`):** All camera capture, MediaPipe landmark extraction, filtering, and dataset storage run strictly on your own machine.
- **No Camera Footage Stored:** Dataset recording captures raw 3D hand skeleton geometry and trigger events only—never faces, rooms, or video streams.
- **Explicit Writer Control:** Recording is gated behind explicit consent metadata and supports complete per-writer data deletion.

---

## 🗺️ Roadmap

- [x] Zero-backlog camera pipeline, single-hand lock & 5-fingertip selector
- [x] Deterministic 4-state anti-bridge pen controller (Hold-Space & normalized Pinch)
- [x] Timestamp-driven 2D One-Euro filter, Catmull–Rom smoothing & single-point dot preservation
- [x] Guided calibration & replay-based personalization with validation rollback
- [x] Privacy-first Dataset Studio with Schema v2 `.npz` codec, SHA-256 manifest & atomic I/O
- [ ] **Step 10D:** `tip_2d` vs. `hand_kinematics` sequence recognition (DTW → lightweight TCN/BiGRU + CTC → CPU ONNX export)
- [ ] **Step 10E:** Personal air-writing kinematics analysis & drift reporting (`scripts/analyze_motion.py`)
- [ ] **Single-Line Alignment & Diagrams:** Multi-word baseline normalization, reversible shape snapping & flowchart mode

---

<div align="center">

Built with precision for real-world human-computer interaction.

If you find **AirWrite** useful, consider giving the repository a ⭐!

</div>
