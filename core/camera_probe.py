"""core/camera_probe.py - Non-invasive camera hardware diagnostic probe.

Probes device indices and video backends without mutating application state.
Measures: device open, width, height, reported/measured fps, time-to-first-frame,
mean luma, and frame flow over N seconds (default 5.0s).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Dict, List, Optional
import numpy as np


@dataclass
class CameraProbeResult:
    backend: str
    index: int
    opened: bool
    timed_out: bool = False
    error: Optional[str] = None
    backend_name: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    measured_fps: Optional[float] = None
    first_frame_ms: Optional[float] = None
    mean_luma: Optional[float] = None
    frames_5s: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def get_available_backends() -> Dict[str, int]:
    import cv2
    backends = {}
    for name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
        if hasattr(cv2, name):
            backends[name] = getattr(cv2, name)
    return backends


def probe_single_camera(
    index: int,
    backend_name: str,
    backend_flag: int,
    open_timeout_seconds: float = 5.0,
    measure_seconds: float = 5.0,
) -> CameraProbeResult:
    """Probe one index + backend with separate open/first-frame and capture/close phases."""
    import cv2

    result = CameraProbeResult(backend=backend_name, index=index, opened=False)
    cap_holder: List[Optional[cv2.VideoCapture]] = [None]
    open_done = threading.Event()
    stop_event = threading.Event()

    def _worker():
        try:
            t_open0 = time.perf_counter()
            cap = cv2.VideoCapture(index, backend_flag)
            cap_holder[0] = cap
            if not cap.isOpened():
                result.opened = False
                result.error = "Failed to open device"
                open_done.set()
                return

            if stop_event.is_set():
                return

            try:
                result.backend_name = cap.getBackendName()
            except Exception:
                result.backend_name = None

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            f = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            result.width = w if w > 0 else None
            result.height = h if h > 0 else None
            result.fps = f if f > 0 else None

            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()

            if stop_event.is_set():
                return

            if not ok or frame is None:
                result.opened = True
                result.frames_5s = 0
                result.error = "Device opened but failed to deliver first frame"
                open_done.set()
                return

            result.opened = True
            result.first_frame_ms = round((t1 - t_open0) * 1000.0, 1)
            if len(frame.shape) >= 2:
                result.height, result.width = int(frame.shape[0]), int(frame.shape[1])

            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                result.mean_luma = round(float(np.mean(gray)), 2)
            except Exception:
                result.mean_luma = round(float(np.mean(frame)), 2)

            open_done.set()

            frames_count = 1
            t_meas_start = t1
            t_end = t_meas_start + measure_seconds
            last_frame_t = t1
            while not stop_event.is_set() and time.perf_counter() < t_end:
                read_ok, frm = cap.read()
                if read_ok and frm is not None:
                    frames_count += 1
                    last_frame_t = time.perf_counter()
            result.frames_5s = frames_count
            span = max(last_frame_t - t_meas_start, 0.0)
            if frames_count >= 2 and span > 0:
                result.measured_fps = round((frames_count - 1) / span, 2)
            elif frames_count == 1 and measure_seconds > 0:
                result.measured_fps = round(1.0 / measure_seconds, 2)
        except Exception as exc:
            result.error = str(exc)
            open_done.set()
        finally:
            if cap_holder[0] is not None:
                try:
                    cap_holder[0].release()
                except Exception:
                    pass

    thread = threading.Thread(target=_worker, daemon=True, name=f"probe-{backend_name}-{index}")
    thread.start()

    if not open_done.wait(timeout=open_timeout_seconds):
        stop_event.set()
        result.timed_out = True
        result.opened = False
        result.frames_5s = None
        result.width = None
        result.height = None
        result.fps = None
        result.measured_fps = None
        result.first_frame_ms = None
        result.mean_luma = None
        result.error = f"Timed out opening/reading first frame after {open_timeout_seconds}s"
        return result

    thread.join(timeout=measure_seconds + 5.0)
    if thread.is_alive():
        stop_event.set()
        result.timed_out = True
        result.opened = False
        result.frames_5s = None
        result.error = f"Timed out during capture/release after {measure_seconds + 5.0:.1f}s"

    if result.opened and (result.frames_5s or 0) <= 0 and not result.error:
        result.error = "Device opened but delivered 0 frames"

    return result


def probe_all_cameras(
    indices: Optional[List[int]] = None,
    backend_names: Optional[List[str]] = None,
    open_timeout_seconds: float = 5.0,
    measure_seconds: float = 5.0,
) -> List[CameraProbeResult]:
    """Probe specified camera indices and backends."""
    if indices is None:
        indices = list(range(3))

    available = get_available_backends()
    if backend_names is None:
        backend_names = [b for b in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY") if b in available]

    results = []
    for backend_name in backend_names:
        backend_flag = available.get(backend_name)
        if backend_flag is None:
            continue
        for idx in indices:
            res = probe_single_camera(
                idx,
                backend_name,
                backend_flag,
                open_timeout_seconds=open_timeout_seconds,
                measure_seconds=measure_seconds,
            )
            results.append(res)
    return results
