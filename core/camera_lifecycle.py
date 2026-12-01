"""Non-blocking camera lifecycle manager, backend selection, and device caching.

Decouples HTTP camera start/stop commands from blocking OpenCV device open/close
and redundant Windows DirectShow/MSMF device enumerations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import queue
import sys
import threading
from typing import Any, Callable

logger = logging.getLogger("airwrite.camera_lifecycle")


class CameraState(str, Enum):
    """Explicit asynchronous lifecycle state for the webcam pipeline."""

    OFF = "OFF"
    STARTING = "STARTING"
    LIVE = "LIVE"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


@dataclass
class CachedCameraTarget:
    """Last-known-good camera device & backend descriptor for fast Camera ON."""

    index: int | None = None
    backend: str = "CAP_MSMF"
    device_id: str | None = None
    instance_key: str | None = None
    name: str | None = None
    is_virtual: bool = False
    selected_by_user: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "backend": self.backend,
            "device_id": self.device_id,
            "instance_key": self.instance_key,
            "name": self.name,
            "is_virtual": bool(self.is_virtual),
            "selected_by_user": bool(self.selected_by_user),
        }


def preferred_windows_backends(preferred: str | None = "CAP_MSMF") -> list[tuple[str, int]]:
    """Return ordered (backend_name, cv2_flag) pairs for capture open on this host."""
    try:
        import cv2
    except Exception:
        return [("CAP_ANY", 0)]

    if sys.platform != "win32":
        return [("CAP_ANY", int(getattr(cv2, "CAP_ANY", 0)))]

    mapping = {
        "CAP_MSMF": int(getattr(cv2, "CAP_MSMF", 1400)),
        "CAP_DSHOW": int(getattr(cv2, "CAP_DSHOW", 700)),
        "CAP_ANY": int(getattr(cv2, "CAP_ANY", 0)),
    }
    pref = (preferred or "CAP_MSMF").upper()
    if pref not in mapping:
        pref = "CAP_MSMF"
    order = [pref]
    for fallback in ("CAP_MSMF", "CAP_DSHOW", "CAP_ANY"):
        if fallback not in order:
            order.append(fallback)
    return [(name, mapping[name]) for name in order]


class CameraLifecycleManager:
    """Thread-safe state machine + non-blocking capture release queue."""

    def __init__(self, *, preferred_backend: str = "CAP_MSMF"):
        self._lock = threading.Lock()
        self.state: CameraState = CameraState.OFF
        self.source_generation: int = 0
        self.preferred_backend: str = preferred_backend
        self.active_backend: str | None = None
        self.last_working: CachedCameraTarget | None = None
        self.last_error: dict[str, Any] | None = None
        self.enumeration_skipped_count: int = 0
        self.warm_detector_ready: bool = False
        self.warm_detector_reused_count: int = 0
        self._release_queue: queue.Queue[tuple[Any, float] | None] = queue.Queue()
        self._reaper_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_opener_done: threading.Event | None = None

    def ensure_reaper(self) -> None:
        """Start the daemon release reaper if not yet started."""
        with self._lock:
            if self._stop_event.is_set():
                return
            if self._reaper_thread is not None and self._reaper_thread.is_alive():
                return
            self._reaper_thread = threading.Thread(
                target=self._reaper_loop,
                daemon=True,
                name="airwrite-camera-reaper",
            )
            self._reaper_thread.start()

    def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._release_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._release_queue.task_done()
                break
            cap, timeout_s = item
            try:
                self.close_capture_handle(cap, timeout_s)
            finally:
                self._release_queue.task_done()
                with self._lock:
                    if self.state == CameraState.STOPPING and self._release_queue.empty():
                        self.state = CameraState.OFF

    @staticmethod
    def close_capture_handle(cap: Any, timeout_s: float = 1.0) -> None:
        """Close and release a capture handle safely outside runtime locks."""
        if cap is None:
            return
        try:
            if hasattr(cap, "close"):
                cap.close(timeout_s)
        except Exception:
            pass
        if hasattr(cap, "release"):
            try:
                cap.release()
            except Exception:
                pass

    def claim_opener_slot(self, done_event: threading.Event) -> threading.Event | None:
        """Atomically register an opener completion event and return the previous opener event."""
        with self._lock:
            prev = self._active_opener_done
            self._active_opener_done = done_event
            return prev

    def clear_opener_slot(self, done_event: threading.Event) -> None:
        """Release active opener slot if it still points to done_event."""
        with self._lock:
            if self._active_opener_done is done_event:
                self._active_opener_done = None

    def enqueue_release(self, cap: Any, timeout_s: float = 1.0) -> None:
        """Schedule background capture cleanup so callers return immediately."""
        if cap is None:
            return
        try:
            if hasattr(cap, "stop_event") and getattr(cap, "stop_event") is not None:
                cap.stop_event.set()
        except Exception:
            pass
        self.ensure_reaper()
        self._release_queue.put((cap, float(timeout_s)))

    def wait_pending_releases(self, timeout_s: float = 2.0) -> bool:
        """Wait for queued asynchronous capture closures during runtime shutdown."""
        deadline = threading.Event()
        if self._release_queue.empty():
            return True
        done = threading.Event()

        def _joiner():
            self._release_queue.join()
            done.set()

        t = threading.Thread(target=_joiner, daemon=True)
        t.start()
        return done.wait(timeout=max(0.05, float(timeout_s)))

    def begin_start(
        self,
        *,
        target: CachedCameraTarget | None = None,
        enumeration_skipped: bool = False,
    ) -> int:
        with self._lock:
            self.source_generation += 1
            self.state = CameraState.STARTING
            self.last_error = None
            if enumeration_skipped:
                self.enumeration_skipped_count += 1
            if target is not None:
                self.last_working = target
            return self.source_generation

    def mark_live(
        self,
        generation: int | None = None,
        *,
        backend: str | None = None,
        target: CachedCameraTarget | None = None,
    ) -> None:
        with self._lock:
            if generation is not None and generation != self.source_generation:
                return
            if self.state in (CameraState.OFF, CameraState.STOPPING):
                return
            self.state = CameraState.LIVE
            if backend:
                self.active_backend = backend
            if target is not None:
                self.last_working = target
            elif self.last_working is not None and backend:
                self.last_working.backend = backend

    def begin_stop(self) -> int:
        with self._lock:
            self.source_generation += 1
            if self.state in (CameraState.STARTING, CameraState.LIVE):
                self.state = CameraState.STOPPING
            else:
                self.state = CameraState.OFF
            return self.source_generation

    def mark_off(self, generation: int | None = None) -> None:
        with self._lock:
            if generation is not None and generation != self.source_generation:
                return
            if self.state != CameraState.STARTING:
                self.state = CameraState.OFF

    def mark_error(self, error: dict[str, Any] | None, generation: int | None = None) -> None:
        with self._lock:
            if generation is not None and generation != self.source_generation:
                return
            self.last_error = dict(error) if error else None
            self.state = CameraState.ERROR

    def record_detector_ready(self, reused: bool = False) -> None:
        with self._lock:
            self.warm_detector_ready = True
            if reused:
                self.warm_detector_reused_count += 1

    def update_last_working(self, target: CachedCameraTarget | None) -> None:
        with self._lock:
            self.last_working = target

    def has_cached_target(self) -> bool:
        with self._lock:
            return self.last_working is not None and self.last_working.index is not None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state.value,
                "source_generation": self.source_generation,
                "preferred_backend": self.preferred_backend,
                "backend": self.active_backend or self.preferred_backend,
                "last_working": self.last_working.to_dict() if self.last_working else None,
                "error": dict(self.last_error) if self.last_error else None,
                "enumeration_skipped_count": self.enumeration_skipped_count,
                "warm_detector_ready": self.warm_detector_ready,
                "warm_detector_reused_count": self.warm_detector_reused_count,
            }

    def close(self, timeout_s: float = 2.0) -> None:
        self.wait_pending_releases(timeout_s=timeout_s)
        with self._lock:
            self._stop_event.set()
            reaper = self._reaper_thread
        if reaper is not None and reaper.is_alive():
            self._release_queue.put(None)
            reaper.join(timeout=timeout_s)
