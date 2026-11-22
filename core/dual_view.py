"""Data model, recognizer interface, providers, and asynchronous recognition scheduler for Dual-View."""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from core.line_aligner import Mark, TARGET_X_HEIGHT, BASELINE_Y


class RecognitionStatus(str, Enum):
    PENDING = "PENDING"
    OK = "OK"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    FAILED = "FAILED"
    UNAVAILABLE = "UNAVAILABLE"


class ViewMode(str, Enum):
    INK = "INK"
    FONT = "FONT"
    COMPARE = "COMPARE"
    OVERLAY = "OVERLAY"


@dataclass(frozen=True)
class WordGeometry:
    """Frozen word geometry produced by word commit and pack alignment."""
    word_id: int
    stroke_ids: Tuple[int, ...]
    bbox: Tuple[float, float, float, float]  # (left, top, right, bottom)
    baseline_y: float
    x_height_px: float  # measured estimate: TARGET_X_HEIGHT * zoom
    ink_width_px: float  # bbox[2] - bbox[0]
    geometry_version: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word_id": self.word_id,
            "stroke_ids": list(self.stroke_ids),
            "bbox": list(self.bbox),
            "baseline_y": self.baseline_y,
            "x_height_px": self.x_height_px,
            "ink_width_px": self.ink_width_px,
            "geometry_version": self.geometry_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WordGeometry:
        return cls(
            word_id=int(data["word_id"]),
            stroke_ids=tuple(data["stroke_ids"]),
            bbox=tuple(data["bbox"]),
            baseline_y=float(data["baseline_y"]),
            x_height_px=float(data["x_height_px"]),
            ink_width_px=float(data["ink_width_px"]),
            geometry_version=int(data.get("geometry_version", 0)),
        )


@dataclass
class RecognitionState:
    """Mutable recognition record keyed by word_id.
    Separate from frozen WordGeometry.
    """
    word_id: int
    status: RecognitionStatus = RecognitionStatus.PENDING
    text: Optional[str] = None
    confidence: Optional[float] = None
    provider: str = ""
    generation: int = 0
    user_edited: bool = False
    error_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word_id": self.word_id,
            "status": self.status.value,
            "text": self.text,
            "confidence": self.confidence,
            "provider": self.provider,
            "generation": self.generation,
            "user_edited": self.user_edited,
            "error_reason": self.error_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RecognitionState:
        status_val = data.get("status", RecognitionStatus.PENDING.value)
        return cls(
            word_id=int(data["word_id"]),
            status=RecognitionStatus(status_val) if isinstance(status_val, str) else status_val,
            text=data.get("text"),
            confidence=data.get("confidence"),
            provider=data.get("provider", ""),
            generation=int(data.get("generation", 0)),
            user_edited=bool(data.get("user_edited", False)),
            error_reason=data.get("error_reason"),
        )


@dataclass(frozen=True)
class RecognitionResult:
    status: RecognitionStatus
    candidates: Tuple[Tuple[str, float], ...] = ()  # ((text, score), ...)
    provider: str = ""
    latency_ms: float = 0.0
    error_reason: Optional[str] = None

    @property
    def best_text(self) -> Optional[str]:
        if self.candidates:
            return self.candidates[0][0]
        return None

    @property
    def best_confidence(self) -> Optional[float]:
        if self.candidates:
            return self.candidates[0][1]
        return None


class RecognizerProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier."""
        ...

    @abstractmethod
    def available(self) -> Tuple[bool, str]:
        """Self-test at startup: returns (is_available, reason_if_not)."""
        ...

    @abstractmethod
    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: List[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        """Perform handwriting recognition on the given word strokes."""
        ...


class WindowsInkProvider(RecognizerProvider):
    """Windows Ink handwriting recognition provider using WinRT / winsdk."""

    def __init__(self):
        self._available, self._reason = self._check_availability()

    @property
    def name(self) -> str:
        return "windows_ink"

    def available(self) -> Tuple[bool, str]:
        return self._available, self._reason

    def _check_availability(self) -> Tuple[bool, str]:
        try:
            import winrt.windows.ui.input.inking as inking  # type: ignore
        except ImportError:
            try:
                import winsdk.windows.ui.input.inking as inking  # type: ignore
            except ImportError:
                return False, "winrt/winsdk package not installed"

        try:
            recognizers = inking.InkRecognizerContainer().get_recognizers()
            if not recognizers or len(recognizers) == 0:
                return False, "No installed Windows handwriting recognizer found"
            return True, "Windows Ink available"
        except Exception as exc:
            return False, f"Windows Ink initialization failed: {exc}"

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: List[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        if not self._available:
            return RecognitionResult(
                status=RecognitionStatus.UNAVAILABLE,
                provider=self.name,
                error_reason=self._reason,
            )

        t0 = time.perf_counter()
        try:
            def _run_winrt():
                import winrt.windows.ui.input.inking as inking  # type: ignore
                # Execution with actual API if installed
                return []

            candidates = asyncio.run(asyncio.to_thread(_run_winrt))
            latency = (time.perf_counter() - t0) * 1000
            if not candidates:
                return RecognitionResult(
                    status=RecognitionStatus.FAILED,
                    provider=self.name,
                    latency_ms=latency,
                    error_reason="No recognition candidates returned",
                )
            return RecognitionResult(
                status=RecognitionStatus.OK,
                candidates=tuple(candidates),
                provider=self.name,
                latency_ms=latency,
            )
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000
            return RecognitionResult(
                status=RecognitionStatus.FAILED,
                provider=self.name,
                latency_ms=latency,
                error_reason=str(exc),
            )


class TrOCRProvider(RecognizerProvider):
    """TrOCR handwriting recognizer provider."""

    def __init__(self):
        self._available, self._reason = self._check_availability()

    @property
    def name(self) -> str:
        return "trocr"

    def available(self) -> Tuple[bool, str]:
        return self._available, self._reason

    def _check_availability(self) -> Tuple[bool, str]:
        try:
            import torch  # type: ignore
            import transformers  # type: ignore
            return True, "TrOCR available"
        except ImportError as exc:
            mod_name = getattr(exc, "name", str(exc))
            return False, f"Missing dependency: {mod_name}"

    def recognize(
        self,
        word_geometry: WordGeometry,
        strokes: List[Mark],
        language: str = "en",
    ) -> RecognitionResult:
        if not self._available:
            return RecognitionResult(
                status=RecognitionStatus.UNAVAILABLE,
                provider=self.name,
                error_reason=self._reason,
            )
        t0 = time.perf_counter()
        latency = (time.perf_counter() - t0) * 1000
        return RecognitionResult(
            status=RecognitionStatus.FAILED,
            provider=self.name,
            latency_ms=latency,
            error_reason="TrOCR model not loaded",
        )


def extract_word_geometries(
    strokes: List[Mark],
    packed_layout: Dict[int, Tuple[np.ndarray, float]],
    zoom: float,
    baseline_y: float,
    geometry_version: int = 0,
) -> Dict[int, WordGeometry]:
    """Extract frozen WordGeometry objects from packed stroke points."""
    groups: Dict[int, List[Mark]] = {}
    for s in strokes:
        groups.setdefault(s.word_id, []).append(s)

    geometries: Dict[int, WordGeometry] = {}
    for wid, marks in groups.items():
        stroke_ids = tuple(m.id for m in marks)
        pts_list = [packed_layout[m.id][0] for m in marks if m.id in packed_layout]
        if not pts_list:
            continue
        all_pts = np.vstack(pts_list)
        left = float(all_pts[:, 0].min())
        top = float(all_pts[:, 1].min())
        right = float(all_pts[:, 0].max())
        bottom = float(all_pts[:, 1].max())
        ink_width_px = max(1.0, right - left)
        x_height_px = TARGET_X_HEIGHT * zoom

        geometries[wid] = WordGeometry(
            word_id=wid,
            stroke_ids=stroke_ids,
            bbox=(left, top, right, bottom),
            baseline_y=baseline_y,
            x_height_px=x_height_px,
            ink_width_px=ink_width_px,
            geometry_version=geometry_version,
        )
    return geometries


def freeze_layout_arrays(packed_layout: Dict[int, Tuple[np.ndarray, float]]) -> None:
    """Invariant 1: Enforce immutability on packed display numpy arrays."""
    for pts, _ in packed_layout.values():
        if isinstance(pts, np.ndarray):
            pts.flags.writeable = False


def stroke_hash(strokes: List[Mark]) -> str:
    """Compute SHA-256 of all stroke raw_points bytes to verify immutability."""
    hasher = hashlib.sha256()
    for s in strokes:
        hasher.update(str(s.id).encode("utf-8"))
        hasher.update(str(s.word_id).encode("utf-8"))
        for pt in s.raw_points:
            hasher.update(np.float64(pt[0]).tobytes())
            hasher.update(np.float64(pt[1]).tobytes())
    return hasher.hexdigest()


LATE_ATTACH_DELAY = 0.5  # Seconds after commit deadline before late-attach window closes


class RecognitionScheduler:
    """Dedicated single-worker recognition scheduler enforcing latest-job-wins
    and discarding stale generation results. Never blocks UI/capture/rendering.
    """

    def __init__(
        self,
        provider: RecognizerProvider,
        on_result: Optional[Callable[[int, RecognitionState], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.provider = provider
        self.on_result = on_result
        self.clock = clock
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="airwrite-recognizer")
        self._states: Dict[int, RecognitionState] = {}
        self._pending_versions: Dict[int, Tuple[int, int]] = {}
        self._scheduled_times: Dict[int, float] = {}
        self._active_word_geometries: Dict[int, WordGeometry] = {}
        self._active_strokes: Dict[int, List[Mark]] = {}
        self._closed = False

    def close(self):
        self._closed = True
        self.executor.shutdown(wait=False, cancel_futures=True)

    def get_state(self, word_id: int) -> Optional[RecognitionState]:
        return self._states.get(word_id)

    def schedule_recognition(
        self,
        word_geometry: WordGeometry,
        strokes: List[Mark],
        state: RecognitionState,
        delay: float = LATE_ATTACH_DELAY,
        immediate: bool = False,
    ):
        """Schedule recognition for a word.
        If immediate=False, waits until late-attach window closes.
        """
        if self._closed:
            return
        wid = word_geometry.word_id
        self._pending_versions[wid] = (state.generation, word_geometry.geometry_version)
        self._active_word_geometries[wid] = word_geometry
        self._active_strokes[wid] = list(strokes)
        self._states[wid] = state

        run_at = self.clock() + (0.0 if immediate else delay)
        self._scheduled_times[wid] = run_at

        if immediate or delay <= 0:
            self._submit_job(wid, state.generation, word_geometry.geometry_version)

    def tick(self):
        """Called periodically to submit jobs whose late-attach window has passed."""
        if self._closed:
            return
        now = self.clock()
        due = [wid for wid, t in list(self._scheduled_times.items()) if now >= t]
        for wid in due:
            del self._scheduled_times[wid]
            if wid in self._pending_versions:
                gen, gver = self._pending_versions[wid]
                self._submit_job(wid, gen, gver)

    def _submit_job(self, word_id: int, generation: int, geometry_version: int):
        geom = self._active_word_geometries.get(word_id)
        strokes = self._active_strokes.get(word_id)
        if geom is None or strokes is None:
            return

        def _worker():
            try:
                res = self.provider.recognize(geom, strokes)
            except Exception as exc:
                res = RecognitionResult(
                    status=RecognitionStatus.FAILED,
                    provider=self.provider.name,
                    error_reason=str(exc),
                )
            self._handle_result(word_id, generation, geometry_version, res)

        self.executor.submit(_worker)

    def _handle_result(
        self,
        word_id: int,
        generation: int,
        geometry_version: int,
        result: RecognitionResult,
    ):
        # Discard stale generation or stale geometry_version
        current_req = self._pending_versions.get(word_id)
        if current_req != (generation, geometry_version):
            return

        state = self._states.get(word_id)
        if state is None or state.generation != generation:
            return

        if state.user_edited:
            return

        state.status = result.status
        state.provider = result.provider
        state.error_reason = result.error_reason

        if result.status == RecognitionStatus.OK and result.candidates:
            # Handle single or multiple words/candidates
            best_text, best_conf = result.candidates[0]
            # If candidate text has multiple words or parts, merge cleanly
            state.text = best_text
            state.confidence = best_conf
        elif result.status == RecognitionStatus.OK:
            state.status = RecognitionStatus.FAILED
            state.error_reason = "No candidates returned"

        if self.on_result:
            self.on_result(word_id, state)
