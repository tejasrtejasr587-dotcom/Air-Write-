"""Shared error codes, human-actionable hints, and classifiers for server and UI.

Every calibration, camera, preview, tracker, and command failure maps to one
explicit code from this module so the backend and frontend never diverge.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("airwrite.calibration")

ERROR_HINTS: dict[str, str] = {
    "CAMERA_NOT_FOUND": (
        "The selected camera was not found or no webcam is connected. "
        "Choose an available camera from the selector, or connect/enable your webcam and click Retry."
    ),
    "CAMERA_BUSY_OR_BLOCKED": (
        "Cannot access the camera — possibly blocked by Windows camera privacy settings "
        "or another app. Close other apps using the camera and check privacy settings, then click Retry."
    ),
    "CAMERA_OPEN_TIMEOUT": (
        "Timed out waiting for the camera device to open. "
        "Unplug/reconnect the webcam or close other camera software, then click Retry."
    ),
    "CAMERA_NO_FRAMES": (
        "The camera opened but delivered no frames within the timeout. "
        "Check lens cover/USB connection or another app holding the stream, then click Retry."
    ),
    "PREVIEW_NO_FRAME": (
        "Waiting for the first camera frame before live preview can appear. "
        "Start calibration or wait a moment; if it does not appear, click Retry."
    ),
    "MODEL_MISSING": (
        "Hand tracking model file is missing (assets/hand_landmarker.task). "
        "Restore the model file to run calibration and hand tracking."
    ),
    "TRACKER_INIT_FAILED": (
        "Hand tracker failed to initialize. Check MediaPipe installation and model file, then click Retry."
    ),
    "GATE_LOCKED": (
        "Writing canvas is unlocked with default setup; optional calibration can be saved to a profile anytime."
    ),
    "UNKNOWN_COMMAND": (
        "Unrecognized command sent to the local server. Reload the page or check client controls."
    ),
    "STATE_UNAVAILABLE": (
        "Local server or calibration state is unavailable or timed out. "
        "Ensure run_localhost_web.bat is running and reconnect."
    ),
    "INVALID_STATE": (
        "That action is not allowed in the current calibration state or step order."
    ),
    "INVALID_ARGUMENT": (
        "One or more command arguments are invalid."
    ),
    "MISSING_FIELD": (
        "One or more required fields are missing."
    ),
    "HOLD_INCOMPLETE": (
        "Hold your index fingertip steady inside the green guide until the countdown finishes."
    ),
    "REACH_TOO_FEW_SAMPLES": (
        "Trace your comfortable writing area for more frames before advancing."
    ),
    "REACH_TOO_SMALL": (
        "Trace a larger writing area spanning at least 10% of the camera frame in both width and height."
    ),
    "REACH_INVALID": (
        "Trace produced invalid bounds. Keep your index fingertip inside the camera frame and trace again."
    ),
    "APPLY_NOT_READY": (
        "Complete all basic calibration steps before applying settings to your profile."
    ),
    "CONSENT_REQUIRED": (
        "Dataset collection is blocked until you review and accept the local dataset consent form."
    ),
    "CAMERA_NOT_LIVE": (
        "Start your camera and complete calibration before starting data collection."
    ),
}


def error_payload(code: str, detail: str | None = None) -> dict:
    """Build a structured error dict using the shared code-to-hint table."""
    resolved_code = code if code in ERROR_HINTS else "STATE_UNAVAILABLE"
    payload = {
        "code": resolved_code,
        "hint": ERROR_HINTS[resolved_code],
    }
    if detail:
        payload["detail"] = str(detail)
    return payload


def extract_error_code(exc_or_msg: BaseException | str, default_code: str = "INVALID_STATE") -> tuple[str, str]:
    """Extract an explicit error code prefix like 'CODE: msg' if present."""
    msg = str(exc_or_msg)
    if ":" in msg:
        prefix, rest = msg.split(":", 1)
        cand = prefix.strip()
        if cand in ERROR_HINTS:
            return cand, rest.strip()
    return default_code, msg


def classify_camera_error(exc_or_msg: BaseException | str, explicit_code: str | None = None) -> str:
    """Map an exception, message, or capture flag onto a canonical camera error code."""
    if explicit_code and explicit_code in ERROR_HINTS:
        return explicit_code
    if isinstance(exc_or_msg, TimeoutError):
        return "CAMERA_OPEN_TIMEOUT"
    if isinstance(exc_or_msg, PermissionError):
        return "CAMERA_BUSY_OR_BLOCKED"
    if isinstance(exc_or_msg, FileNotFoundError):
        return "CAMERA_NOT_FOUND"
    msg = str(exc_or_msg).lower()
    if "timeout" in msg or "timed out" in msg:
        return "CAMERA_OPEN_TIMEOUT"
    if any(tok in msg for tok in ("busy", "in use", "blocked", "privacy", "permission", "denied", "occupied")):
        return "CAMERA_BUSY_OR_BLOCKED"
    if any(tok in msg for tok in ("no frame", "no frames", "stopped delivering frames")):
        return "CAMERA_NO_FRAMES"
    if any(tok in msg for tok in ("not found", "no camera", "out of range", "does not exist")):
        return "CAMERA_NOT_FOUND"
    if "cannot open" in msg:
        return "CAMERA_BUSY_OR_BLOCKED"
    return "CAMERA_BUSY_OR_BLOCKED"


def classify_tracker_error(exc_or_msg: BaseException | str) -> str:
    """Classify a MediaPipe / tracker initialization failure."""
    if isinstance(exc_or_msg, FileNotFoundError):
        return "MODEL_MISSING"
    msg = str(exc_or_msg).lower()
    if any(tok in msg for tok in ("model", "no such file", "does not exist", "not found", ".task")):
        return "MODEL_MISSING"
    return "TRACKER_INIT_FAILED"
