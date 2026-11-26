"""core/camera_devices.py - Stable camera enumeration and device resolution.

Enumerates video capture devices with stable OS identifiers and friendly names
so physical cameras are preferred over virtual/phone cameras and saved device
selections survive integer index renumbering across reboots or reconnects.

No video streams are opened and no frames or images are captured or written.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import re
import sys
from typing import Callable, Iterable, Optional

logger = logging.getLogger("airwrite.camera")

VIRTUAL_CAMERA_MARKERS: tuple[str, ...] = (
    "swd#vcamdevapi",
    "vcamdevapi",
    "virtual camera",
    "windows virtual camera",
    "obs virtual",
    "obs-camera",
    "droidcam",
    "iriun",
    "epoccam",
    "manycam",
    "snap camera",
    "splitcam",
    "xsplit",
    "ndi video",
    "ivcam",
    "reincubate",
    "phone link",
)


def is_virtual_camera(name: str, device_path: str = "") -> bool:
    """Return True when device name or OS path indicates a virtual/phone camera."""
    combined = f"{name or ''} {device_path or ''}".casefold()
    return any(marker in combined for marker in VIRTUAL_CAMERA_MARKERS)


def extract_instance_key(device_path: str) -> str:
    """Return hardware instance prefix before the DirectShow/MMDevice interface GUID."""
    normalized = (device_path or "").strip().lower()
    if not normalized:
        return ""
    head, sep, _ = normalized.partition("#{")
    return head if sep else normalized


def make_device_id(name: str, device_path: str = "") -> str:
    """Build a canonical stable device ID from OS path or fallback name."""
    normalized_path = (device_path or "").strip().lower()
    if normalized_path:
        return normalized_path
    normalized_name = (name or "").strip().casefold()
    return f"name:{normalized_name}" if normalized_name else ""


@dataclass(frozen=True)
class CameraDevice:
    """Serializable camera metadata (no stream handles or frames)."""

    index: int
    name: str
    device_id: str
    device_path: str = ""
    instance_key: str = ""
    backend: str = "CAP_DSHOW"
    kind: str = "physical"
    is_virtual: bool = False

    @property
    def label(self) -> str:
        tag = "Virtual" if self.is_virtual else "Physical"
        return f"{self.name} ({tag} · #{self.index})"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["label"] = self.label
        return data

    def to_selector(self, selected_by_user: bool = False) -> dict:
        return {
            "camera_id": self.index,
            "device_id": self.device_id,
            "instance_key": self.instance_key,
            "camera_name": self.name,
            "is_virtual": self.is_virtual,
            "kind": self.kind,
            "selected_by_user": bool(selected_by_user),
        }


@dataclass(frozen=True)
class CameraResolution:
    """Outcome of resolving a desired camera selector against live devices."""

    index: Optional[int]
    device: Optional[CameraDevice]
    matched_by: Optional[str] = None
    error_code: Optional[str] = None
    error_detail: Optional[str] = None


def build_camera_device(
    index: int,
    name: str,
    device_path: str = "",
    backend: Optional[str] = None,
    duplicate_ordinal: int = 0,
) -> CameraDevice:
    """Construct a normalized CameraDevice from raw OS metadata."""
    clean_name = (name or f"Camera {index}").strip()
    clean_path = (device_path or "").strip()
    virtual = is_virtual_camera(clean_name, clean_path)
    kind = "virtual" if virtual else "physical"
    dev_id = make_device_id(clean_name, clean_path)
    if not clean_path and duplicate_ordinal > 0:
        dev_id = f"{dev_id}#{duplicate_ordinal}"
    resolved_backend = backend or ("CAP_DSHOW" if sys.platform == "win32" else "CAP_ANY")
    return CameraDevice(
        index=int(index),
        name=clean_name,
        device_id=dev_id,
        device_path=clean_path,
        instance_key=extract_instance_key(clean_path),
        backend=resolved_backend,
        kind=kind,
        is_virtual=virtual,
    )


def enumerate_dshow_devices() -> list[CameraDevice]:
    """Enumerate Windows DirectShow video input filters in cv2.CAP_DSHOW index order.

    Uses DirectShow COM ICreateDevEnum (CLSID_VideoInputDeviceCategory) directly via
    ctypes without opening any capture graph or reading video frames.
    """
    if sys.platform != "win32":
        return []

    import ctypes
    import ctypes.wintypes as wt
    from ctypes import POINTER, byref, c_long, c_ulong, c_void_p, c_wchar_p

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        def __init__(self, d1: int, d2: int, d3: int, d4: list[int]):
            super().__init__(d1, d2, d3, (ctypes.c_ubyte * 8)(*d4))

    class VARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wt.WORD),
            ("wReserved1", wt.WORD),
            ("wReserved2", wt.WORD),
            ("wReserved3", wt.WORD),
            ("val", ctypes.c_void_p),
            ("val2", ctypes.c_void_p),
        ]

    clsid_system_device_enum = GUID(0x62BE5D10, 0x60EB, 0x11D0, [0xBD, 0x3B, 0x00, 0xA0, 0xC9, 0x11, 0xCE, 0x86])
    iid_icreate_dev_enum = GUID(0x29840822, 0x5B84, 0x11D0, [0xBD, 0x3B, 0x00, 0xA0, 0xC9, 0x11, 0xCE, 0x86])
    clsid_video_input = GUID(0x860BB310, 0x5D01, 0x11D0, [0xBD, 0x3B, 0x00, 0xA0, 0xC9, 0x11, 0xCE, 0x86])
    iid_iproperty_bag = GUID(0x55272A00, 0x42CB, 0x11CE, [0x81, 0x35, 0x00, 0xAA, 0x00, 0x4B, 0xB8, 0x51])

    clsctx_inproc_server = 0x1
    coinit_multithreaded = 0x0
    vt_bstr = 8
    rpc_e_changed_mode = -2147417850  # 0x80010106 signed 32-bit

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32

    def _vcall(ptr: c_void_p, slot: int, restype, *argtypes):
        vtbl = ctypes.cast(ctypes.cast(ptr, POINTER(c_void_p))[0], POINTER(c_void_p))
        fn = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[slot])
        return lambda *args: fn(ptr, *args)

    hr_init = ole32.CoInitializeEx(None, coinit_multithreaded)
    should_uninit = hr_init in (0, 1)
    if hr_init not in (0, 1, rpc_e_changed_mode):
        logger.debug("CoInitializeEx returned 0x%08x", hr_init & 0xFFFFFFFF)

    dev_enum = c_void_p()
    enum_mon = c_void_p()
    devices: list[CameraDevice] = []
    name_counts: dict[str, int] = {}

    try:
        hr = ole32.CoCreateInstance(
            byref(clsid_system_device_enum),
            None,
            clsctx_inproc_server,
            byref(iid_icreate_dev_enum),
            byref(dev_enum),
        )
        if hr != 0 or not dev_enum:
            return []

        hr_enum = _vcall(
            dev_enum,
            3,
            c_long,
            POINTER(GUID),
            POINTER(c_void_p),
            wt.DWORD,
        )(byref(clsid_video_input), byref(enum_mon), 0)
        # S_FALSE (1) means zero devices in category; non-negative 0 with enum_mon iterates devices.
        if hr_enum != 0 or not enum_mon:
            return []

        idx = 0
        while True:
            mon = c_void_p()
            fetched = c_ulong(0)
            hr_next = _vcall(
                enum_mon,
                3,
                c_long,
                c_ulong,
                POINTER(c_void_p),
                POINTER(c_ulong),
            )(1, byref(mon), byref(fetched))
            if hr_next != 0 or fetched.value == 0 or not mon:
                break
            try:
                bag = c_void_p()
                hr_bag = _vcall(
                    mon,
                    9,
                    c_long,
                    c_void_p,
                    c_void_p,
                    POINTER(GUID),
                    POINTER(c_void_p),
                )(None, None, byref(iid_iproperty_bag), byref(bag))
                props: dict[str, str] = {}
                if hr_bag == 0 and bag:
                    try:
                        for prop_name in ("FriendlyName", "DevicePath"):
                            variant = VARIANT()
                            oleaut32.VariantInit(byref(variant))
                            try:
                                hr_prop = _vcall(
                                    bag,
                                    3,
                                    c_long,
                                    c_wchar_p,
                                    POINTER(VARIANT),
                                    c_void_p,
                                )(prop_name, byref(variant), None)
                                if hr_prop == 0 and variant.vt == vt_bstr and variant.val:
                                    props[prop_name] = ctypes.wstring_at(variant.val)
                            finally:
                                oleaut32.VariantClear(byref(variant))
                    finally:
                        _vcall(bag, 2, c_ulong)()

                friendly = props.get("FriendlyName") or f"Camera {idx}"
                dev_path = props.get("DevicePath") or ""
                key = friendly.casefold()
                dup_ord = name_counts.get(key, 0)
                name_counts[key] = dup_ord + 1
                devices.append(
                    build_camera_device(
                        index=idx,
                        name=friendly,
                        device_path=dev_path,
                        backend="CAP_DSHOW",
                        duplicate_ordinal=dup_ord,
                    )
                )
                idx += 1
            finally:
                _vcall(mon, 2, c_ulong)()
    except Exception as exc:
        logger.warning("DirectShow camera enumeration failed: %s", exc)
        return []
    finally:
        if enum_mon:
            _vcall(enum_mon, 2, c_ulong)()
        if dev_enum:
            _vcall(dev_enum, 2, c_ulong)()
        if should_uninit:
            ole32.CoUninitialize()

    return devices


def _enumerate_posix_devices() -> list[CameraDevice]:
    dev_dir = Path("/dev")
    if not dev_dir.is_dir():
        return []
    nodes = []
    for path in dev_dir.glob("video*"):
        m = re.fullmatch(r"video(\d+)", path.name)
        if m:
            nodes.append((int(m.group(1)), path))
    nodes.sort(key=lambda item: item[0])
    devices = []
    for idx, path in nodes:
        name = path.name
        sys_name = Path("/sys/class/video4linux") / path.name / "name"
        if sys_name.is_file():
            try:
                name = sys_name.read_text(encoding="utf-8", errors="ignore").strip() or path.name
            except OSError:
                pass
        devices.append(
            build_camera_device(
                index=idx,
                name=name,
                device_path=str(path),
                backend="CAP_V4L2",
            )
        )
    return devices


def coerce_camera_devices(items: Iterable[CameraDevice | dict]) -> list[CameraDevice]:
    """Normalize injected test or serialized camera dicts into CameraDevice objects."""
    result: list[CameraDevice] = []
    for item in items:
        if isinstance(item, CameraDevice):
            result.append(item)
        elif isinstance(item, dict):
            idx = int(item.get("index", 0))
            name = str(item.get("name", f"Camera {idx}"))
            path = str(item.get("device_path", item.get("device_id", "")))
            dev = build_camera_device(
                index=idx,
                name=name,
                device_path=path,
                backend=item.get("backend"),
            )
            if "device_id" in item and item["device_id"]:
                dev_id = str(item["device_id"]).strip().lower()
                is_virt = bool(item.get("is_virtual", dev.is_virtual))
                kind = str(item.get("kind", "virtual" if is_virt else "physical"))
                inst = str(item.get("instance_key", dev.instance_key or extract_instance_key(dev_id)))
                dev = CameraDevice(
                    index=idx,
                    name=dev.name,
                    device_id=dev_id,
                    device_path=dev.device_path,
                    instance_key=inst,
                    backend=dev.backend,
                    kind=kind,
                    is_virtual=is_virt,
                )
            result.append(dev)
    return result


def enumerate_cameras(enumerator: Optional[Callable[[], Iterable[CameraDevice | dict]]] = None) -> list[CameraDevice]:
    """Enumerate available video input devices using injected or OS backend."""
    if enumerator is not None:
        return coerce_camera_devices(enumerator())
    if sys.platform == "win32":
        return enumerate_dshow_devices()
    return _enumerate_posix_devices()


def choose_default_camera(devices: list[CameraDevice]) -> Optional[CameraDevice]:
    """Choose default camera: physical devices first by index, virtual only as fallback."""
    if not devices:
        return None
    physical = [d for d in devices if not d.is_virtual]
    if physical:
        return min(physical, key=lambda d: d.index)
    return min(devices, key=lambda d: d.index)


def selector_from_fingerprint(fingerprint: Optional[dict]) -> Optional[dict]:
    """Extract an explicit camera selector from a persisted fingerprint, if present.

    Legacy fingerprints that only store ``{"camera_id": 0, ...}`` without device
    identity or ``selected_by_user`` return None so physical auto-selection can
    upgrade the default safely.
    """
    if not isinstance(fingerprint, dict):
        return None
    device_id = str(fingerprint.get("device_id") or "").strip().lower()
    instance_key = str(fingerprint.get("instance_key") or "").strip().lower()
    name = str(fingerprint.get("camera_name") or fingerprint.get("name") or "").strip()
    selected_by_user = bool(fingerprint.get("selected_by_user"))
    if not (device_id or instance_key or name or selected_by_user):
        return None
    sel: dict = {}
    if device_id:
        sel["device_id"] = device_id
    if instance_key:
        sel["instance_key"] = instance_key
    if name:
        sel["name"] = name
    if fingerprint.get("camera_id") is not None:
        sel["index"] = int(fingerprint["camera_id"])
    sel["selected_by_user"] = selected_by_user
    return sel


def resolve_camera(
    devices: list[CameraDevice],
    *,
    selector: Optional[dict] = None,
    preferred_index: Optional[int] = None,
    explicit_index: bool = False,
) -> CameraResolution:
    """Resolve desired selector or explicit index onto a live enumerated CameraDevice.

    Matching precedence for explicit selectors:
      1. Exact ``device_id`` (case-insensitive)
      2. Hardware ``instance_key`` (handles GUID surface differences across APIs)
      3. Case-insensitive friendly ``name`` (disambiguated by ``index`` if multiple)
      -> If none match: fails explicitly with CAMERA_NOT_FOUND (never silent fallback).
    """
    if selector:
        want_id = str(selector.get("device_id") or "").strip().lower()
        want_inst = str(selector.get("instance_key") or "").strip().lower()
        want_name = str(selector.get("name") or selector.get("camera_name") or "").strip()
        want_idx = selector.get("index")

        if want_id:
            for dev in devices:
                if dev.device_id.lower() == want_id:
                    return CameraResolution(index=dev.index, device=dev, matched_by="device_id")
        if want_inst:
            for dev in devices:
                if dev.instance_key and dev.instance_key.lower() == want_inst:
                    return CameraResolution(index=dev.index, device=dev, matched_by="instance_key")
        if want_name:
            name_matches = [d for d in devices if d.name.casefold() == want_name.casefold()]
            if len(name_matches) == 1:
                dev = name_matches[0]
                return CameraResolution(index=dev.index, device=dev, matched_by="name")
            if len(name_matches) > 1:
                if want_idx is not None:
                    for dev in name_matches:
                        if dev.index == int(want_idx):
                            return CameraResolution(index=dev.index, device=dev, matched_by="name")
                dev = min(name_matches, key=lambda d: d.index)
                return CameraResolution(index=dev.index, device=dev, matched_by="name")
        if not (want_id or want_inst or want_name) and want_idx is not None:
            for dev in devices:
                if dev.index == int(want_idx):
                    return CameraResolution(index=dev.index, device=dev, matched_by="index")

        label = want_name or want_id or want_inst or f"#{want_idx}"
        available = ", ".join(d.label for d in devices) if devices else "none"
        return CameraResolution(
            index=None,
            device=None,
            error_code="CAMERA_NOT_FOUND",
            error_detail=(
                f"Selected camera '{label}' was not found "
                f"(connected devices: {available}). Select another camera and click Retry."
            ),
        )

    if explicit_index and preferred_index is not None:
        for dev in devices:
            if dev.index == int(preferred_index):
                return CameraResolution(index=dev.index, device=dev, matched_by="index")
        available = ", ".join(d.label for d in devices) if devices else "none"
        return CameraResolution(
            index=None,
            device=None,
            error_code="CAMERA_NOT_FOUND",
            error_detail=(
                f"Requested camera index #{preferred_index} was not found "
                f"(connected devices: {available}). Select another camera and click Retry."
            ),
        )

    chosen = choose_default_camera(devices)
    if chosen is not None:
        reason = "auto_virtual" if chosen.is_virtual else "auto_physical"
        return CameraResolution(index=chosen.index, device=chosen, matched_by=reason)

    return CameraResolution(
        index=None,
        device=None,
        error_code="CAMERA_NOT_FOUND",
        error_detail="No camera devices were detected. Connect or enable a webcam and click Refresh.",
    )
