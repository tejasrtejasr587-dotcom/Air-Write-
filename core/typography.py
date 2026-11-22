"""Typography engine and layout cache for Dual-View."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class FontInfo:
    family: str
    filename: str
    license_status: str  # e.g. "not verified", "OFL-1.1"
    is_variable: bool = False
    weight: int = 400


# Bundled font definitions with verified OFL-1.1 licenses
FONT_CANDIDATES: Tuple[FontInfo, ...] = (
    FontInfo(
        family="Caveat",
        filename="Caveat[wght].ttf",
        license_status="OFL-1.1",
        is_variable=True,
        weight=400,
    ),
    FontInfo(
        family="Lato",
        filename="Lato-Regular.ttf",
        license_status="OFL-1.1",
        is_variable=False,
        weight=400,
    ),
    FontInfo(
        family="Open Sans",
        filename="OpenSans[wdth,wght].ttf",
        license_status="OFL-1.1",
        is_variable=True,
        weight=400,
    ),
)


@dataclass(frozen=True)
class TypographyConfig:
    font_family: str = "Caveat"
    fallback_family: str = "sans-serif"
    tracking_min_em: float = -0.04
    tracking_max_em: float = 0.25
    alignment: str = "center"  # "left" | "center"
    confidence_threshold: float = 0.75
    overlay_ink_opacity: float = 0.35
    reference_font_px: float = 200.0
    box_margin_px: float = 4.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "font_family": self.font_family,
            "fallback_family": self.fallback_family,
            "tracking_min_em": self.tracking_min_em,
            "tracking_max_em": self.tracking_max_em,
            "alignment": self.alignment,
            "confidence_threshold": self.confidence_threshold,
            "overlay_ink_opacity": self.overlay_ink_opacity,
            "reference_font_px": self.reference_font_px,
            "box_margin_px": self.box_margin_px,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TypographyConfig:
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in fields})


@dataclass(frozen=True)
class LayoutResult:
    word_id: int
    text: str
    font_family: str
    font_px: float
    tracking_px: float
    offset_x: float  # offset from word.bbox[0]
    baseline_y: float
    total_width: float
    clipped: bool


def compute_font_pixel_size(
    target_x_height_px: float,
    reference_x_height_px: float,
    reference_font_px: float = 200.0,
) -> float:
    """Size: font_px = x_height_px / (ref_x_height / ref_px)"""
    if reference_x_height_px <= 0 or reference_font_px <= 0:
        return target_x_height_px
    ratio = reference_x_height_px / reference_font_px
    return target_x_height_px / ratio


def compute_tracking_and_offset(
    text: str,
    natural_advance_px: float,
    ink_width_px: float,
    font_px: float,
    config: TypographyConfig,
) -> Tuple[float, float, float, bool]:
    """Width policy inside the fixed word box.
    natural_adv = advance of the text at the final pixel size (computed after sizing).
    gap = ink_width_px - natural_adv. tracking = gap / max(1, n_chars - 1) when n_chars > 1.
    Clamp tracking to [-0.04 em, +0.25 em] (config).
    If the text is still narrower, align it (config: left | center) inside the box.
    If wider, keep the clamped tracking and let the text extend, clipped to the box plus a small margin.
    A single-character word uses no tracking and is centered.

    Returns: (tracking_px, offset_x, total_width, clipped)
    """
    n_chars = len(text)
    if n_chars <= 1:
        tracking_px = 0.0
        offset_x = (ink_width_px - natural_advance_px) / 2.0
        total_width = natural_advance_px
        clipped = total_width > (ink_width_px + config.box_margin_px)
        return tracking_px, offset_x, total_width, clipped

    gap = ink_width_px - natural_advance_px
    raw_tracking = gap / (n_chars - 1)

    min_tracking_px = config.tracking_min_em * font_px
    max_tracking_px = config.tracking_max_em * font_px

    clamped_tracking = max(min_tracking_px, min(raw_tracking, max_tracking_px))
    total_width = natural_advance_px + clamped_tracking * (n_chars - 1)

    if total_width < ink_width_px:
        if config.alignment == "center":
            offset_x = (ink_width_px - total_width) / 2.0
        else:
            offset_x = 0.0
        clipped = False
    else:
        offset_x = 0.0
        clipped = total_width > (ink_width_px + config.box_margin_px)

    return clamped_tracking, offset_x, total_width, clipped


@dataclass(frozen=True)
class LayoutCacheKey:
    word_id: int
    text: str
    font: str
    x_height_px: float
    ink_width_px: float


class TypographyLayoutCache:
    """Layout cache keyed by (word_id, text, font, x_height_px, ink_width_px).
    Invalidate on change only. A paint or a view toggle must be a cache lookup plus a draw call.
    """

    def __init__(self):
        self._cache: Dict[LayoutCacheKey, LayoutResult] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: LayoutCacheKey) -> Optional[LayoutResult]:
        res = self._cache.get(key)
        if res is not None:
            self.hits += 1
            return res
        self.misses += 1
        return None

    def put(self, key: LayoutCacheKey, value: LayoutResult) -> None:
        self._cache[key] = value

    def invalidate(self, word_id: Optional[int] = None) -> None:
        if word_id is None:
            self._cache.clear()
        else:
            to_del = [k for k in self._cache if k.word_id == word_id]
            for k in to_del:
                del self._cache[k]


def list_available_fonts(fonts_dir: Path) -> List[FontInfo]:
    """Scan assets/fonts/ directory and match against FONT_CANDIDATES."""
    available = []
    if not fonts_dir.is_dir():
        return available
    for candidate in FONT_CANDIDATES:
        font_path = fonts_dir / candidate.filename
        if font_path.exists():
            available.append(candidate)
    return available
