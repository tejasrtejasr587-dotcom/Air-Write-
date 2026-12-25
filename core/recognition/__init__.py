"""Pure-NumPy aspect-preserving character features & dual-stream personal recognizer."""
from .features import (
    DEFAULT_RESAMPLE_N,
    RASTER_SIZE,
    CharacterFeatures,
    extract_character_features,
    extract_global_geometry,
    extract_kinematic_sequence,
    normalize_aspect_preserving,
    rasterize_ink_32x32,
    resample_arc_length,
)
from .personal_predictor import (
    PersonalPredictor,
    banded_dtw_distance,
    build_default_templates,
)

__all__ = [
    "DEFAULT_RESAMPLE_N",
    "RASTER_SIZE",
    "CharacterFeatures",
    "PersonalPredictor",
    "banded_dtw_distance",
    "build_default_templates",
    "extract_character_features",
    "extract_global_geometry",
    "extract_kinematic_sequence",
    "normalize_aspect_preserving",
    "rasterize_ink_32x32",
    "resample_arc_length",
]
