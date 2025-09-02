"""Utility module for dataset generation and augmentation"""

from __future__ import annotations
from typing import TYPE_CHECKING
from importlib import import_module

__all__ = [
    # randomness
    "set_seed",
    # data structures
    "Sample",
    # IO / paths
    "images_dir",
    "labels_path",
    "load_labels",
    "resolve_image_path",
    # synth basics
    "rand_bg_color",
    "solid_bg",
    "rand_text",
    # geometry / fonts / rendering
    "rect_corners",
    "rotate_points",
    "shear_points",
    "try_font",
    "render_glyph",
    "annotation_from_poly",
    # transforms
    "Transform",
    "Compose",
    "LineDistractors",
    "CircleDistractors",
    "SymbolDistractors",
    # degradations
    "Noise",
    "Blur",
    "Jitter",
]

# Make type checkers/IDEs see real symbols (signatures & docstrings).
if TYPE_CHECKING:
    from .rng import set_seed
    from .structures import Sample
    from .data_io import (
        images_dir,
        labels_path,
        load_labels,
        resolve_image_path,
    )
    from .synth_base import rand_bg_color, solid_bg, rand_text
    from .fonts import render_glyph, try_font
    from .geometry import rect_corners, rotate_points, shear_points
    from .annotations import annotation_from_poly
    from .transforms import Transform, Compose
    from .distractors import (
        LineDistractors,
        CircleDistractors,
        SymbolDistractors,
    )
    from .degradations import Noise, Blur, Jitter

# Lazy runtime loader that preserves docstrings and caches results.
_attr_to_module = {
    # randomness
    "set_seed": ".rng",
    # data structures
    "Sample": ".structures",
    # IO / paths
    "images_dir": ".data_io",
    "labels_path": ".data_io",
    "load_labels": ".data_io",
    "resolve_image_path": ".data_io",
    # synth basics
    "rand_bg_color": ".synth_base",
    "solid_bg": ".synth_base",
    "rand_text": ".synth_base",
    # geometry / fonts / rendering
    "rect_corners": ".geometry",
    "rotate_points": ".geometry",
    "shear_points": ".geometry",
    "try_font": ".fonts",
    "render_glyph": ".fonts",
    "annotation_from_poly": ".annotations",
    # transforms
    "Transform": ".transforms",
    "Compose": ".transforms",
    "LineDistractors": ".distractors",
    "CircleDistractors": ".distractors",
    "SymbolDistractors": ".distractors",
    # degradations
    "Noise": ".degradations",
    "Blur": ".degradations",
    "Jitter": ".degradations",
}


def __getattr__(name: str):
    try:
        modname = _attr_to_module[name]
    except KeyError as e:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from e

    mod = import_module(__name__ + modname)
    obj = getattr(mod, name)
    globals()[name] = obj  # cache so future lookups are fast
    return obj


def __dir__():
    # Show public API plus any already-loaded names
    return sorted(set(__all__) | set(globals().keys()))
