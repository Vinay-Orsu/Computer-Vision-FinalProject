"""Utility package split from the old data/util.py.

This package re-exports the previous public API to remain backward compatible
with imports like:

    from util import ...            # when running from data/
    from data.util import ...       # when importing from project root

"""

from importlib import import_module as _import_module

_rng = _import_module(__name__ + ".rng")
_structures = _import_module(__name__ + ".structures")
_data_io = _import_module(__name__ + ".data_io")
_synth_base = _import_module(__name__ + ".synth_base")
_fonts = _import_module(__name__ + ".fonts")
_geometry = _import_module(__name__ + ".geometry")
_annotations = _import_module(__name__ + ".annotations")
_transforms = _import_module(__name__ + ".transforms")
_distractors = _import_module(__name__ + ".distractors")
_degradations = _import_module(__name__ + ".degradations")

set_seed = _rng.set_seed
Sample = _structures.Sample
images_dir = _data_io.images_dir
labels_path = _data_io.labels_path
load_labels = _data_io.load_labels
resolve_image_path = _data_io.resolve_image_path
rand_bg_color = _synth_base.rand_bg_color
solid_bg = _synth_base.solid_bg
rand_text = _synth_base.rand_text
render_glyph = _fonts.render_glyph
try_font = _fonts.try_font
rect_corners = _geometry.rect_corners
rotate_points = _geometry.rotate_points
shear_points = _geometry.shear_points
annotation_from_poly = _annotations.annotation_from_poly
Transform = _transforms.Transform
Compose = _transforms.Compose
LineDistractors = _distractors.LineDistractors
CircleDistractors = _distractors.CircleDistractors
SymbolDistractors = _distractors.SymbolDistractors
Noise = _degradations.Noise
Blur = _degradations.Blur
Jitter = _degradations.Jitter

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
