"""Font loading and glyph rendering helpers."""

from __future__ import annotations

import random
from functools import lru_cache
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont

from .geometry import rect_corners, rotate_points, shear_points


@lru_cache(maxsize=2048)
def _load_ttf(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def try_font(
    size: int, pool: List[str]
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a font from the pool, falling back to default if empty."""
    if not pool:
        return ImageFont.load_default()
    choice = random.choice(pool)
    return _load_ttf(choice, size)


def render_glyph(
    ch: str,
    canvas_h: int,
    *,
    rot_deg: float,
    shear_max: float,
    font_pool: List[str],
    min_size: float = 0.1,
    max_size: float = 0.7,
    alpha: int = 255,
) -> Tuple[Image.Image, List[Tuple[float, float]]]:
    """Render a single glyph with random rotation and shear.

    Returns (RGBA glyph image, oriented polygon corners in glyph coordinates).
    """
    size = random.randint(int(min_size * canvas_h), int(max_size * canvas_h))
    font = try_font(size, font_pool)

    # measure
    tmp = Image.new("L", (1, 1), 0)
    dtmp = ImageDraw.Draw(tmp)
    x0, y0, x1, y1 = dtmp.textbbox((0, 0), ch, font=font)
    w, h = max(1, x1 - x0), max(1, y1 - y0)

    pad = 8
    mask_w = int(w + 2 * pad)
    mask_h = int(h + 2 * pad)
    mask = Image.new("L", (mask_w, mask_h), 0)
    dm = ImageDraw.Draw(mask)
    dm.text((pad - x0, pad - y0), ch, fill=255, font=font)

    glyph = Image.new(
        "RGBA",
        mask.size,
        (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            alpha,
        ),
    )
    glyph.putalpha(mask)

    kx = random.uniform(-shear_max, shear_max)
    angle = random.uniform(-rot_deg, rot_deg)

    # oriented corners (simulate transforms)
    corners = rect_corners(glyph.width, glyph.height)
    corners = shear_points(corners, kx)
    sh_min, sh_max = corners.min(axis=0), corners.max(axis=0)
    corners -= sh_min
    center = 0.5 * (sh_max - sh_min)
    corners = rotate_points(corners, angle, center)
    rot_min = corners.min(axis=0)
    corners -= rot_min
    oriented_poly = [(float(x), float(y)) for x, y in corners]

    glyph = glyph.transform(
        glyph.size,
        Image.Transform.AFFINE,
        (1.0, kx, 0.0, 0.0, 1.0, 0.0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(0, 0, 0, 0),
    ).rotate(
        angle,
        expand=True,
        resample=Image.Resampling.BICUBIC,
        fillcolor=(0, 0, 0, 0),
    )

    return glyph, oriented_poly


__all__ = ["try_font", "render_glyph"]
