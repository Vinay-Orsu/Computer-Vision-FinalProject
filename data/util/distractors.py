"""Distractor layers drawn on RGBA images."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .fonts import render_glyph
from .rng import GLOBAL_RNG
from .transforms import Transform


class LineDistractors(Transform):
    """Draw random straight lines on an RGBA image as distractors.

    Args:
        count_range: inclusive number of lines to draw
        width_range: inclusive line width in pixels (>= 1)
        alpha_range: inclusive alpha 0..255
        line_length_range: inclusive pixel length of each line
        p: probability of applying the transform
    """

    def __init__(self, count_range: Tuple[int, int], width_range: Tuple[int, int], alpha_range: Tuple[int, int], line_length_range: Tuple[int, int], p: float = 1.0):
        super().__init__(p)
        self.count_range = count_range
        self.width_range = width_range
        self.alpha_range = alpha_range
        self.line_length_range = line_length_range

    def __call__(self, img_rgba: Image.Image) -> Image.Image:
        w, h = img_rgba.size
        if w == 0 or h == 0:
            return img_rgba

        n = GLOBAL_RNG.integers(self.count_range[0], self.count_range[1] + 1)
        if n <= 0:
            return img_rgba

        x0 = GLOBAL_RNG.integers(0, w, size=n)
        y0 = GLOBAL_RNG.integers(0, h, size=n)

        angles = GLOBAL_RNG.random(n) * (2.0 * math.pi)
        lengths = GLOBAL_RNG.integers(self.line_length_range[0], self.line_length_range[1] + 1, size=n)

        x1 = (x0 + np.cos(angles) * lengths).astype(np.int32)
        y1 = (y0 + np.sin(angles) * lengths).astype(np.int32)
        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)

        widths = GLOBAL_RNG.integers(self.width_range[0], self.width_range[1] + 1, size=n)
        widths = np.maximum(widths, 1)

        rgb = GLOBAL_RNG.integers(0, 256, size=(n, 3), dtype=np.uint8)
        alpha = GLOBAL_RNG.integers(self.alpha_range[0], self.alpha_range[1] + 1, size=n, dtype=np.uint8)

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for i in range(n):
            draw.line((int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i])), fill=(int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2]), int(alpha[i]),), width=int(widths[i]), )

        img_rgba.alpha_composite(overlay)
        return img_rgba


class CircleDistractors(Transform):
    """
    Draw random circles on the image as distractors.

    Args:
        count_range: inclusive number of circles to draw
        radius_range: inclusive radius of each circle
        p: probability of applying the transform
    """

    def __init__(self, count_range: Tuple[int, int], radius_range: Tuple[int, int], p: float = 1.0):
        super().__init__(p)
        self.count_range = count_range
        self.radius_range = radius_range

    def __call__(self, img_rgba: Image.Image) -> Image.Image:
        img_w, img_h = img_rgba.size
        overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        for _ in range(random.randint(*self.count_range)):
            r = random.randint(*self.radius_range)
            x, y = random.randint(-r, img_w + r), random.randint(-r, img_h + r)
            bbox = [x - r, y - r, x + r, y + r]
            col = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255), random.randint(80, 160),)
            d.ellipse(bbox, fill=col)
        img_rgba.alpha_composite(overlay)
        return img_rgba


class SymbolDistractors(Transform):
    """
    Draw random symbol distractors on the image.

    Args:
        count_range: inclusive number of symbols to draw
        font_pool: list of font paths to use for rendering symbols
        chars: list of characters to use as symbols
        rot_deg: maximum rotation angle for symbols
        shear_max: maximum shear distortion for symbols
        alpha_range: inclusive alpha range for symbol transparency
        p: probability of applying the transform
    """

    def __init__(self, count_range: Tuple[int, int], font_pool: List[str], chars: List[str], rot_deg: float, shear_max: float, alpha_range: Tuple[int, int] = (160, 255), p: float = 1.0):
        super().__init__(p)
        self.count_range = count_range
        self.font_pool = font_pool
        self.chars = chars
        self.rot_deg = rot_deg
        self.shear_max = shear_max
        self.alpha_range = alpha_range

    def __call__(self, img_rgba: Image.Image) -> Image.Image:
        img_w, img_h = img_rgba.size
        count = random.randint(*self.count_range)
        chars = random.choices(self.chars, k=count)

        for char in chars:
            glyph, _ = render_glyph(char, img_h, rot_deg=self.rot_deg, shear_max=self.shear_max, font_pool=self.font_pool, alpha=random.randint(*self.alpha_range))
            gw, gh = glyph.size
            x = random.randint(-gw // 2, img_w - 1)
            y = random.randint(-gh // 2, img_h - 1)
            img_rgba.alpha_composite(glyph, (x, y))

        return img_rgba


__all__ = ["LineDistractors", "CircleDistractors", "SymbolDistractors"]
