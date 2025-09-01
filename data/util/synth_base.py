"""Simple helpers for synthetic image backgrounds and random text."""

from __future__ import annotations

import random
from typing import Tuple
from PIL import Image


def rand_bg_color() -> Tuple[int, int, int]:
    """Random background color."""
    return tuple(random.randint(0, 255) for _ in range(3))


def solid_bg(w: int, h: int) -> Image.Image:
    """Generate a solid background image."""
    return Image.new("RGB", (w, h), rand_bg_color())


def rand_text() -> str:
    """Generate a random text string for CAPTCHA."""
    alphabet = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    l_min, l_max = 3, 7
    length = random.randint(l_min, l_max)
    return "".join(random.choice(alphabet) for _ in range(length))


__all__ = ["rand_bg_color", "solid_bg", "rand_text"]
