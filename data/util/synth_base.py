"""Simple helpers for synthetic image backgrounds and random text."""

from __future__ import annotations

import random
from typing import Tuple

from PIL import Image


def rand_bg_color() -> Tuple[int, int, int]:
    """Random background color."""
    return (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255),
    )


def solid_bg(w: int, h: int) -> Image.Image:
    """Generate a solid background image."""
    return Image.new("RGB", (w, h), rand_bg_color())


def rand_text(alphabet: list[str], l_min: int, l_max: int) -> str:
    """Generate a random text string for CAPTCHA."""
    length = random.randint(l_min, l_max)
    return "".join(random.choice(alphabet) for _ in range(length))


__all__ = ["rand_bg_color", "solid_bg", "rand_text"]
