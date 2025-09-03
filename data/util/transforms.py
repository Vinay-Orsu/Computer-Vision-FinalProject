"""Transform pipeline primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from PIL import Image

from .rng import GLOBAL_RNG


@dataclass
class Transform:
    """Base class for image transforms."""
    p: float = 1.0  # Application probability

    def __call__(self, img: Image.Image) -> Image.Image:  # pragma: no cover
        return img


class Compose:
    """Compose several transforms together."""

    def __init__(self, transforms: List[Transform]):
        self.transforms = transforms

    def __call__(self, img: Image.Image) -> Image.Image:
        rng = GLOBAL_RNG
        for t in self.transforms:
            if float(rng.random()) < getattr(t, "p", 1.0):
                img = t(img)
        return img


__all__ = ["Transform", "Compose"]
