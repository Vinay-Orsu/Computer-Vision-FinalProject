"""Image degradations used in the final RGB pipeline."""

from __future__ import annotations

import random
from typing import Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .transforms import Transform
from .rng import GLOBAL_RNG


def _add_image_noise(
    np_img: np.ndarray, gauss_std: float | None = None, sp_prob: float = 0.0
) -> np.ndarray:
    """Add Gaussian and/or salt & pepper noise to a numpy image array."""
    out = np_img.astype(np.float32)
    if gauss_std and gauss_std > 0:
        out += GLOBAL_RNG.normal(0.0, gauss_std, size=out.shape).astype(
            np.float32
        )
    if sp_prob and sp_prob > 0:
        mask = np.random.rand(*out.shape[:2])
        out[mask < (sp_prob / 2)] = 0
        out[(mask >= (sp_prob / 2)) & (mask < sp_prob)] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


class Noise(Transform):
    """Additive Gaussian + optional salt & pepper noise."""

    def __init__(
        self,
        std_range: Tuple[float, float],
        sp_prob: float = 0.0,
        p: float = 1.0,
    ):
        super().__init__(p)
        self.std_range = std_range
        self.sp_prob = sp_prob

    def __call__(self, rgb: Image.Image) -> Image.Image:
        std = random.uniform(*self.std_range)
        return Image.fromarray(
            _add_image_noise(
                np.array(rgb), gauss_std=std, sp_prob=self.sp_prob
            ),
            "RGB",
        )


class Blur(Transform):
    """Gaussian blur."""

    def __init__(self, sigma_range: Tuple[float, float], p: float = 1.0):
        super().__init__(p)
        self.sigma_range = sigma_range

    def __call__(self, rgb: Image.Image) -> Image.Image:
        return rgb.filter(
            ImageFilter.GaussianBlur(radius=random.uniform(*self.sigma_range))
        )


class Jitter(Transform):
    """Global contrast/brightness jitter."""

    def __init__(
        self,
        contrast_range: Tuple[float, float] = (0.9, 1.1),
        brightness_range: Tuple[float, float] = (0.95, 1.05),
        p: float = 1.0,
    ):
        super().__init__(p)
        self.contrast_range = contrast_range
        self.brightness_range = brightness_range

    def __call__(self, rgb: Image.Image) -> Image.Image:
        rgb = ImageEnhance.Contrast(rgb).enhance(
            random.uniform(*self.contrast_range)
        )
        rgb = ImageEnhance.Brightness(rgb).enhance(
            random.uniform(*self.brightness_range)
        )
        return rgb


__all__ = ["Noise", "Blur", "Jitter", "_add_image_noise"]
