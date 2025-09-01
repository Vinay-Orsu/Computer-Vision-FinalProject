"""Geometry helpers for glyph rendering and annotation math."""

from __future__ import annotations

import math
import numpy as np
from typing import Iterable


def rect_corners(w: int, h: int) -> np.ndarray:
    """Return corners of rectangle with width w and height h."""
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def rotate_points(
    points: np.ndarray, angle_deg: float, center: Iterable[float]
) -> np.ndarray:
    """Rotate 2D points by angle (degrees) around center."""
    th = math.radians(angle_deg)
    rot = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]],
        dtype=np.float32,
    )
    return (points - center) @ rot.T + center


def shear_points(points: np.ndarray, kx: float) -> np.ndarray:
    """Apply x-shear to 2D points."""
    return points @ np.array([[1.0, kx], [0.0, 1.0]], dtype=np.float32).T


__all__ = ["rect_corners", "rotate_points", "shear_points"]
