"""Utils for synthetic dataset generation."""

from __future__ import annotations
import json
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Sample:
    """Container for a single labeled sample + resolved image path."""
    height: int
    width: int
    image_id: str
    captcha_string: str
    annotations: List[Dict[str, Any]]
    image_path: Path

    def as_dict(self) -> Dict[str, Any]:
        """Return a plain dict (useful for serialization)."""
        return {
            "height": self.height,
            "width": self.width,
            "image_id": self.image_id,
            "captcha_string": self.captcha_string,
            "annotations": self.annotations,
            "image_path": str(self.image_path),
        }


def labels_path(dataset_root: Path, part: str, split: str) -> Path:
    """Path to labels.json for given dataset part and split."""
    return dataset_root / part / split / "labels.json"


def images_dir(dataset_root: Path, part: str, split: str) -> Path:
    """Path to images/ directory for given dataset part and split."""
    return dataset_root / part / split / "images"


def load_labels(labels_file: Path) -> List[Dict[str, Any]]:
    """Load and validate labels.json file."""
    if not labels_file.exists():
        raise FileNotFoundError(f"labels.json not found at: {labels_file}")
    try:
        with labels_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON at {labels_file}: {e}") from e

    if not isinstance(data, list):
        raise ValueError(
            "labels.json is expected to be a JSON array of entries."
        )
    if len(data) == 0:
        raise ValueError("labels.json appears to be empty.")
    return data


def resolve_image_path(images_dir_path: Path, image_id: str) -> Path:
    """Resolve image path for given image_id, ensuring it exists."""
    img_path = images_dir_path / f"{image_id}.png"
    if not img_path.exists():
        # Provide a clearer error so users can fix pathing issues quickly.
        raise FileNotFoundError(
            f"Image not found for image_id '{image_id}': {img_path}"
        )
    return img_path.resolve()


def set_seed(seed: int | None):
    """Set random seed for reproducibility."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)


def rand_bg_color():
    """Random background color."""
    return tuple(random.randint(0, 255) for _ in range(3))


def solid_bg(w, h):
    """Generate a solid background image."""
    return Image.new("RGB", (w, h), rand_bg_color())


def rand_text():
    """ Generate a random text string for CAPTCHA."""
    alphabet = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    l_min, l_max = 3, 8
    L = random.randint(l_min, l_max)
    return "".join(random.choice(alphabet) for _ in range(L))


def rect_corners(w, h):
    """ Get corners of a rectangle of width w and height h. """
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def rotate_points(points, angle, center):
    """Rotate a set of points around a center point."""
    th = math.radians(angle)
    R = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]],
        dtype=np.float32,
    )
    return (points - center) @ R.T + center


def shear_points(points, kx):
    """Apply shear transformation to a set of points."""
    return points @ np.array([[1.0, kx], [0.0, 1.0]], dtype=np.float32).T


def try_font(size, pool):
    """Try to load a font from the pool, falling back to default."""
    # Try a random font first, then fall back across the pool, then default
    candidates = [random.choice(pool)] + pool
    for fn in candidates:
        try:
            return ImageFont.truetype(fn, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_glyph(ch, canvas_h, *, rot_deg, shear_max, font_pool, alpha=255):
    """Render a single glyph with random rotation and shear."""
    size = random.randint(int(0.5 * canvas_h), int(0.8 * canvas_h))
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
