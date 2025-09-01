"""Utils for the synth dataset generatation"""

from __future__ import annotations
import json
from dataclasses import dataclass
import math
from functools import cache, lru_cache
from idlelib.browser import file_open
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter


# ---------------------------
# Randomness (single fast RNG)
# ---------------------------
_GLOBAL_RNG: np.random.Generator = np.random.default_rng()

def set_seed(seed: Optional[int]) -> None:
    """Set seed for reproducibility."""
    global _GLOBAL_RNG
    if seed is None:
        return
    _GLOBAL_RNG = np.random.default_rng(seed)
    # Also seed legacy NumPy global if some code still uses it
    np.random.seed(seed)

# Data containers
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



# ---------------------------
# Paths / IO
# ---------------------------

def labels_path(dataset_root: Path, part: str, split: str) -> Path:
    return dataset_root / part / split / "labels.json"


def images_dir(dataset_root: Path, part: str, split: str) -> Path:
    return dataset_root / part / split / "images"


def load_labels(labels_file: Path) -> List[Dict[str, Any]]:
    if not labels_file.exists():
        raise FileNotFoundError(f"labels.json not found at: {labels_file}")
    try:
        with labels_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON at {labels_file}: {e}") from e

    if not isinstance(data, list):
        raise ValueError("labels.json is expected to be a JSON array of entries.")
    if len(data) == 0:
        raise ValueError("labels.json appears to be empty.")
    return data


def resolve_image_path(images_dir: Path, image_id: str) -> Path:
    images_dir = Path(images_dir)
    exact = images_dir / image_id
    if exact.exists():
        return exact

    p = Path(image_id)
    stem, suffix = p.stem, p.suffix.lower()
    file_extensions = (".png", ".jpg", ".jpeg")

    if suffix:
        cand = images_dir / f"{stem}{suffix}"
        if cand.exists():
            return cand
        for ext in file_extensions:
            cand = images_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
    else:
        for ext in file_extensions:
            cand = images_dir / f"{image_id}{ext}"
            if cand.exists():
                return cand

    matches = list(images_dir.glob(stem + ".*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Image not found for image_id '{image_id}': {images_dir / image_id}")


def rand_bg_color():
    #Random background color.
    return tuple(random.randint(0, 255) for _ in range(3))


def solid_bg(w, h):
    #Generate a solid background image.
    return Image.new("RGB", (w, h), rand_bg_color())


def rand_text():
    #Generate a random text string for CAPTCHA.
    alphabet = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    l_min, l_max = 3, 7
    length = random.randint(l_min, l_max)
    return "".join(random.choice(alphabet) for _ in range(length))


# Geometry / font helpers
def rect_corners(w, h):
    #Get corners of a rectangle of width w and height h.
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def rotate_points(points, angle, center):
    #Rotate a set of points around a center point.
    th = math.radians(angle)
    rot_matrix = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]],
        dtype=np.float32,
    )
    return (points - center) @ rot_matrix.T + center


def shear_points(points, kx):
    #Apply shear transformation to a set of points.
    return points @ np.array([[1.0, kx], [0.0, 1.0]], dtype=np.float32).T

# ---------------------------
# Font helpers (cached)
# ---------------------------

@lru_cache(maxsize=2048)
def _load_ttf(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)

def try_font(size: int, pool: List[str]) -> ImageFont.ImageFont:
    # Try a random font first, then the pool. Cache each load.
    # Note: falls back to default if all fail.
    if not pool:
        return ImageFont.load_default()
    # choose order
    order = list(pool)
    _GLOBAL_RNG.shuffle(order)

    for fn in order:
        try:
            return _load_ttf(fn, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_glyph(ch, canvas_h, *, rot_deg, shear_max, font_pool, min_size=0.1, max_size=0.7, alpha=255):
    #Render a single glyph with random rotation and shear.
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


# Label geometry helper
def annotation_from_poly(
    poly: List[Tuple[float, float]], x: int, y: int, category_id: int
) -> Dict:
    #Compute xyxy, center box, and oriented polygon in absolute coords.
    poly_abs = [(px + x, py + y) for px, py in poly]
    xs, ys = zip(*poly_abs)
    xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)
    w_box, h_box = (xmax - xmin), (ymax - ymin)
    xc, yc = (xmin + 0.5 * w_box), (ymin + 0.5 * h_box)
    return {
        "bbox_xyxy": [float(xmin), float(ymin), float(xmax), float(ymax)],
        "bbox_center": [float(xc), float(yc), float(w_box), float(h_box)],
        "oriented_bbox": [float(v) for p in poly_abs for v in p],
        "category_id": category_id,
    }



# ---------------------------
# Transformation pipeline
# ---------------------------

@dataclass
class Transform:
    p: float = 1.0  # Application probability

    def __call__(self, img: Image.Image) -> Image.Image:
        return img


class Compose:
    def __init__(self, transforms: List[Transform]):
        self.transforms = transforms

    def __call__(self, img: Image.Image) -> Image.Image:
        rng = _GLOBAL_RNG
        for t in self.transforms:
            # faster than Python's random.random
            if float(rng.random()) < getattr(t, "p", 1.0):
                img = t(img)
        return img


class LineDistractors(Transform):
    """
    Draw random straight lines on an RGBA image as distractors.

    count_range: inclusive number of lines to draw
    width_range: inclusive line width in pixels (>= 1)
    alpha_range: inclusive alpha 0..255
    line_length_range: inclusive pixel length of each line
    """

    def __init__(
        self,
        count_range: Tuple[int, int],
        width_range: Tuple[int, int],
        alpha_range: Tuple[int, int],
        line_length_range: Tuple[int, int],
        p: float = 1.0,
    ):
        super().__init__(p)
        self.count_range = count_range
        self.width_range = width_range
        self.alpha_range = alpha_range
        self.line_length_range = line_length_range

    def __call__(self, img_rgba: Image.Image) -> Image.Image:
        w, h = img_rgba.size
        if w == 0 or h == 0:
            return img_rgba

        n = _GLOBAL_RNG.integers(self.count_range[0], self.count_range[1] + 1)

        if n <= 0:
            return img_rgba

        # Bulk-generate start points, angles, lengths, widths, colors
        x0 = _GLOBAL_RNG.integers(0, w, size=n)
        y0 = _GLOBAL_RNG.integers(0, h, size=n)

        angles = _GLOBAL_RNG.random(n) * (2.0 * math.pi)
        lengths = _GLOBAL_RNG.integers(self.line_length_range[0], self.line_length_range[1] + 1, size=n)

        x1 = (x0 + np.cos(angles) * lengths).astype(np.int32)
        y1 = (y0 + np.sin(angles) * lengths).astype(np.int32)
        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)

        widths = _GLOBAL_RNG.integers(self.width_range[0], self.width_range[1] + 1, size=n)
        widths = np.maximum(widths, 1)

        rgb = _GLOBAL_RNG.integers(0, 256, size=(n, 3), dtype=np.uint8)
        alpha = _GLOBAL_RNG.integers(self.alpha_range[0], self.alpha_range[1] + 1, size=n, dtype=np.uint8)

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Draw each line. Drawing itself is not vectorized in PIL.
        for i in range(n):
            draw.line(
                (int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i])),
                fill=(int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2]), int(alpha[i])),
                width=int(widths[i]),
            )

        img_rgba.alpha_composite(overlay)
        return img_rgba


class CircleDistractors(Transform):
    #Draw random circles on the image as distractors.

    def __init__(
        self,
        count_range: Tuple[int, int],
        radius_range: Tuple[int, int],
        p: float = 1.0,
    ):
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
            col = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(80, 160),
            )
            d.ellipse(bbox, fill=col)
        img_rgba.alpha_composite(overlay)
        return img_rgba


class SymbolDistractors(Transform):
    #Draw random symbol distractors on the image.

    def __init__(
        self,
        count_range: Tuple[int, int],
        font_pool: List[str],
        chars: List[str],
        rot_deg: float,
        shear_max: float,
        alpha_range: Tuple[int, int] = (160, 255),
        p: float = 1.0,
    ):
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
            glyph, _ = render_glyph(
                char,
                img_h,
                rot_deg=self.rot_deg,
                shear_max=self.shear_max,
                font_pool=self.font_pool,
                alpha=random.randint(*self.alpha_range),
            )
            gw, gh = glyph.size
            x = random.randint(-gw // 2, img_w - 1)
            y = random.randint(-gh // 2, img_h - 1)
            img_rgba.alpha_composite(glyph, (x, y))

        return img_rgba


#  RGB degradation strategies
def _add_image_noise(np_img, gauss_std=None, sp_prob=0.0):
    #Add Gaussian and/or salt & pepper noise to a numpy image array.
    out = np_img.astype(np.float32)
    if gauss_std and gauss_std > 0:
        out += _GLOBAL_RNG.normal(0.0, gauss_std, size=out.shape).astype(np.float32)
    if sp_prob and sp_prob > 0:
        mask = np.random.rand(*out.shape[:2])
        out[mask < (sp_prob / 2)] = 0
        out[(mask >= (sp_prob / 2)) & (mask < sp_prob)] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


class Noise(Transform):
    #Additive Gaussian + optional salt & pepper noise.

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
    #Global contrast/brightness jitter.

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
