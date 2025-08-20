"""Generate synthetic CAPTCHAS (train/test JPG; train/val labels.json)."""

from __future__ import annotations
import json
import math
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DATASET_ROOT = Path("./data/synth_dataset")
PART = "part1"
NUM_TRAIN = 5
NUM_TEST = 5
NUM_VAL = 5

ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CHAR_TO_CATID = {
    c: (int(c) if c.isdigit() else 10 + (ord(c) - ord("A"))) for c in ALPHABET
}

DEFAULT_HEIGHT = 160
DEFAULT_WIDTH_PER_CHAR = 90
L_MIN, L_MAX = 3, 8
ROT_DEG, SHEAR_MAX, MARGIN_PX = 45, 0.30, 6


def rand_bg_color():
    """Generate a random background color."""
    return tuple(random.randint(0, 255) for _ in range(3))


def rand_text():
    """Generate a random string of length L with characters from ALPHABET."""
    L = random.randint(L_MIN, L_MAX)
    return "".join(random.choice(ALPHABET) for _ in range(L))


def compute_canvas_size(L, height=DEFAULT_HEIGHT):
    """Compute the canvas size based on the number of characters L."""
    return height, int(max(320, min(L * DEFAULT_WIDTH_PER_CHAR, 832)))


def rect_corners(w, h):
    """Compute the corners of a rectangle."""
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def rotate_points(points, angle, center):
    """Rotate points around a center by a given angle."""
    theta = math.radians(angle)
    R = np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float32,
    )
    return (points - center) @ R.T + center


def shear_points(points, kx):
    """Shear points horizontally by a factor kx."""
    return points @ np.array([[1.0, kx], [0.0, 1.0]], dtype=np.float32).T


def try_font(size) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a TrueType font, falling back to default if it fails."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_glyph(ch, canvas_h):
    """Render a single glyph (character) onto a canvas."""
    size = random.randint(int(0.5 * canvas_h), int(0.8 * canvas_h))
    font = try_font(size)

    # Measure text via textbbox (works for both FreeType and default fonts)
    tmp_img = Image.new("L", (1, 1), 0)
    tmp_draw = ImageDraw.Draw(tmp_img)
    x0, y0, x1, y1 = tmp_draw.textbbox((0, 0), ch, font=font)
    w, h = max(1, x1 - x0), max(1, y1 - y0)

    # Create a padded mask for the glyph
    pad = 8
    mask = Image.new("L", (int(w + 2 * pad), int(h + 2 * pad)), 0)
    d = ImageDraw.Draw(mask)
    d.text((pad - x0, pad - y0), ch, fill=255, font=font)

    # Solid color RGBA + apply mask as alpha (avoid putalpha(None) bug)
    color = (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255),
        255,
    )
    glyph_rgba = Image.new("RGBA", mask.size, color)
    glyph_rgba.putalpha(mask)

    # Random shear + rotation
    kx = random.uniform(-SHEAR_MAX, SHEAR_MAX)
    angle = random.uniform(-ROT_DEG, ROT_DEG)

    # Track oriented rectangle corners (simulate same transforms)
    corners = rect_corners(glyph_rgba.width, glyph_rgba.height)
    corners = shear_points(corners, kx)
    sh_min = corners.min(axis=0)
    sh_max = corners.max(axis=0)
    corners -= sh_min
    center = 0.5 * (sh_max - sh_min)
    corners = rotate_points(corners, angle, center)
    rot_min = corners.min(axis=0)
    corners -= rot_min
    oriented_poly = [(float(x), float(y)) for x, y in corners]

    # Apply the same transforms to the actual image
    glyph_rgba = glyph_rgba.transform(
        glyph_rgba.size,
        Image.Transform.AFFINE,
        (1.0, kx, 0.0, 0.0, 1.0, 0.0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(0, 0, 0, 0),
    )
    glyph_rgba = glyph_rgba.rotate(
        angle,
        expand=True,
        resample=Image.Resampling.BICUBIC,
        fillcolor=(0, 0, 0, 0),
    )

    return glyph_rgba, oriented_poly


def make_captcha(text, H, W):
    """Create a CAPTCHA image with the given text."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    win_w = W / len(text)
    placements = []
    for i, ch in enumerate(text):
        glyph, poly = render_glyph(ch, H)
        _, gh = glyph.size
        x = int(i * win_w + random.randint(-MARGIN_PX, MARGIN_PX))
        y = int(random.randint(-MARGIN_PX, max(0, H - gh)))
        canvas.alpha_composite(glyph, (x, y))
        poly_abs = [(px + x, py + y) for px, py in poly]
        xs, ys = zip(*poly_abs)
        placements.append(
            {
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "oriented_bbox": [float(v) for p in poly_abs for v in p],
                "category_id": CHAR_TO_CATID[ch],
            }
        )
    bg = Image.new("RGB", (W, H), rand_bg_color())
    out = bg.convert("RGBA")
    out.alpha_composite(canvas)
    return out.convert("RGB"), placements


def gen_dataset():
    """Generate a dataset of CAPTCHA images."""
    root = DATASET_ROOT / PART
    for split in ("train", "test", "val"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)

    def id_str(i):
        return f"{i:06d}"

    # TRAIN + labels.json
    train_labels = []
    for i in range(1, NUM_TRAIN + 1):
        text = rand_text()
        H, W = compute_canvas_size(len(text))
        img, anns = make_captcha(text, H, W)
        image_id = id_str(i)
        img.save(root / "train" / "images" / f"{image_id}.png", quality=95)
        train_labels.append(
            {
                "height": H,
                "width": W,
                "image_id": image_id,
                "captcha_string": text,
                "annotations": anns,
            }
        )
    with open(root / "train" / "labels.json", "w", encoding="utf-8") as f:
        json.dump(train_labels, f, indent=4)

    # TEST (no labels.json requested)
    for i in range(1, NUM_TEST + 1):
        text = rand_text()
        H, W = compute_canvas_size(len(text))
        img, _ = make_captcha(text, H, W)
        img.save(root / "test" / "images" / f"{id_str(i)}.png", quality=95)

    # VAL + labels.json
    val_labels = []
    for i in range(1, NUM_VAL + 1):
        text = rand_text()
        H, W = compute_canvas_size(len(text))
        img, anns = make_captcha(text, H, W)
        image_id = id_str(i)
        img.save(root / "val" / "images" / f"{image_id}.png")
        val_labels.append(
            {
                "height": H,
                "width": W,
                "image_id": image_id,
                "captcha_string": text,
                "annotations": anns,
            }
        )
    with open(root / "val" / "labels.json", "w", encoding="utf-8") as f:
        json.dump(val_labels, f, indent=4)

    print("Done generating dataset under", root)


if __name__ == "__main__":
    gen_dataset()
