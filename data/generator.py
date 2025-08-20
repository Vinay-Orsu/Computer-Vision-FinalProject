"""Generate synthetic CAPTCHAS."""

from __future__ import annotations
import json
import math
import random
from pathlib import Path
import numpy as np
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageEnhance,
)

DATASET_ROOT = Path("./data/synth_dataset")
PART = "part1"
NUM_TRAIN = 5
NUM_TEST = 5
NUM_VAL = 5

ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CHAR_TO_CATID = {
    c: (int(c) if c.isdigit() else 10 + (ord(c) - ord("A"))) for c in ALPHABET
}

DEFAULT_WIDTH_PER_CHAR = 90  # kept for spacing logic, not for canvas size
FIXED_WIDTH = 640
FIXED_HEIGHT = 160

L_MIN, L_MAX = 3, 8
ROT_DEG, SHEAR_MAX, MARGIN_PX = 45, 0.30, 6

FONT_CANDIDATES = [
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "Arial.ttf",
    "Times New Roman.ttf",
]


def rand_bg_color():
    """Generate a random background color."""
    return tuple(random.randint(0, 255) for _ in range(3))


def rand_multicolor_bg(W, H):
    """Generate a simple multi-color background image (RGB)."""
    # 33% chance: horizontal stripes; 33%: vertical gradient; 33% solid color
    randint = random.random()
    if randint < 0.33:
        # Horizontal stripes (3–5 bands)
        bands = random.randint(3, 5)
        band_h = max(1, H // bands)
        bg = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(bg)
        for i in range(bands):
            c = rand_bg_color()
            y0 = i * band_h
            y1 = H if i == bands - 1 else (i + 1) * band_h
            d.rectangle([0, y0, W, y1], fill=c)
        return bg
    elif randint < 0.66:
        # Vertical gradient between two random colors
        c0 = np.array(rand_bg_color(), dtype=np.float32)
        c1 = np.array(rand_bg_color(), dtype=np.float32)
        grad = np.zeros((H, W, 3), dtype=np.uint8)
        for x in range(W):
            t = x / max(1, W - 1)
            col = (1 - t) * c0 + t * c1
            grad[:, x, :] = np.clip(col, 0, 255).astype(np.uint8)
        return Image.fromarray(grad, mode="RGB")
    else:
        # Solid color
        c = rand_bg_color()
        return Image.new("RGB", (W, H), c)


def rand_text():
    """Generate a random string of length L with characters from ALPHABET."""
    L = random.randint(L_MIN, L_MAX)
    return "".join(random.choice(ALPHABET) for _ in range(L))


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


def try_font(
    size, font_name: str | None = None
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a TrueType font, falling back to default if it fails."""
    candidates = [font_name] if font_name else []
    candidates += FONT_CANDIDATES
    for fn in candidates:
        if not fn:
            continue
        try:
            return ImageFont.truetype(fn, size)
        except OSError:
            print(f"Failed to load font: {fn}")
            continue
    # last resort
    return ImageFont.load_default()


def render_glyph(ch, canvas_h):
    """Render a single glyph (character) onto a canvas."""
    size = random.randint(int(0.5 * canvas_h), int(0.8 * canvas_h))
    # randomly choose a font for each glyph
    font = try_font(size, font_name=random.choice(FONT_CANDIDATES))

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

    # Solid color RGBA + apply mask as alpha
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
        gw, gh = glyph.size

        # center each glyph in its slot with small jitter; clamp to canvas
        slot_xc = (i + 0.5) * win_w
        x = int(slot_xc - gw / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
        y = int((H - gh) / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
        x = max(0, min(x, W - gw))
        y = max(0, min(y, H - gh))

        canvas.alpha_composite(glyph, (x, y))
        poly_abs = [(px + x, py + y) for px, py in poly]

        xs, ys = zip(*poly_abs)
        xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)

        # in addition to xyxy, also store center-format box (xc, yc, w, h)
        w_box = xmax - xmin
        h_box = ymax - ymin
        xc = xmin + 0.5 * w_box
        yc = ymin + 0.5 * h_box

        placements.append(
            {
                "bbox_xyxy": [
                    float(xmin),
                    float(ymin),
                    float(xmax),
                    float(ymax),
                ],
                "bbox_center": [
                    float(xc),
                    float(yc),
                    float(w_box),
                    float(h_box),
                ],
                "oriented_bbox": [float(v) for p in poly_abs for v in p],
                "category_id": CHAR_TO_CATID[ch],
            }
        )

    # multi-color background, then alpha-composite the glyph canvas
    bg = rand_multicolor_bg(W, H)
    out = bg.convert("RGBA")
    out.alpha_composite(canvas)
    rgb = out.convert("RGB")

    # mild contrast/brightness jitter to add variety
    if random.random() < 0.5:
        rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.9, 1.1))
        rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.95, 1.05))

    return rgb, placements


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
        img, anns = make_captcha(text, FIXED_HEIGHT, FIXED_WIDTH)
        image_id = id_str(i)
        img.save(root / "train" / "images" / f"{image_id}.png", quality=95)
        train_labels.append(
            {
                "height": FIXED_HEIGHT,
                "width": FIXED_WIDTH,
                "image_id": image_id,
                "captcha_string": text,
                "annotations": anns,  # contains bbox_center per char (upright), plus xyxy & oriented
            }
        )
    with open(root / "train" / "labels.json", "w", encoding="utf-8") as f:
        json.dump(train_labels, f, indent=4)

    # TEST
    for i in range(1, NUM_TEST + 1):
        text = rand_text()
        img, _ = make_captcha(text, FIXED_HEIGHT, FIXED_WIDTH)
        img.save(root / "test" / "images" / f"{id_str(i)}.png", quality=95)

    # VAL + labels.json
    val_labels = []
    for i in range(1, NUM_VAL + 1):
        text = rand_text()
        img, anns = make_captcha(text, FIXED_HEIGHT, FIXED_WIDTH)
        image_id = id_str(i)
        img.save(root / "val" / "images" / f"{image_id}.png")
        val_labels.append(
            {
                "height": FIXED_HEIGHT,
                "width": FIXED_WIDTH,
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
