"""Generate a set of synthetic training images."""

from __future__ import annotations
import json
import random
from pathlib import Path
from util import solid_bg, render_glyph, set_seed, rand_text
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


DATASET_ROOT = Path("./data/synth_dataset")
PART = "part4"

NUM_TRAIN = 5
NUM_TEST = 5
NUM_VAL = 5

W, H = 640, 160
ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CHAR_TO_CATID = {
    c: (int(c) if c.isdigit() else 10 + (ord(c) - ord("A"))) for c in ALPHABET
}

# Probabilities
P_LARGE_ROT = 0.60  # rotations vs baseline
P_LINES = 0.50  # line distractors
P_NOISE = 0.50  # image noise
P_CIRCLES = 0.50  # circular distractors
P_SYMBOLS = 0.35  # non-ASCII distractors
P_BLUR = 0.50  # Gaussian blur
P_OVERLAP = 0.50  # overlapping

# Degradations
L_MIN, L_MAX = 3, 8
ROT_DEG_BASE = 45
ROT_DEG_LARGE = 80
SHEAR_MAX = 0.30
MARGIN_PX = 6

# Lines
LINE_COUNT_RANGE = (1, 2)
LINE_WIDTH_RANGE = (2, 5)
LINE_ALPHA_RANGE = (140, 220)

# Circles
CIRCLE_COUNT_RANGE = (2, 6)
CIRCLE_RADIUS_RANGE = (6, 24)

# Symbols
DISTRACTOR_CHARS = list("¡¿※☆•§¶ΩβλΔπ∑#@&%?")
SYMBOL_COUNT_RANGE = (1, 3)

# Noise
GAUSS_NOISE_STD_RANGE = (8, 20)  # ~pixel sigma
SALT_PEPPER_PROB = 0.01

# Blur
BLUR_SIGMA_RANGE = (0.8, 1.8)

# Overlap
NEG_GAP_FRAC = 0.35  # how much chars can overlap
POS_GAP_FRAC = 0.15

# Fonts
BASE_FONTS = [
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "Arial.ttf",
    "Times New Roman.ttf",
]
CHALLENGING_FONTS = ["Impact.ttf", "Courier New.ttf", "Comic Sans MS.ttf"]
ALL_FONTS = BASE_FONTS + CHALLENGING_FONTS


# Degradations
def draw_line_distractors(img_rgba, n_lines, width_range, alpha_range):
    img_w, img_h = img_rgba.size
    overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(n_lines):
        x0, y0 = (
            random.randint(-img_w // 4, img_w + img_w // 4),
            random.randint(0, img_h),
        )
        x1, y1 = (
            random.randint(-img_w // 4, img_w + img_w // 4),
            random.randint(0, img_h),
        )
        w = random.randint(*width_range)
        col = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(*alpha_range),
        )
        d.line([(x0, y0), (x1, y1)], fill=col, width=w)
    img_rgba.alpha_composite(overlay)


def draw_circular_distractors(img_rgba, count, radius_range):
    """Draw random circles on the image as distractors. Circles can be filled or outlined."""
    img_w, img_h = img_rgba.size
    overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(count):
        r = random.randint(*radius_range)
        x = random.randint(-r, img_w + r)
        y = random.randint(-r, img_h + r)
        bbox = [x - r, y - r, x + r, y + r]
        col = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(80, 160),
        )
        if random.random() < 0.5:
            d.ellipse(bbox, outline=col, width=random.randint(1, 3))
        else:
            d.ellipse(bbox, fill=col)
    img_rgba.alpha_composite(overlay)


def draw_symbol_distractors(img_rgba, canvas_h, count, font_pool):
    """Draw random symbol distractors on the image.""" 
    img_w, img_h = img_rgba.size
    for _ in range(count):
        ch = random.choice(DISTRACTOR_CHARS)
        glyph, _ = render_glyph(
            ch,
            canvas_h,
            rot_deg=ROT_DEG_LARGE,
            shear_max=SHEAR_MAX,
            font_pool=font_pool,
            alpha=random.randint(160, 255),
        )
        gw, gh = glyph.size
        x = random.randint(-gw // 2, img_w - 1)
        y = random.randint(-gh // 2, img_h - 1)
        img_rgba.alpha_composite(glyph, (x, y))


def add_image_noise(np_img, gauss_std=None, sp_prob=0.0):
    """Add Gaussian and/or salt & pepper noise to a numpy image array."""
    out = np_img.astype(np.float32)
    if gauss_std and gauss_std > 0:
        out += np.random.normal(0.0, gauss_std, size=out.shape).astype(
            np.float32
        )
    if sp_prob and sp_prob > 0:
        mask = np.random.rand(*out.shape[:2])
        out[mask < (sp_prob / 2)] = 0
        out[(mask >= (sp_prob / 2)) & (mask < sp_prob)] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


# Composer
def compose_probabilistic(text_str, height, width):
    """Compose a captcha image with given text and probabilistic augmentations."""
    use_large_rot = random.random() < P_LARGE_ROT
    use_lines = random.random() < P_LINES
    use_noise = random.random() < P_NOISE
    use_circles = random.random() < P_CIRCLES
    use_symbols = random.random() < P_SYMBOLS
    use_blur = random.random() < P_BLUR
    use_overlap = random.random() < P_OVERLAP

    comp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    placements = []

    if use_overlap:
        # overlapping placement with negative gaps
        x_cursor = random.randint(0, 10)
        for ch in text_str:
            rot_deg = ROT_DEG_LARGE if use_large_rot else ROT_DEG_BASE
            glyph, poly = render_glyph(
                ch,
                height,
                rot_deg=rot_deg,
                shear_max=SHEAR_MAX,
                font_pool=ALL_FONTS,
            )
            gw, gh = glyph.size
            gap_min = -int(NEG_GAP_FRAC * gw)
            gap_max = int(POS_GAP_FRAC * gw)
            y = int((height - gh) / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
            y = max(0, min(y, height - gh))
            x = max(-gw // 4, min(x_cursor, width - 1))
            comp.alpha_composite(glyph, (x, y))

            poly_abs = [(px + x, py + y) for px, py in poly]
            xs, ys = zip(*poly_abs)
            xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)
            w_box, h_box = (xmax - xmin), (ymax - ymin)
            xc, yc = (xmin + 0.5 * w_box), (ymin + 0.5 * h_box)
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
            x_cursor = x + gw + random.randint(gap_min, gap_max)
    else:
        # non-overlapping slots
        win_w = width / len(text_str)
        for idx, ch in enumerate(text_str):
            rot_deg = ROT_DEG_LARGE if use_large_rot else ROT_DEG_BASE
            glyph, poly = render_glyph(
                ch,
                height,
                rot_deg=rot_deg,
                shear_max=SHEAR_MAX,
                font_pool=ALL_FONTS,
            )
            gw, gh = glyph.size
            slot_xc = (idx + 0.5) * win_w
            x = int(slot_xc - gw / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
            y = int((height - gh) / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
            x = max(0, min(x, width - gw))
            y = max(0, min(y, height - gh))
            comp.alpha_composite(glyph, (x, y))

            poly_abs = [(px + x, py + y) for px, py in poly]
            xs, ys = zip(*poly_abs)
            xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)
            w_box, h_box = (xmax - xmin), (ymax - ymin)
            xc, yc = (xmin + 0.5 * w_box), (ymin + 0.5 * h_box)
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

    # Draw optional distractors on the glyph layer
    if use_lines:
        draw_line_distractors(
            comp,
            n_lines=random.randint(*LINE_COUNT_RANGE),
            width_range=LINE_WIDTH_RANGE,
            alpha_range=LINE_ALPHA_RANGE,
        )
    if use_circles:
        draw_circular_distractors(
            comp,
            count=random.randint(*CIRCLE_COUNT_RANGE),
            radius_range=CIRCLE_RADIUS_RANGE,
        )
    if use_symbols:
        draw_symbol_distractors(
            comp,
            H,
            count=random.randint(*SYMBOL_COUNT_RANGE),
            font_pool=ALL_FONTS,
        )

    # Solid background, composite
    bg = solid_bg(width, height)
    out = bg.convert("RGBA")
    out.alpha_composite(comp)
    rgb = out.convert("RGB")

    # Optional noise & blur
    if use_noise:
        std = random.uniform(*GAUSS_NOISE_STD_RANGE)
        rgb = Image.fromarray(
            add_image_noise(
                np.array(rgb), gauss_std=std, sp_prob=SALT_PEPPER_PROB
            ),
            "RGB",
        )
    if use_blur:
        rgb = rgb.filter(
            ImageFilter.GaussianBlur(radius=random.uniform(*BLUR_SIGMA_RANGE))
        )

    # global jitter
    if random.random() < 0.6:
        rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.9, 1.1))
        rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.95, 1.05))

    return rgb, placements


if __name__ == "__main__":
    set_seed(42)
    root = DATASET_ROOT / PART
    for split in ("train", "test", "val"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)

    def id_str(n):
        return f"{n:06d}"

    # TRAIN
    train_labels = []
    for i in range(1, NUM_TRAIN + 1):
        text = rand_text()
        img, anns = compose_probabilistic(text, H, W)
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

    # TEST (no labels)
    for i in range(1, NUM_TEST + 1):
        text = rand_text()
        img, _ = compose_probabilistic(text, H, W)
        img.save(root / "test" / "images" / f"{id_str(i)}.png", quality=95)

    # VAL
    val_labels = []
    for i in range(1, NUM_VAL + 1):
        text = rand_text()
        img, anns = compose_probabilistic(text, H, W)
        image_id = id_str(i)
        img.save(root / "val" / "images" / f"{image_id}.png", quality=95)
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
