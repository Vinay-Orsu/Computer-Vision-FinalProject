"""Generate a set of synthetic training images."""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Dict, List
from PIL import Image

from util import (
    solid_bg,
    render_glyph,
    set_seed,
    rand_text,
    annotation_from_poly,
    Compose,
    LineDistractors,
    CircleDistractors,
    SymbolDistractors,
    Noise,
    Blur,
    Jitter,
)

# Paths / dataset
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

# CONFIG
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


# Pipelines
GLYPH_PIPELINE = Compose(
    [
        LineDistractors(
            count_range=LINE_COUNT_RANGE,
            width_range=LINE_WIDTH_RANGE,
            alpha_range=LINE_ALPHA_RANGE,
            p=P_LINES,
        ),
        CircleDistractors(
            count_range=CIRCLE_COUNT_RANGE,
            radius_range=CIRCLE_RADIUS_RANGE,
            p=P_CIRCLES,
        ),
        SymbolDistractors(
            count_range=SYMBOL_COUNT_RANGE,
            font_pool=ALL_FONTS,
            chars=DISTRACTOR_CHARS,
            rot_deg=ROT_DEG_LARGE,
            shear_max=SHEAR_MAX,
            p=P_SYMBOLS,
        ),
    ]
)

FINAL_PIPELINE = Compose(
    [
        Noise(
            std_range=GAUSS_NOISE_STD_RANGE, sp_prob=SALT_PEPPER_PROB, p=P_NOISE
        ),
        Blur(sigma_range=BLUR_SIGMA_RANGE, p=P_BLUR),
        Jitter(p=0.60),
    ]
)


# Core Composition
def _ann(poly, x, y, ch) -> Dict:
    return annotation_from_poly(poly, x, y, category_id=CHAR_TO_CATID[ch])


def compose_probabilistic(text_str: str, height: int, width: int):
    """Compose a captcha image given text and probabilistic augmentations."""
    use_large_rot = random.random() < P_LARGE_ROT
    rot_deg = ROT_DEG_LARGE if use_large_rot else ROT_DEG_BASE

    comp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    placements: List[Dict] = []

    if random.random() < P_OVERLAP:
        # overlapping placement with negative gaps
        x_cursor = random.randint(0, 10)
        for ch in text_str:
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
            placements.append(_ann(poly, x, y, ch))
            x_cursor = x + gw + random.randint(gap_min, gap_max)
    else:
        # non-overlapping slots
        win_w = width / len(text_str)
        for idx, ch in enumerate(text_str):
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
            placements.append(_ann(poly, x, y, ch))

    # Glyph-layer distractors
    comp = GLYPH_PIPELINE(comp)

    # Solid background + composite
    bg = solid_bg(width, height).convert("RGBA")
    out = bg.copy()
    out.alpha_composite(comp)
    rgb = out.convert("RGB")

    # Final RGB degradations
    rgb = FINAL_PIPELINE(rgb)

    return rgb, placements


# I/O
def _id_str(n: int) -> str:
    return f"{n:06d}"


def _write_split(root: Path, split: str, n_images: int, with_labels: bool):
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(1, n_images + 1):
        text = rand_text()
        img, anns = compose_probabilistic(text, H, W)
        image_id = _id_str(i)
        img.save(root / split / "images" / f"{image_id}.png", quality=95)
        if with_labels:
            labels.append(
                {
                    "height": H,
                    "width": W,
                    "image_id": image_id,
                    "captcha_string": text,
                    "annotations": anns,
                }
            )
    if with_labels:
        with open(root / split / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, indent=4)


# Main
if __name__ == "__main__":
    set_seed(42)
    root_path = DATASET_ROOT / PART
    _write_split(root_path, "train", NUM_TRAIN, with_labels=True)
    _write_split(root_path, "test", NUM_TEST, with_labels=True)
    _write_split(root_path, "val", NUM_VAL, with_labels=True)
    print("Done generating dataset under", root_path)
