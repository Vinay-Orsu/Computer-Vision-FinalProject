#Generate a set of synthetic training images.

from __future__ import annotations
import os
import json
import random
from pathlib import Path
from typing import Dict, List
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from dotenv import load_dotenv
from PIL import Image
from matplotlib import font_manager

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

load_dotenv()  # take environment variables from .env.

# Paths / dataset
DATASET_ROOT = Path(os.getenv("SYNTH_ROOT", "./data/synth_dataset"))
PART = "part4"

NUM_TRAIN = 120000
NUM_TEST = 10000
NUM_VAL = 10000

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
ROT_DEG_LARGE = 180
SHEAR_MAX = 0.2
MARGIN_PX = 10

# Lines
LINE_COUNT_RANGE = (1, 2)
LINE_WIDTH_RANGE = (2, 8)
LINE_ALPHA_RANGE = (140, 255)
LINE_LENGTH_RANGE = (200, 600)

# Circles
CIRCLE_COUNT_RANGE = (2, 4)
CIRCLE_RADIUS_RANGE = (6, 12)

# Symbols
DISTRACTOR_CHARS = list("*#?✓")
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
INSTALLED_FONTS = {os.path.basename(f) for f in font_manager.findSystemFonts()}

BASE_FONTS = INSTALLED_FONTS.intersection({"DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "Arial.ttf",
    "Times New Roman.ttf",
    "Calibri.ttf",
    "Georgia.ttf",
    "Verdana.ttf",
    "NotoSans-Regular.ttf",
    "NotoSerif-Regular.ttf",
    "Ubuntu-R.ttf",
    "FreeMono.ttf",
    "Carlito-Regular.ttf",
    "Cousine-Regular.ttf",
})


CHALLENGING_FONTS = INSTALLED_FONTS.intersection({"Impact.ttf",
    "Courier New.ttf",
    "Comic Sans MS.ttf",
    "Trebuchet MS.ttf",
    "Tahoma.ttf",
    "Consolas.ttf",
    "Segoe UI.ttf",
    "FreeMono.ttf",
    # Script Fonts
    "BrushScriptMT.ttf",
    "LucidaHandwriting.ttf",
    "EdwardianScript.ttf",
    # Blackletter Fonts
    "Fraktur.ttf",
    "Textura.ttf",
    "Schwabacher.ttf",
    # Display Fonts
    "Bauhaus93.ttf",
    "Jokerman.ttf",
    "Ravie.ttf"})

ALL_FONTS = list(BASE_FONTS.union(CHALLENGING_FONTS))

# The font size in terms of the height of the image.
# 0.1 -> 10% of the image height.
FONT_SIZE = (0.15, 0.75)

# Pipelines
GLYPH_PIPELINE = Compose(
    [
        SymbolDistractors(
            count_range=SYMBOL_COUNT_RANGE,
            font_pool=ALL_FONTS,
            chars=DISTRACTOR_CHARS,
            rot_deg=ROT_DEG_LARGE,
            shear_max=SHEAR_MAX,
            p=P_SYMBOLS,
        ),
        LineDistractors(
            count_range=LINE_COUNT_RANGE,
            width_range=LINE_WIDTH_RANGE,
            alpha_range=LINE_ALPHA_RANGE,
            line_length_range=LINE_LENGTH_RANGE,
            p=P_LINES,
        ),
        CircleDistractors(
            count_range=CIRCLE_COUNT_RANGE,
            radius_range=CIRCLE_RADIUS_RANGE,
            p=P_CIRCLES,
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
    #Create an annotation dict for a single character.
    return annotation_from_poly(poly, x, y, category_id=CHAR_TO_CATID[ch])


def compose_probabilistic(text_str: str, height: int, width: int):
    #Compose a captcha image given text and probabilistic augmentations.
    use_large_rot = random.random() < P_LARGE_ROT
    rot_deg = ROT_DEG_LARGE if use_large_rot else ROT_DEG_BASE

    comp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    placements: List[Dict] = []

    if random.random() < P_OVERLAP:
        # Pre-render all glyphs with randomness preserved
        pre = []
        for ch in text_str:
            glyph, poly = render_glyph(
                ch,
                height,
                min_size=FONT_SIZE[0],
                max_size=FONT_SIZE[1],
                rot_deg=rot_deg,
                shear_max=SHEAR_MAX,
                font_pool=ALL_FONTS,
            )
            gw, gh = glyph.size
            pre.append([ch, glyph, poly, gw, gh])

        # Random gaps per glyph (except after the last)
        gaps = []
        for _, _, _, gw, _ in pre[:-1]:
            gap_min = -int(NEG_GAP_FRAC * gw)
            gap_max = int(POS_GAP_FRAC * gw)
            gaps.append(random.randint(gap_min, gap_max))
        gaps.append(0)  # no gap after last glyph

        # Measure required width and compute scale if needed
        total_width = sum(item[3] for item in pre) + sum(gaps)
        usable = width - 2 * MARGIN_PX
        scale = min(1.0, usable / max(1, total_width))

        if scale < 1.0:
            # Uniformly resize all glyphs and scale their oriented polygons
            for i in range(len(pre)):
                ch, glyph, poly, gw, gh = pre[i]
                new_size = (max(1, int(gw * scale)), max(1, int(gh * scale)))
                glyph = glyph.resize(new_size, Image.Resampling.BICUBIC)
                poly = [(px * scale, py * scale) for (px, py) in poly]
                pre[i] = [ch, glyph, poly, glyph.size[0], glyph.size[1]]
            gaps = [int(g * scale) for g in gaps]

        # Final placement (no x clamping necessary now)
        x_cursor = MARGIN_PX
        for i, (ch, glyph, poly, gw, gh) in enumerate(pre):
            y = int((height - gh) / 2 + random.randint(-MARGIN_PX, MARGIN_PX))
            y = max(0, min(y, height - gh))  # keep vertical fully visible

            x = x_cursor
            comp.alpha_composite(glyph, (x, y))
            placements.append(_ann(poly, x, y, ch))

            x_cursor += gw + gaps[i]

    else:
        # non-overlapping slots
        win_w = width / len(text_str)
        for idx, ch in enumerate(text_str):
            glyph, poly = render_glyph(
                ch,
                height,
                min_size=FONT_SIZE[0],
                max_size=FONT_SIZE[1],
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
    #Write a dataset split (train/val/test) with given number of images.
    (root / split / "images").mkdir(parents=True, exist_ok=True)

    tasks = [(i, str(root), split, with_labels) for i in range(1, n_images + 1)]

    num_processes = min(cpu_count(), 16)

    with Pool(processes=num_processes) as pool:
        results = list(
            tqdm(
                pool.imap(generate_image, tasks),
                total=n_images,
                desc=f"Generating {split} images",
            )
        )

    if with_labels:
        labels = [res for res in results if res is not None]
        with open(root / split / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, indent=4)


def generate_image(args):
    #Generate and save a single image, return its annotation if needed.
    i, root_str, split, with_labels = args
    root = Path(root_str)
    text = rand_text()
    img, anns = compose_probabilistic(text, H, W)
    image_id = _id_str(i)
    img_path = root / split / "images" / f"{image_id}.png"
    img.save(img_path, quality=95)
    if with_labels:
        return {
            "height": H,
            "width": W,
            "image_id": image_id,
            "captcha_string": text,
            "annotations": anns,
        }
    return None


# Main
if __name__ == "__main__":
    set_seed(9874561)
    root_path = DATASET_ROOT / PART
    _write_split(root_path, "train", NUM_TRAIN, with_labels=True)
    _write_split(root_path, "test", NUM_TEST, with_labels=True)
    _write_split(root_path, "val", NUM_VAL, with_labels=True)
    print("Done generating dataset under", root_path)
