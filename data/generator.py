"""Generate a synthetic dataset from purely synthetic and augmented data."""

from __future__ import annotations
import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
from dotenv import load_dotenv
from PIL import Image
from matplotlib import font_manager

from util import (
    solid_bg,
    render_glyph,
    set_seed,
    rand_text,
    load_labels,
    annotation_from_poly,
    Compose,
    LineDistractors,
    CircleDistractors,
    SymbolDistractors,
    Noise,
    Blur,
    Jitter,
)

load_dotenv()  # load config from .env file

# Config
DATASET_ROOT = Path(os.getenv("SYNTH_ROOT", "./data/synth_dataset"))
PART = "part4"

EXISTING_IMAGE_DIR = (
    Path(os.getenv("PROVIDED_ROOT", "./data/cv_dataset")) / "part2"
)

NUM_TRAIN = 120000
NUM_VAL = 40000

W, H = 640, 160

# Character List
ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
L_MIN, L_MAX = 3, 7
CHAR_TO_CATID = {
    c: (int(c) if c.isdigit() else 10 + (ord(c) - ord("A"))) for c in ALPHABET
}

# Probabilities for distractors
P_LARGE_ROT = 0.60  # rotations vs baseline
P_LINES = 0.50  # line distractors
P_NOISE = 0.50  # image noise
P_CIRCLES = 0.50  # circular distractors
P_SYMBOLS = 0.35  # non-ASCII distractors
P_BLUR = 0.50  # Gaussian blur
P_OVERLAP = 0.50  # overlapping

# Rotation and distortion
ROT_DEG_BASE = 45
ROT_DEG_LARGE = 180
SHEAR_MAX = 0.2
MARGIN_PX = 10

# Line Distractors
LINE_COUNT_RANGE = (1, 2)
LINE_WIDTH_RANGE = (2, 8)
LINE_ALPHA_RANGE = (140, 255)
LINE_LENGTH_RANGE = (200, 600)

# Circular Distractors
CIRCLE_COUNT_RANGE = (2, 4)
CIRCLE_RADIUS_RANGE = (6, 12)

# Symbol Distractors
DISTRACTOR_CHARS = list("*#?✓")
SYMBOL_COUNT_RANGE = (1, 3)

# Noise and Blur
GAUSS_NOISE_STD_RANGE = (8, 20)  # ~pixel sigma
SALT_PEPPER_PROB = 0.01
BLUR_SIGMA_RANGE = (0.8, 1.8)

# Character spacing
NEG_GAP_FRAC = 0.35  # overlap
POS_GAP_FRAC = 0.15

# Possible Fonts
INSTALLED_FONTS = {os.path.basename(f) for f in font_manager.findSystemFonts()}

BASE_FONTS = INSTALLED_FONTS.intersection(
    {
        "DejaVuSans.ttf",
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
    }
)

CHALLENGING_FONTS = INSTALLED_FONTS.intersection(
    {
        "Impact.ttf",
        "Courier New.ttf",
        "Comic Sans MS.ttf",
        "Trebuchet MS.ttf",
        "Tahoma.ttf",
        "Consolas.ttf",
        "Segoe UI.ttf",
        "FreeMono.ttf",
        # for Script Fonts
        "BrushScriptMT.ttf",
        "LucidaHandwriting.ttf",
        "EdwardianScript.ttf",
        # for Blackletter Fonts
        "Fraktur.ttf",
        "Textura.ttf",
        "Schwabacher.ttf",
        # for Display Fonts
        "Bauhaus93.ttf",
        "Jokerman.ttf",
        "Ravie.ttf",
    }
)

ALL_FONTS = list(BASE_FONTS.union(CHALLENGING_FONTS))

# Relative font size to the height of the image.
FONT_SIZE = (0.15, 0.75)

# Augmentations pipelines
GLYPH_DISTRACTORS = Compose(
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

FINAL_DEGRADATIONS = Compose(
    [
        Noise(
            std_range=GAUSS_NOISE_STD_RANGE, sp_prob=SALT_PEPPER_PROB, p=P_NOISE
        ),
        Blur(sigma_range=BLUR_SIGMA_RANGE, p=P_BLUR),
        Jitter(p=0.60),
    ]
)


class DistractorOnlyComposer:
    """
    Adds distractors and degradations on top of an existing clean RGB image.
    Assumes the input already contains text on a background with no distractors.
    """

    def __init__(self, out_w: int, out_h: int):
        self.out_w = out_w
        self.out_h = out_h

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply distractors and degradations to the input image."""
        # Ensure size and mode
        img = img.convert("RGB")
        if img.size != (self.out_w, self.out_h):
            img = img.resize((self.out_w, self.out_h), Image.Resampling.BICUBIC)
        # Apply distractors directly on RGB by working in RGBA compositing space
        comp = img.convert("RGBA")
        comp = GLYPH_DISTRACTORS(comp)
        out = comp.convert("RGB")
        out = FINAL_DEGRADATIONS(out)
        return out


class TextSynthesisComposer:
    """
    Purely synthetic pipeline, returning image and annotations.
    """

    def __init__(self, out_w: int, out_h: int):
        self.out_w = out_w
        self.out_h = out_h

    def __call__(self, text_str: str) -> Tuple[Image.Image, List[Dict]]:
        """Generate an image and annotations for the given text string."""
        height, width = self.out_h, self.out_w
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
                for i, item in enumerate(pre):
                    ch, glyph, poly, gw, gh = item
                    new_size = (
                        max(1, int(gw * scale)),
                        max(1, int(gh * scale)),
                    )
                    glyph = glyph.resize(new_size, Image.Resampling.BICUBIC)
                    poly = [(px * scale, py * scale) for (px, py) in poly]
                    pre[i] = [ch, glyph, poly, glyph.size[0], glyph.size[1]]
                gaps = [int(g * scale) for g in gaps]

            # Final placement
            x_cursor = MARGIN_PX  # At which x the writing currently is
            for i, (ch, glyph, poly, gw, gh) in enumerate(pre):
                random_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                y = int((height - gh) / 2 + random_offset)
                y = max(0, min(y, height - gh))  # keep vertical fully visible

                x = x_cursor
                comp.alpha_composite(glyph, (x, y))
                placements.append(self._ann(poly, x, y, ch))

                x_cursor += gw + gaps[i]

        else:
            # for non-overlapping slots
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

                random_x_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                x = int(slot_xc - gw / 2 + random_x_offset)

                random_y_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                y = int((height - gh) / 2 + random_y_offset)

                x = max(0, min(x, width - gw))
                y = max(0, min(y, height - gh))

                comp.alpha_composite(glyph, (x, y))
                placements.append(self._ann(poly, x, y, ch))

        # Add Glyph Distractors
        comp = GLYPH_DISTRACTORS(comp)

        # Solid background + composite
        bg = solid_bg(width, height).convert("RGBA")
        out = bg.copy()
        out.alpha_composite(comp)
        rgb = out.convert("RGB")

        # Final RGB Image degradations
        rgb = FINAL_DEGRADATIONS(rgb)

        return rgb, placements

    def _ann(self, poly, x, y, ch) -> Dict:
        """Create an annotation dict from the polygon and character."""
        return annotation_from_poly(poly, x, y, category_id=CHAR_TO_CATID[ch])


class DatasetGenerator:
    """Generate a synthetic dataset based on new and augmented samples."""

    def __init__(
        self,
        synth_root: Path,
        part: str,
        out_w: int,
        out_h: int,
        existing_root: Path,
    ):
        self.synth_root = synth_root
        self.part = part
        self.out_w = out_w
        self.out_h = out_h
        self.existing_root = existing_root
        self.text_composer = TextSynthesisComposer(out_w, out_h)
        self.distractor_only = DistractorOnlyComposer(out_w, out_h)

    def write_split(self, split: str, n_images: int) -> None:
        """Generate a dataset split including n images."""
        split_dir = self.synth_root / split / "images"
        split_dir.mkdir(parents=True, exist_ok=True)

        # Gather existing images for this split
        existing_split = self.existing_root / split
        existing_paths = self._gather_existing_images(existing_split)
        use_existing = existing_paths[: min(len(existing_paths), n_images)]

        print(
            f"Use {len(use_existing)} / {len(existing_paths)} images for "
            f"{existing_split}."
        )

        remaining = n_images - len(use_existing)

        # Add indices to task list
        tasks: List[Tuple[str, int, str, Optional[str]]] = []
        for idx, p in enumerate(use_existing, start=1):
            tasks.append(("existing", idx, str(split_dir), str(p)))

        for i in range(remaining):
            idx = len(use_existing) + i + 1
            tasks.append(("synth", idx, str(split_dir), None))

        # Enable Multiprocessing for generation
        num_processes = min(cpu_count(), 16)
        worker = partial(
            self._worker_process, out_w=self.out_w, out_h=self.out_h
        )

        # Load existing labels, sort them and filter
        existing_labels = load_labels(
            self.existing_root / split / "labels.json"
        )
        sorted_labels = sorted(existing_labels, key=lambda row: row["image_id"])
        labels = sorted_labels[: min(len(existing_labels), n_images)]

        # Loop through task list in parallel
        with Pool(processes=num_processes) as pool:
            for result in tqdm(
                pool.imap(worker, tasks),
                total=len(tasks),
                desc=f"Generating {split} images",
            ):
                if result is not None:
                    labels.append(result)

        # Write labels to file
        with open(
            self.synth_root / split / "labels.json", "w", encoding="utf-8"
        ) as f:
            json.dump(labels, f, indent=4)

    def _gather_existing_images(self, directory: Path) -> List[Path]:
        """Gather all existing images from a directory."""
        patterns = ["**/*.png", "**/*.jpg", "**/*.jpeg"]
        candidates: List[Path] = []

        if directory.exists():
            for pat in patterns:
                candidates.extend(directory.glob(pat))
        elif self.existing_root.exists():
            for pat in patterns:
                candidates.extend(self.existing_root.glob(pat))

        candidates.sort()
        return candidates

    def _worker_process(
        self,
        task: Tuple[str, int, str, Optional[str]],
        out_w: int,
        out_h: int,
    ) -> Optional[Dict]:
        """Process a single image generation task."""
        mode, global_index, out_dir_str, maybe_existing_path = task
        out_dir = Path(out_dir_str)
        image_id = self._id_str(global_index)
        out_path = out_dir / f"{image_id}.png"

        # Instantiate local composers.
        text_composer = TextSynthesisComposer(out_w, out_h)
        distr_only = DistractorOnlyComposer(out_w, out_h)

        if mode == "existing":
            # Load existing image, add distractors, save
            assert maybe_existing_path is not None
            base_img = Image.open(maybe_existing_path)
            out_img = distr_only(base_img)
            out_img.save(out_path, quality=95)
            # No labels produced for existing images since they already exist
            return None

        else:
            # Synthesize new image + labels
            text = rand_text(ALPHABET, L_MIN, L_MAX)
            img, anns = text_composer(text)
            img.save(out_path, quality=95)
            return {
                "height": out_h,
                "width": out_w,
                "image_id": image_id,
                "captcha_string": text,
                "annotations": anns,
                "source": "synthetic",
            }

    def _id_str(self, n: int) -> str:
        """Format the ID as a zero-padded string."""
        return f"{n:06d}"


if __name__ == "__main__":
    set_seed(545644)

    generator = DatasetGenerator(
        synth_root=DATASET_ROOT,
        existing_root=EXISTING_IMAGE_DIR,
        part=PART,
        out_w=W,
        out_h=H,
    )
    generator.write_split("train", NUM_TRAIN)
    generator.write_split("val", NUM_VAL)

    print("Done generating dataset under", DATASET_ROOT / PART)
