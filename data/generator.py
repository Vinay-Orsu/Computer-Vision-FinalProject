"""
Synthetic dataset generation with advanced augmentation and multiprocessing pipeline.

This module creates large-scale synthetic CAPTCHA datasets by combining pure synthesis
with existing image augmentation. The pipeline handles font compatibility, memory-efficient
multiprocessing, and robust file I/O to generate training data at scale.
"""

from __future__ import annotations

import json
import os
import random
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from dotenv import load_dotenv
from matplotlib import font_manager
from tqdm import tqdm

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

# Dataset configuration with critical performance implications
DATASET_ROOT = Path(os.getenv("SYNTH_ROOT", "./data/synth_dataset"))
PART = "part4"

EXISTING_IMAGE_DIR = Path(os.getenv("PROVIDED_ROOT", "./data/cv_dataset")) / "part2"
# Generation scale - memory and time complexity considerations
NUM_TRAIN = 120000
NUM_VAL = 40000

# Image dimensions - direct impact on memory usage and model complexity
W, H = 640, 160

# Character vocabulary and encoding

ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
L_MIN, L_MAX = 3, 7  # Text length range affects sequence modeling complexity
CHAR_TO_CATID = {
    c: (int(c) if c.isdigit() else 10 + (ord(c) - ord("A"))) for c in ALPHABET
}

# Augmentation probabilities - each affects training difficulty and robustness
P_LARGE_ROT = 0.60
P_LINES = 0.50
P_NOISE = 0.50
P_CIRCLES = 0.50
P_SYMBOLS = 0.35
P_BLUR = 0.50
P_OVERLAP = 0.50

# Rotation parameters with geometric complexity tradeoffs
ROT_DEG_BASE = 45
ROT_DEG_LARGE = 180
SHEAR_MAX = 0.2
MARGIN_PX = 10

# Distractor configuration - balance between realism and training stability
LINE_COUNT_RANGE = (1, 2)
LINE_WIDTH_RANGE = (2, 8)
LINE_ALPHA_RANGE = (140, 255)
LINE_LENGTH_RANGE = (200, 600)

CIRCLE_COUNT_RANGE = (2, 4)  # Multiple circles create complex occlusion patterns
CIRCLE_RADIUS_RANGE = (6, 12)  # Large circles may cover entire characters

# Symbol distractor parameters
DISTRACTOR_CHARS = list("*#?✓")  # Non-alphanumeric to avoid label confusion
SYMBOL_COUNT_RANGE = (1, 3)  # Excessive symbols destroy text visibility

# Noise and degradation parameters
GAUSS_NOISE_STD_RANGE = (8, 20)  # Higher std simulates poor image quality
SALT_PEPPER_PROB = 0.01  # Sparse impulse noise simulates sensor defects
BLUR_SIGMA_RANGE = (0.8, 1.8)  # Gaussian blur simulates motion/focus issues

# Character spacing controls overlap complexity
NEG_GAP_FRAC = 0.35  # Negative gap creates overlapping characters
POS_GAP_FRAC = 0.15  # Positive gap prevents touching characters

# Font selection with cross-platform compatibility challenges
INSTALLED_FONTS = {os.path.basename(f) for f in font_manager.findSystemFonts()}

# Conservative font set - high cross-platform availability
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
        },
)

# Challenging fonts - may not be available on all systems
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
        },
)

ALL_FONTS = list(BASE_FONTS.union(CHALLENGING_FONTS))
FONT_SIZE = (0.15, 0.75)  # Relative to image height for scale consistency

# Augmentation pipeline composition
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
        ],
)

FINAL_DEGRADATIONS = Compose(
        [
            Noise(
                    std_range=GAUSS_NOISE_STD_RANGE, sp_prob=SALT_PEPPER_PROB, p=P_NOISE,
            ),
            Blur(sigma_range=BLUR_SIGMA_RANGE, p=P_BLUR),
            Jitter(p=0.60),
        ],
)


class DistractorOnlyComposer:
    """
    Augment existing images with distractors while preserving original content.
    
    Processing pipeline:
    - Convert images to RGB for consistent color space handling
    - Resize using bicubic resampling to match target dimensions
    - Convert to RGBA format for proper alpha compositing of distractors
    - Apply distractor augmentations with transparency blending
    - Convert back to RGB format for training pipeline compatibility
    
    The RGBA conversion enables proper alpha blending for distractors but
    requires additional memory during processing. Bicubic resampling preserves
    text quality during resize operations.
    """
    def __init__(self, out_w: int, out_h: int):
        """
        Initialize composer with target dimensions for consistent output.
        
        Args:
            out_w: Target image width for batch consistency
            out_h: Target image height for batch consistency
        """

        self.out_w = out_w
        self.out_h = out_h

    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Apply distractor augmentations while preserving the original text.
        
        Args:
            img: Input image to augment
            
        Returns:
            Augmented image with distractors applied
        """

        # Normalize color space to prevent compositing failures
        img = img.convert("RGB")
        # Enforce size consistency to prevent batch tensor shape mismatches
        if img.size != (self.out_w, self.out_h):
            img = img.resize((self.out_w, self.out_h), Image.Resampling.BICUBIC)
        # RGBA enables proper alpha compositing - 33% memory overhead, but correct blending
        comp = img.convert("RGBA")
        comp = GLYPH_DISTRACTORS(comp)
        out = comp.convert("RGB")
        out = FINAL_DEGRADATIONS(out)
        return out


class TextSynthesisComposer:
    """
    Pure synthetic text generation with spatial annotation tracking.
    
    Layout strategies:
    - Overlapping layout creates realistic but complex character arrangements
    - Slot-based layout provides predictable spacing for consistent training
    - Pre-rendering enables global layout optimization and scaling decisions
    - Automatic scaling prevents text clipping when characters exceed bounds
    
    The overlapping approach increases annotation complexity due to occlusion
    handling, but improves model robustness to dense text layouts commonly
    found in real CAPTCHA images.
    """

    def __init__(self, out_w: int, out_h: int):
        """
        Initialize the synthesis pipeline with the target dimensions.
        
        Args:
            out_w: Output image width
            out_h: Output image height
        """
        self.out_w = out_w
        self.out_h = out_h

    def __call__(self, text_str: str) -> Tuple[Image.Image, List[Dict]]:
        """
        Generate a synthetic image with accurate spatial annotations.
        
        Processing approach:
        - Choose between overlapping and slot-based layout randomly
        - Pre-render all glyphs for layout optimization
        - Apply uniform scaling when text exceeds available space
        - Add spatial jitter with clamping to prevent clipping
        - Generate accurate polygon annotations for each character
        
        Args:
            text_str: Text string to synthesize
            
        Returns:
            Tuple of (rendered_image, spatial_annotations)
        """

        height, width = self.out_h, self.out_w
        # Rotation strategy: aggressive rotation tests model limits
        use_large_rot = random.random() < P_LARGE_ROT
        rot_deg = ROT_DEG_LARGE if use_large_rot else ROT_DEG_BASE
        # RGBA canvas for proper compositing
        comp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        placements: List[Dict] = []

        if random.random() < P_OVERLAP:
            # Overlapping layout - more realistic but computationally complex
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

            # Generate gaps for character spacing
            gaps = []
            for _, _, _, gw, _ in pre[:-1]:
                gap_min = -int(NEG_GAP_FRAC * gw)  #Allow overlap
                gap_max = int(POS_GAP_FRAC * gw)   #Allow seperation
                gaps.append(random.randint(gap_min, gap_max))
            gaps.append(0)  # no gap after final character

            # Calculate total width and scaling factor
            total_width = sum(item[3] for item in pre) + sum(gaps)
            usable = width - 2 * MARGIN_PX
            scale = min(1.0, usable / max(1, total_width))

            if scale < 1.0:
                # Apply uniform scaling to fit text within bounds
                for i, item in enumerate(pre):
                    ch, glyph, poly, gw, gh = item
                    new_size = (
                        max(1, int(gw * scale)),
                        max(1, int(gh * scale)),
                    )
                    # Bicubic resampling preserves text quality during scaling
                    glyph = glyph.resize(new_size, Image.Resampling.BICUBIC)
                    # Scale polygon coordinates to match resized glyph
                    poly = [(px * scale, py * scale) for (px, py) in poly]
                    pre[i] = [ch, glyph, poly, glyph.size[0], glyph.size[1]]
                    # Scale gaps proportionally
                gaps = [int(g * scale) for g in gaps]

            # Place characters with calculated positions
            x_cursor = MARGIN_PX  # At which x the writing currently is
            for i, (ch, glyph, poly, gw, gh) in enumerate(pre):
                # Vertical jitter adds realism but may cause clipping
                random_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                y = int((height - gh) / 2 + random_offset)
                # Clamp to prevent vertical clipping
                y = max(0, min(y, height - gh))
                x = x_cursor
                
                comp.alpha_composite(glyph, (x, y))
                placements.append(self._ann(poly, x, y, ch))

                x_cursor += gw + gaps[i]

        else:
            # Slot-based layout - predictable spacing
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
                # Center character in assigned slot with jitter
                slot_xc = (idx + 0.5) * win_w

                random_x_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                x = int(slot_xc - gw / 2 + random_x_offset)

                random_y_offset = random.randint(-MARGIN_PX, MARGIN_PX)
                y = int((height - gh) / 2 + random_y_offset)
                # Clamp to prevent clipping
                x = max(0, min(x, width - gw))
                y = max(0, min(y, height - gh))

                comp.alpha_composite(glyph, (x, y))
                placements.append(self._ann(poly, x, y, ch))

        # Apply distractor augmentations
        comp = GLYPH_DISTRACTORS(comp)

        # Create background and composite text
        bg = solid_bg(width, height).convert("RGBA")
        out = bg.copy()
        out.alpha_composite(comp)
        rgb = out.convert("RGB")

        # Final RGB Image degradations
        rgb = FINAL_DEGRADATIONS(rgb)

        return rgb, placements

    def _ann(self, poly, x, y, ch) -> Dict:
        """
        Create spatial annotation from polygon coordinates and characters
        
        Args:
            poly: Character polygon in local coordinates
            x: Horizontal placement offset
            y: Vertical placement offset  
            ch: Character for category mapping
            
        Returns:
            Annotation dictionary with spatial and category information
        """

        return annotation_from_poly(poly, x, y, category_id=CHAR_TO_CATID[ch])


class DatasetGenerator:

    """
    Large-scale synthetic dataset generation with multiprocessing optimization.
    
    Architecture decisions:
    - Process-based parallelism avoids Python GIL limitations
    - Independent compositor state per process prevents shared state corruption
    - Fixed task list enables accurate progress tracking
    - Consistent label ordering maintained through sorting operations
    - Robust file discovery handles multiple image formats and directory structures
    
    The multiprocessing approach scales well across CPU cores while maintaining
    memory isolation between worker processes. Each process loads fonts and
    initializes compositors independently for thread safety.
    """

    def __init__(
            self,
            synth_root: Path,
            part: str,
            out_w: int,
            out_h: int,
            existing_root: Path,
    ):
        """
        Initialize the dataset generator with the path and dimension configuration.
        
        Args:
            synth_root: Root directory for generated synthetic dataset
            part: Dataset part identifier for organization
            out_w: Target image width for consistency
            out_h: Target image height for consistency  
            existing_root: Source directory for existing images to augment
        """
        self.synth_root = synth_root
        self.part = part
        self.out_w = out_w
        self.out_h = out_h
        self.existing_root = existing_root
        self.text_composer = TextSynthesisComposer(out_w, out_h)
        self.distractor_only = DistractorOnlyComposer(out_w, out_h)

    def write_split(self, split: str, n_images: int) -> None:
        """
        Generate a dataset split with mixed synthetic and augmented content.
        
        Processing pipeline:
        - Discover existing images from the source directory
        - Create a balanced task list mixing existing and synthetic generation
        - Use multiprocessing for parallel image creation
        - Consolidate labels, maintaining consistent ordering
        
        Args:
            split: Dataset split name ('train' or 'val')
            n_images: Target number of images to generate
        """
        split_dir = self.synth_root / split / "images"
        # Create directory structure - parents=True prevents nested directory failures
        split_dir.mkdir(parents=True, exist_ok=True)

        # Gather existing images
        existing_split = self.existing_root / split
        existing_paths = self._gather_existing_images(existing_split)
        use_existing = existing_paths[: min(len(existing_paths), n_images)]

        print(
                f"Use {len(use_existing)} / {len(existing_paths)} images for "
                f"{existing_split}.",
        )

        remaining = n_images - len(use_existing)

        # Build task list for parallel processing
        tasks: List[Tuple[str, int, str, Optional[str]]] = []
        # Existing image augmentation tasks
        for idx, p in enumerate(use_existing, start=1):
            tasks.append(("existing", idx, str(split_dir), str(p)))

        # Pure synthesis tasks
        for i in range(remaining):
            idx = len(use_existing) + i + 1
            tasks.append(("synth", idx, str(split_dir), None))

        #configure multiprocessing
        num_processes = min(cpu_count(), 16)
        worker = partial(self._worker_process, out_w=self.out_w, out_h=self.out_h)

        # Load and prepare existing labels
        existing_labels = load_labels(self.existing_root / split / "labels.json")
        # Sort to maintain consistent ordering with image processing
        sorted_labels = sorted(existing_labels, key=lambda row: row["image_id"])
        labels = sorted_labels[: min(len(existing_labels), n_images)]

        # Parallel generation with progress tracking
        with Pool(processes=num_processes) as pool:
            for result in tqdm(
                    pool.imap(worker, tasks),
                    total=len(tasks),
                    desc=f"Generating {split} images",
            ):
                if result is not None:
                    labels.append(result)

        # Write consolidated label file
        with open(self.synth_root / split / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, indent=4)

    def _gather_existing_images(self, directory: Path) -> List[Path]:
        """
        Collect existing images with robust file discovery.
        
        Args:
            directory: Directory to search for existing images
            
        Returns:
            Sorted list of discovered image paths
        """
        
        patterns = ["**/*.png", "**/*.jpg", "**/*.jpeg"]
        candidates: List[Path] = []

        if directory.exists():
            # Search target directory with multiple format support
            for pat in patterns:
                candidates.extend(directory.glob(pat))
        elif self.existing_root.exists():
            # Fallback to root directory if split-specific directory missing
            for pat in patterns:
                candidates.extend(self.existing_root.glob(pat))

        # Sort for deterministic ordering across runs
        candidates.sort()
        return candidates

    def _worker_process(
            self,
            task: Tuple[str, int, str, Optional[str]],
            out_w: int,
            out_h: int,
    ) -> Optional[Dict]:

        """
        Process a single image generation task in an isolated process context.
        
        Args:
            task: Task specification (mode, index, output_dir, source_path)
            out_w: Target image width
            out_h: Target image height
            
        Returns:
            Label dictionary for synthetic images, None for existing images
        """
        mode, global_index, out_dir_str, maybe_existing_path = task
        out_dir = Path(out_dir_str)
        image_id = self._id_str(global_index)
        out_path = out_dir / f"{image_id}.png"

        # Create process-local composers to avoid shared state corruption
        text_composer = TextSynthesisComposer(out_w, out_h)
        distr_only = DistractorOnlyComposer(out_w, out_h)

        if mode == "existing":
            # Augment existing image with distractors
            assert maybe_existing_path is not None
            base_img = Image.open(maybe_existing_path)
            out_img = distr_only(base_img)
            out_img.save(out_path, quality=95)
            # No labels produced for existing images since they already exist
            return None

        else:
            # Generate a completely synthetic image with annotations
            text = rand_text(ALPHABET, L_MIN, L_MAX)
            img, anns = text_composer(text)
            img.save(out_path, quality=95)
            # Return label entry for synthetic image
            return {
                "height": out_h,
                "width": out_w,
                "image_id": image_id,
                "captcha_string": text,
                "annotations": anns,
                "source": "synthetic",
            }

    def _id_str(self, n: int) -> str:
        """
        Format image ID with consistent zero-padding for sorting.

        Zero-padding ensures consistent lexicographic ordering across filesystem
        operations. Without padding, "10.png" would sort before "2.png",
        corrupting dataset ordering and potentially misaligning labels.

        Args:
            n: Numeric image index

        Returns:
            Zero-padded 6-digit image ID string
        """

        return f"{n:06d}"


if __name__ == "__main__":
    """
    Main dataset generation pipeline with deterministic seeding.
    
    Creates both training and validation splits using a fixed random seed
    for reproducible dataset generation across runs.
    """
    # Deterministic seed for reproducible augmentation patterns

    set_seed(545644)

    generator = DatasetGenerator(
            synth_root=DATASET_ROOT,
            existing_root=EXISTING_IMAGE_DIR,
            part=PART,
            out_w=W,
            out_h=H,
    )
    # Generate training split - largest memory and time requirement
    generator.write_split("train", NUM_TRAIN)
    # Generate validation split
    generator.write_split("val", NUM_VAL)

    print("Done generating dataset under", DATASET_ROOT / PART)
