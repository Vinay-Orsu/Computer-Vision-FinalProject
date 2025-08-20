from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional, Union
from util import labels_path, images_dir, load_labels, resolve_image_path, Sample


def load_random_sample(
    dataset_root: Union[str, Path],
    part: str = "part2",
    split: str = "train",
    seed: Optional[int] = None,
) -> Sample:
    """
    Select a random image and return its metadata + image path as a Sample.
    """
    dataset_root = Path(dataset_root)
    labels_file = labels_path(dataset_root, part, split)
    images_dir_path = images_dir(dataset_root, part, split)

    entries = load_labels(labels_file)

    rng = random.Random(seed)
    entry = rng.choice(entries)

    # Required fields with minimal validation
    for key in ("height", "width", "image_id", "captcha_string", "annotations"):
        if key not in entry:
            raise KeyError(f"Entry missing required key '{key}'. Entry: {entry}")

    image_path = resolve_image_path(images_dir_path, str(entry["image_id"]))

    return Sample(
        height=int(entry["height"]),
        width=int(entry["width"]),
        image_id=str(entry["image_id"]),
        captcha_string=str(entry["captcha_string"]),
        annotations=list(entry["annotations"]),
        image_path=image_path,
    )


def load_sample_by_image_id(
    dataset_root: Union[str, Path],
    image_id: str,
    part: str = "part2",
    split: str = "train",
) -> Sample:
    """
    Load a specific sample by image_id and return a Sample.
    """
    dataset_root = Path(dataset_root)
    labels_file = labels_path(dataset_root, part, split)
    images_dir_path = images_dir(dataset_root, part, split)

    entries = load_labels(labels_file)
    matches = [e for e in entries if str(e.get("image_id")) == str(image_id)]
    if not matches:
        raise ValueError(f"image_id '{image_id}' not found in {labels_file}")
    entry = matches[0]

    image_path = resolve_image_path(images_dir_path, str(entry["image_id"]))

    return Sample(
        height=int(entry["height"]),
        width=int(entry["width"]),
        image_id=str(entry["image_id"]),
        captcha_string=str(entry["captcha_string"]),
        annotations=list(entry["annotations"]),
        image_path=image_path,
    )


if __name__ == "__main__":
    # Example: print as JSON if Sample is a dataclass
    res = load_random_sample("/home/moritz/UTN_classes/ComputerVision/ComputerVisionProject/data/cv_dataset")
    try:
        print(json.dumps(res.as_dict(), ensure_ascii=False, indent=2))
    except TypeError:
        print(res)