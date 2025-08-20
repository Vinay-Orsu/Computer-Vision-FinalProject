from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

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
    # README indicates .png filenames. Keep it strict to avoid ambiguity.
    img_path = images_dir / f"{image_id}.png"
    if not img_path.exists():
        # Provide a clearer error so users can fix pathing issues quickly.
        raise FileNotFoundError(f"Image not found for image_id '{image_id}': {img_path}")
    return img_path.resolve()