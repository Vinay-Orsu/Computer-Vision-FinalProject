"""Paths and I/O helpers for dataset handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def labels_path(dataset_root: Path, part: str, split: str) -> Path:
    """Get the path to the labels file for a specific dataset split."""
    return dataset_root / part / split / "labels.json"


def images_dir(dataset_root: Path, part: str, split: str) -> Path:
    """Get the path to the images directory for a specific dataset split."""
    return dataset_root / part / split / "images"


def load_labels(labels_file: Path) -> List[Dict[str, Any]]:
    """ Load and validate labels from JSON file """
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


def resolve_image_path(images_directory: Path, image_id: str) -> Path:
    """ Find image file, trying different extensions if needed."""
    
    images_directory = Path(images_directory)
    exact = images_directory / image_id
    if exact.exists():
        return exact

    p = Path(image_id)
    stem, suffix = p.stem, p.suffix.lower()
    file_extensions = (".png", ".jpg", ".jpeg")

    if suffix:
        
        cand = images_directory / f"{stem}{suffix}"
        if cand.exists():
            return cand
        for ext in file_extensions:
            cand = images_directory / f"{stem}{ext}"
            if cand.exists():
                return cand
    else:
        for ext in file_extensions:
            cand = images_directory / f"{image_id}{ext}"
            if cand.exists():
                return cand
    # Last resort: glob matching
    matches = list(images_directory.glob(stem + ".*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Image {image_id} not found in {images_directory}")


__all__ = ["labels_path", "images_dir", "load_labels", "resolve_image_path"]
