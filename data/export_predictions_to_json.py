"""Export model predictions to formatted JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader

from model.main_model import MainModel


def _norm_box(x: Sequence[float], want_len: int) -> List[float]:
    """
    Normalize bounding box coordinates with strict validation.

    Args:
        x: Coordinate sequence from detection model
        want_len: Expected coordinate count (4 for bbox, 8 for oriented_bbox)

    Returns:
        Validated float coordinate list

    Raises:
        ValueError: If the coordinate count doesn't match the expected format
    """
    if x is None:
        return []  # Maintains JSON schema consistency for empty detections
    # Type normalization prevents JSON serialization errors
    xs = [float(v) for v in x]
    # Strict length validation catches format inconsistencies early
    if len(xs) != want_len:
        raise ValueError(f"Expected list length {want_len}, got {len(xs)}")
    return xs


def make_json_entry(
    *,
    height: int,
    width: int,
    image_id_stem: str,
    captcha_string: str,
    annotations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Construct formatted JSON entry.

    Args:
        height: Image height in pixels
        width: Image width in pixels
        image_id_stem: Filename without extension
        captcha_string: Decoded text prediction
        annotations: Optional character-level detection results

    Returns:
        Formatted JSON entry
    """
    anns_out: List[Dict[str, Any]] = []
    # Process annotations with strict validation and filtering
    for ann in annotations or []:
        out: Dict[str, Any] = {}
        # Standard axis-aligned bounding box processing
        if "bbox" in ann and ann["bbox"] is not None:
            out["bbox"] = _norm_box(ann["bbox"], 4)
        # Oriented bounding box for rotated text detection
        if "oriented_bbox" in ann and ann["oriented_bbox"] is not None:
            out["oriented_bbox"] = _norm_box(ann["oriented_bbox"], 8)
        # Character category (ASCII code or class index)
        if "category_id" in ann and ann["category_id"] is not None:
            out["category_id"] = int(ann["category_id"])
        # Only include non-empty annotations to prevent JSON bloat
        if out:
            anns_out.append(out)

    return {
        "height": int(height),  # Explicit type for validator compliance
        "width": int(width),
        "image_id": image_id_stem,  # filename
        "captcha_string": str(captcha_string),  # Decoded prediction text
        "annotations": anns_out,  # Character-level spatial annotations
    }


def save_entries_to_json(
    entries: List[Dict[str, Any]], out_path: Union[str, Path]
) -> None:
    """
    Write prediction entries to JSON with proper encoding and formatting.

    Args:
        entries: List of prediction dictionaries to serialize
        out_path: Output JSON file path
    """

    out_path = Path(out_path)
    # Create output directory structure - prevents FileNotFoundError
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 encoding handles Unicode CAPTCHA text correctly
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=4)


@torch.no_grad()
def export_predictions_json(
    *,
    test_loader: DataLoader,
    model: MainModel,
    device: torch.device,
    out_json: Union[str, Path],
) -> None:
    """
    Export model predictions to cJSON file.

    Args:
        test_loader: DataLoader
        model: Trained model for inference
        device: Target device for computation
        out_json: Output JSON file path
        decode_fn: Function mapping (logits, batch_index) -> string
        detect_fn: Optional function mapping images -> List[List[detection_dict]]
        max_items: Optional limit for debugging/testing runs
    """

    # Ensure evaluation mode - disables dropout/batchnorm randomness
    model.eval().to(device)

    entries: List[Dict[str, Any]] = []
    for batch in test_loader:
        paths = batch["paths"]
        images = batch["images"].to(device)  # [N, C, H, W]
        N, _, H, W = images.shape

        logits, lenghts = model.logits_and_lengths(images)
        pred_texts = model.greedy_decode_to_str(logits, lenghts)

        # Empty annotations for text-only predictions
        pred_anns = [[] for _ in range(N)]

        # Build JSON entries maintaining dataset order
        for j in range(N):
            image_id_stem = paths[j].stem
            entry = make_json_entry(
                height=int(H),
                width=int(W),
                image_id_stem=image_id_stem,
                captcha_string=pred_texts[j],
                annotations=pred_anns[j],
            )
            entries.append(entry)

    save_entries_to_json(entries, out_json)
