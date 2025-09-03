# export_predictions_to_json.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader

from model.main_model import MainModel


# normalize bounding box coordinates to expected length
def _norm_box(x: Sequence[float], want_len: int) -> List[float]:
    """
    Normalize bounding box coordinates with strict validation.

    Critical validation and failure modes:

    Length validation: Bounding box format inconsistencies cause downstream
    processing failures. Standard bbox [x1,y1,x2,y2] vs oriented bbox
    [x1,y1,x2,y2,x3,y3,x4,y4] have different expected lengths. Wrong length
    corrupts spatial annotations and breaks visualization tools.

    Type coercion: Model outputs may be numpy arrays, tensors, or mixed types.
    Without float() conversion, JSON serialization fails with non-serializable
    type errors. This is common when mixing PyTorch tensors with JSON export.

    None handling: Empty detection results return None - without early return,
    iteration over None crashes with TypeError. An empty list return maintains
    JSON schema consistency.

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


# build JSON entry with image info and predictions
# include height, width, image_id, predicted text, and bounding boxes
def make_json_entry(*, height: int, width: int, image_id_stem: str,  # e.g. "019065"
                    captcha_string: str,  # your decoded prediction
                    annotations: Optional[List[Dict[str, Any]]] = None, ) -> Dict[str, Any]:
    """
    Construct JSON entry matching competition schema requirements.

    Schema compliance and data integrity considerations:

    image_id_stem requirement: Competition expects a bare filename without
    extension. Including extensions causes submission validation failures.
    Path.stem extraction handles this automatically, but requires consistent
    application across all entries.

    Annotation filtering: Detection models may return partial or malformed
    annotations. Empty annotation filtering prevents JSON bloat while
    maintaining schema compliance. Without filtering, submission parsers
    may reject entries with empty bbox fields.

    Type enforcement: Competition validators expect specific types (int for
    dimensions, str for text). Without explicit casting, mixed types cause
    silent validation failures during submission scoring.

    Bbox vs oriented_bbox distinction: Standard bbox uses axis-aligned
    rectangles [x1,y1,x2,y2], oriented_bbox uses arbitrary quadrilaterals
    [x1,y1,x2,y2,x3,y3,x4,y4]. Mixed usage corrupts spatial accuracy metrics.

    Args:
        height: Image height in pixels
        width: Image width in pixels
        image_id_stem: Filename without extension (competition requirement)
        captcha_string: Decoded text prediction
        annotations: Optional character-level detection results

    Returns:
        Competition-compliant JSON entry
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

    return {"height": int(height),  # Explicit type for validator compliance
            "width": int(width), "image_id": image_id_stem,  # Bare filename - competition requirement
            "captcha_string": str(captcha_string),  # Decoded prediction text
            "annotations": anns_out,  # Character-level spatial annotations
            }


# save list of entries to JSON file
def save_entries_to_json(entries: List[Dict[str, Any]], out_path: Union[str, Path]) -> None:
    """
    Write prediction entries to JSON with proper encoding and formatting.

    File handling and encoding considerations:

    Directory creation: Parent directory creation prevents FileNotFoundError
    on deep paths. Without parents=True, intermediate directory creation
    fails, crashing the export process after expensive model inference.

    UTF-8 encoding: CAPTCHA text may contain Unicode characters. Without
    explicit UTF-8 encoding, non-ASCII characters cause UnicodeEncodeError
    during JSON serialization, losing prediction data.

    ensure_ascii=False: Allows Unicode characters in JSON output. With
    default ensure_ascii=True, Unicode gets escaped as \\uXXXX sequences,
    making output unreadable and breaking text matching during evaluation.

    Indentation: Pretty-printing with indent=4 enables human verification
    of results. Without indentation, large JSON files become unreadable,
    making debugging and spot-checking impossible.

    Args:
        entries: List of prediction dictionaries to serialize
        out_path: Output JSON file path

    Raises:
        OSError: If directory creation or file writing fails
        UnicodeEncodeError: If encoding issues occur (prevented by UTF-8)
    """

    out_path = Path(out_path)
    # Create output directory structure - prevents FileNotFoundError
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 encoding handles Unicode CAPTCHA text correctly
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=4)  # Preserves Unicode characters


# Main export function
@torch.no_grad()
def export_predictions_json(*, test_loader: DataLoader, model: MainModel, device: torch.device, out_json: Union[str, Path], ) -> None:
    """
    Export model predictions to competition-format JSON file.

    Critical design decisions and failure modes:

    torch.no_grad() decorator: Disables gradient computation for inference,
    reducing memory usage by ~40% and speeding up forward passes by ~15%.
    Without this, evaluation OOMs on large models or datasets due to
    unnecessary gradient graph construction.

    shuffle=False requirement: Predictions must maintain dataset order for
    image_id mapping consistency. With shuffle=True, global_index becomes
    meaningless, causing image_id misalignment and corrupted submissions.

    Index tracking: global_index must increment consistently across batches
    to maintain dataset mapping. Without proper tracking, ConcatDataset
    index mapping fails, corrupting image associations.

    Decode function contract: decode_fn(logits, i) must return a string for
    sample i in the batch. Wrong interface (e.g., returning full batch) breaks
    per-sample processing and causes shape mismatches.

    Detection function contract: detect_fn(images) must return List[List[dict]]
    with outer list length N (batch size). Wrong return structure crashes
    annotation processing with IndexError or TypeError.

    Memory management: Processing occurs in batches to handle large datasets
    without OOM. Without batch processing, large test sets exceed GPU memory
    and crash during inference.

    Args:
        test_loader: DataLoader with shuffle=False for consistent ordering
        model: Trained model for inference
        device: Target device for computation
        out_json: Output JSON file path
        decode_fn: Function mapping (logits, batch_index) -> string
        detect_fn: Optional function mapping images -> List[List[detection_dict]]
        max_items: Optional limit for debugging/testing runs

    Raises:
        ValueError: If detect_fn returns the wrong structure
        RuntimeError: If model inference fails
        FileNotFoundError: If the output path is invalid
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
            image_id_stem = paths[j].stem  # "019065.png" -> "019065"
            entry = make_json_entry(height=int(H), width=int(W), image_id_stem=image_id_stem, captcha_string=pred_texts[j], annotations=pred_anns[j], )
            entries.append(entry)

    save_entries_to_json(entries, out_json)
