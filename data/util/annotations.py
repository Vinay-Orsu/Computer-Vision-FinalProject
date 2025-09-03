"""Annotation helpers for oriented polygons and bounding boxes."""

from __future__ import annotations
from typing import Dict, List, Tuple


def annotation_from_poly(
    poly: List[Tuple[float, float]], x: int, y: int, category_id: int
) -> Dict:
    """
    Compute axis-aligned and oriented boxes from a polygon and placement.
    """
    
    # Convert local polygon coordinates to absolute image coordinates
    poly_abs = [(px + x, py + y) for px, py in poly]
    # Extract coordinate ranges for axis-aligned bounding box
    xs, ys = zip(*poly_abs)
    xmin, ymin, xmax, ymax = min(xs), min(ys), max(xs), max(ys)
    # Compute dimensions and center point for center-based representation
    w_box, h_box = (xmax - xmin), (ymax - ymin)
    xc, yc = (xmin + 0.5 * w_box), (ymin + 0.5 * h_box)
    return {
        "bbox_xyxy": [float(xmin), float(ymin), float(xmax), float(ymax)],
        "bbox_center": [float(xc), float(yc), float(w_box), float(h_box)],
        "oriented_bbox": [float(v) for p in poly_abs for v in p], #Flattened coordinates
        "category_id": category_id,
    }


__all__ = ["annotation_from_poly"]
