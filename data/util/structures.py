"""Lightweight data containers used across data utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class Sample:
    """Container for a single labeled sample and resolved image path."""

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


__all__ = ["Sample"]
