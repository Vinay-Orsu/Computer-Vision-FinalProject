"""Global RNG utilities for reproducibility."""

from __future__ import annotations
from typing import Optional
import numpy as np

# Single fast RNG shared across modules
GLOBAL_RNG: np.random.Generator = np.random.default_rng()


def set_seed(seed: Optional[int]) -> None:
    """Set seed for reproducibility across NumPy RNGs."""
    if seed is None:
        return

    # Recreate a temporary bit generator of the same type with the seed,
    # then copy its state into the existing one.
    bg = GLOBAL_RNG.bit_generator
    seeded_bg = type(bg)(seed)          # e.g., PCG64(seed) if bg is PCG64
    bg.state = seeded_bg.state          # mutate state in place

    # Legacy global RNG for compatibility
    np.random.seed(seed)


__all__ = ["GLOBAL_RNG", "set_seed"]
