"""Global RNG utilities for reproducibility."""

from __future__ import annotations

from typing import Optional
import numpy as np

# Single fast RNG shared across modules
GLOBAL_RNG: np.random.Generator = np.random.default_rng()


def set_seed(seed: Optional[int]) -> None:
    """Set seed for reproducibility across NumPy RNGs.

    - Seeds the shared Generator used in this package (GLOBAL_RNG).
    - Also seeds legacy NumPy global RNG for any incidental uses.
    """
    global GLOBAL_RNG
    if seed is None:
        return
    GLOBAL_RNG = np.random.default_rng(seed)
    # Seed legacy global RNG for compatibility with external code
    np.random.seed(seed)


__all__ = ["GLOBAL_RNG", "set_seed"]
