"""Learning rate schedulers for training models."""

from __future__ import annotations

import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler


def warmup_cosine_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
    last_step: int = -1,
) -> LRScheduler:
    """
    Linear warmup followed by cosine decay.
    * Warmup: linearly increases LR from 0 -> base LR to stabilize early training.
    * Decay: cosine annealing down to `min_lr_ratio * base LR` for smooth convergence.

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of warmup steps (0 = no warmup).
        total_steps: Total number of training steps.
        min_lr_ratio: Final LR as a fraction of the base LR (0–1).
        last_step: Step to resume from (-1 = start fresh).

    Returns:
        The LambdaLR scheduler.

    Raises:
        ValueError: If arguments are invalid.
    """
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    if not (0 <= warmup_steps <= total_steps):
        raise ValueError(
            "warmup_steps must satisfy 0 <= warmup_steps <= total_steps"
        )
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must be in [0, 1]")

    # Calculate decay phase duration - minimum 1 step prevents division by zero
    decay_steps = max(1, total_steps - warmup_steps)

    def lr_factor(step: int) -> float:
        """Scale factor for base LR at a given step."""

        # Linear increase during warmup
        if step < warmup_steps:
            if warmup_steps == 0:
                return 1.0
            # Gradual ramp from 0 to 1 over warmup period
            return float(step + 1) / float(warmup_steps)

        # Cosine decay for smooth convergence
        progress = min(1.0, (step - warmup_steps) / float(decay_steps))

        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )

    # LambdaLR applies the factor function to each parameter group's base learning rate
    return LambdaLR(optimizer, lr_lambda=lr_factor, last_epoch=last_step)
