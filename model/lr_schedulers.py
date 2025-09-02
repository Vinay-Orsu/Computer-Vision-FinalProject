from __future__ import annotations

import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

def warmup_cosine_scheduler(optimizer: Optimizer, warmup_steps: int,total_steps: int, min_lr_ratio: float = 0.1, last_step: int = -1) -> LRScheduler:
    """
    Create a learning rate scheduler with linear warmup followed by cosine decay.
    
    Implements a two-phase training strategy: gradual warmup prevents early training
    instability from large learning rates, while cosine decay provides smooth
    convergence to a minimum rate. This schedule is widely used in transformer
    training and has proven effective for avoiding both early divergence and
    late-training stagnation.
    
    The cosine decay phase uses the formula:
    lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π * progress))
    
    Args:
        optimizer: PyTorch optimizer to schedule
        warmup_steps: Linear ramp-up duration. Set to 0 to skip warmup entirely.
        total_steps: Complete training duration in optimizer steps
        min_lr_ratio: Final learning rate as fraction of initial rate (0.0-1.0).
                     Prevents complete learning stagnation in late training.
        last_step: Starting step for resumption. Use -1 for fresh training.
        
    Returns:
        LambdaLR scheduler that modifies optimizer learning rates
        
    Raises:
        ValueError: If parameters are outside the valid ranges
    """
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    if not (0 <= warmup_steps <= total_steps):
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps <= total_steps")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must be in [0, 1]")
    # Calculate decay phase duration - minimum 1 step prevents division by zero
    decay_steps = max(1, total_steps - warmup_steps)

    def lr_factor(step: int) -> float:
        """
        Compute learning rate multiplier for current training step.
        
        Returns factor to multiply base learning rate by. Phase 1 provides
        linear warmup from 0 to the full rate. Phase 2 applies cosine decay
        from the full rate down to the minimum ratio.
        
        Args:
            step: Current training step (0-indexed)
            
        Returns:
            Multiplicative factor for base learning rate
        """

        # Phase 1: Linear warmup prevents early training collapse
        if step < warmup_steps:
            if warmup_steps == 0:
                return 1.0
             # Gradual ramp from 0 to 1 over warmup period
            return float(step + 1) / float(warmup_steps)

        # Phase 2: Cosine decay for smooth convergence
        progress = min(1.0, (step - warmup_steps) / float(decay_steps))
        # Cosine annealing formula: smooth decay from 1.0 to min_lr_ratio
        # Uses shifted cosine to map [0,1] progress to [1.0, min_lr_ratio] output
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
 
      # LambdaLR applies the factor function to each parameter group's base learning rate
    return LambdaLR(optimizer, lr_lambda=lr_factor, last_epoch=last_step)
