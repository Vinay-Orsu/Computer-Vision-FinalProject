from __future__ import annotations

import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

# helper for creating a standard warmup + cosine LR schedule
def warmup_cosine_scheduler(optimizer: Optimizer, warmup_steps: int,total_steps: int, min_lr_ratio: float = 0.1, last_step: int = -1) -> LRScheduler:
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    if not (0 <= warmup_steps <= total_steps):
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps <= total_steps")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must be in [0, 1]")

    decay_steps = max(1, total_steps - warmup_steps)

    def lr_factor(step: int) -> float:
         """
         #first part: linear warmup from 0 to 1
         """
        if step < warmup_steps:
            if warmup_steps == 0:
                return 1.0
            return float(step + 1) / float(warmup_steps)

        #second part : cosine decay from 1 down to  minimum ratio
        progress = min(1.0, (step - warmup_steps) / float(decay_steps))
        #the actual cosine math over here
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
 
      # LambdaLR from PyTorch applies this factor to the base LR for each param group
    return LambdaLR(optimizer, lr_lambda=lr_factor, last_epoch=last_step)
