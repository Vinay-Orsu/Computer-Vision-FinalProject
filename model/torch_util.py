from __future__ import annotations
from typing import Sequence, Tuple, Optional
import torch


def move_to(device: torch.device, *tensors: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    return tuple(t.to(device, non_blocking=True) for t in tensors)


def detach_cpu(x: torch.Tensor) -> torch.Tensor:
    return x.detach().cpu()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def concat_targets(targets: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat(list(targets), dim=0)