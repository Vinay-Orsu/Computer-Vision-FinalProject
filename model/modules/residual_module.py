"""
Abstract residual module providing automatic projection and gradient flow management.

This base class implements the fundamental residual connection pattern with automatic
shape matching, regularization, and activation. Enables flexible residual block
design while ensuring correct gradient flow and dimensional compatibility across
diverse CNN architectures.
"""

from abc import ABC, abstractmethod
import torch
from torch import nn


class ResidualModule(nn.Module, ABC):
    """
    Abstract base for residual blocks with optional projection.
    
    Args:
        in_channels: Input feature channels, must match tensor dimensions
        out_channels: Output feature channels, determine representation capacity
        stride: Spatial downsampling factor, affects projection necessity 
        p_drop2d: Spatial dropout probability, controls regularization strength    
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        p_drop2d: float = 0.1
    ):
        super().__init__()

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = int(stride)

        # Projection path if shape changes
        if self.stride != 1 or self.in_channels != self.out_channels:
            self.residual_path = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=self.stride, bias=False),
                nn.BatchNorm2d(self.out_channels),
            )
        else:
            self.residual_path = None

        self.drop2d = nn.Dropout2d(p=p_drop2d)
        self.activation = nn.GELU()

    @abstractmethod
    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """Define main path (to be implemented by subclasses)."""
        raise NotImplementedError
    
    def project_identity(self, x: torch.Tensor) -> torch.Tensor:
        """Project identity if channels/stride differ."""
        if self.residual_path is None:
            return x
        return self.residual_path(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with residual connection, dropout, and activation."""
        out = self.forward_main(x)
        out = self.drop2d(out)
        identity = self.project_identity(x)
        return self.activation(out + identity)
