import torch
from torch import nn
from abc import ABC, abstractmethod

from torch.nn import Dropout


class ResidualModule(nn.Module, ABC):
    # base class for residual blocks - handles skip connections and projections automatically
    # subclasses just implement forward_main() with their specific conv/norm operations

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

        # Residual path (projection when shape/stride mismatch)
        if self.stride != 1 or self.in_channels != self.out_channels:
            self.residual_path = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=self.stride, bias=False),
                nn.BatchNorm2d(self.out_channels),
            )
        else:
            self.residual_path = None

        # dropout for the regularization
        self.drop2d = nn.Dropout2d(p=p_drop2d)

        # activation after the residual addition
        self.activation = nn.GELU()
     # compute main branch - conv/norm without activation or residual
    @abstractmethod
    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the main branch output (e.g., conv -> norm).
        Do not apply activation or add residual here.
        """
        raise NotImplementedError
    # apply projection if input/output shapes don't match
    def project_identity(self, x: torch.Tensor) -> torch.Tensor:
        """Project identity through residual path if needed."""
        if self.residual_path is None:
            return x
        return self.residual_path(x)
    # forward pass with dropout, residual connection, and activation
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual addition and activation."""
        out = self.forward_main(x)
        out = self.drop2d(out)
        identity = self.project_identity(x)
        return self.activation(out + identity)
