import torch
from torch import nn
from abc import ABC, abstractmethod

from torch.nn import Dropout


class ResidualModule(nn.Module, ABC):
    """
    A lightweight superclass that encapsulates the common residual pattern:

      y = activation( main(x) + residual(x) )

    Subclasses only need to implement `forward_main(x) -> torch.Tensor`
    that produces the main-branch output (typically conv -> norm).

    This class automatically:
      - Builds a 1x1 projection residual path when in/out channels or stride differ.
      - Applies the residual addition and activation.

    Usage:
      class MyResidualBlock(ResidualModule):
          def __init__(self, in_ch, out_ch, stride=1, activation=None):
              super().__init__(in_channels=in_ch, out_channels=out_ch, stride=stride, activation=activation)
              self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
              self.bn = nn.BatchNorm2d(out_ch)

          def forward_main(self, x: torch.Tensor) -> torch.Tensor:
              return self.bn(self.conv(x))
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

        # Residual path (projection when shape/stride mismatch)
        if self.stride != 1 or self.in_channels != self.out_channels:
            self.residual_path = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=self.stride, bias=False),
                nn.BatchNorm2d(self.out_channels),
            )
        else:
            self.residual_path = None

        # Dropout regularization
        self.drop2d = nn.Dropout2d(p=p_drop2d)

        # Post-add activation
        self.activation = nn.GELU()

    @abstractmethod
    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the main branch output (e.g., conv -> norm).
        Do not apply activation or add residual here.
        """
        raise NotImplementedError

    def project_identity(self, x: torch.Tensor) -> torch.Tensor:
        """Project identity through residual path if needed."""
        if self.residual_path is None:
            return x
        return self.residual_path(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual addition and activation."""
        out = self.forward_main(x)
        out = self.drop2d(out)
        identity = self.project_identity(x)
        return self.activation(out + identity)