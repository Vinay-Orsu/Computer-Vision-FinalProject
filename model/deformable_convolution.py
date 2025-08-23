import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d


class ResidualDeformableConvolutionModule(nn.Module):
    """
    Deformable 2D convolution (no mask) with a residual connection and implemented with torchvision.ops.DeformConv2d.
    The GELU activation function is applied to the output tensor.

    Serves as a drop-in replacement for a standard 3x3 Conv2d:
    - Learns sampling offsets via an internal 3x3 conv.
    - Supports configurable stride, padding, dilation, groups, and deformable_groups.
    - No modulation mask is used as we already use triplet attention (pure offset-based deformable conv).

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size (default 3).
        stride: Convolution stride (default 1).
        padding: Convolution padding (default 1).
        dilation: Convolution dilation (default 1).
        groups: Convolution groups (default 1).
        deformable_groups: Number of deformable groups (default 1).
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        deformable_groups: int = 1,
    ):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            raise ValueError("This module expects an integer kernel_size (e.g., 3).")

        if kernel_size % 2 == 0:
            raise ValueError("This module expects an odd integer kernel_size (e.g., 3).")

        self.deformable_groups = deformable_groups

        # Main deformable convolution (no mask).
        self.conv = DeformConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            # No bias as we use BatchNorm.
            bias=False,
        )

        # Offsets: 2 * k * k per deformable group
        k = kernel_size
        offset_channels = 2 * k * k * deformable_groups
        self.offset_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=offset_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            # No bias as we use BatchNorm.
            bias=False,
        )

        # Initialize offsets to zero so it starts as a regular conv behavior
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

        # BatchNorm after deformable conv
        self.bn = nn.BatchNorm2d(out_channels)

        # Residual path (downsample if shape/stride mismatch)
        self.residual_path = nn.Sequential(
                # No bias as we use BatchNorm.
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            ) if stride != 1 or in_channels != out_channels else None

        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Predict offsets and apply deformable convolution
        offset = self.offset_conv(x)
        out = self.conv(x, offset)
        out = self.bn(out)

        identity = x  if self.residual_path is None else self.residual_path(x)

        return self.activation(out + identity)
