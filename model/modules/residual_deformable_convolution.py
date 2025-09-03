"""Deformable convolution block with learnable spatial sampling for geometric adaptation."""

import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d
from model.modules.residual_module import ResidualModule


class ResidualDeformableConvolutionModule(ResidualModule):
    """
    Residual block with a deformable convolution and BatchNorm.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Size of the convolution kernel.
        stride: Stride of the convolution.
        padding: Padding for the convolution.
        dilation: Dilation for the convolution.
        groups: Number of groups for the convolution.
        deformable_groups: Number of deformable groups.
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
        super().__init__(
            in_channels=in_channels, out_channels=out_channels, stride=stride
        )

        if isinstance(kernel_size, (tuple, list)):
            raise ValueError("This module expects an integer kernel_size .")
        if kernel_size % 2 == 0:
            raise ValueError("This module expects an odd integer kernel_size.")

        self.deformable_groups = deformable_groups

        # Main deformable convolution layer
        self.conv = DeformConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,  # BatchNorm provides bias parameter
        )

        # Offset predictor (2 values per kernel location)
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
            bias=True,
        )

        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

        self.bn = nn.BatchNorm2d(out_channels)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """Apply deformable conv + BatchNorm."""
        offset = self.offset_conv(x)
        out = self.conv(x, offset)
        return self.bn(out)
