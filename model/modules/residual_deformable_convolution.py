import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d
from model.modules.residual_module import ResidualModule


class ResidualDeformableConvolutionModule(ResidualModule):
    """
    # deformable convolution block with residual connection
    # learns adaptive sampling offsets for better feature extraction
    # drop-in replacement for regular conv with learnable geometry
    # no modulation mask since we use triplet attention separately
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
        # setup deformable convolution with residual connection
        # in_channels/out_channels: input and output channel counts
        # kernel_size: conv kernel size (must be odd, default 3)
        # stride/padding/dilation: standard conv parameters
        # groups: regular conv groups, deformable_groups: deformable conv groups

        super().__init__(in_channels=in_channels, out_channels=out_channels, stride=stride)
        #validate the kernel size
        if isinstance(kernel_size, (tuple, list)):
            raise ValueError("This module expects an integer kernel_size (e.g., 3).")
        if kernel_size % 2 == 0:
            raise ValueError("This module expects an odd integer kernel_size (e.g., 3).")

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
            bias=False,  # No bias as we use BatchNorm.
        )

        # offset prediction network
        # needs 2 * k * k offsets per deformable group (x and y offsets for each kernel position)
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
            bias=True,  # Keep bias to allow clean zero initialization
        )

        # Initialize offsets to zero so it starts as a regular conv behavior
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

        # batch normalization after deformable conv
        self.bn = nn.BatchNorm2d(out_channels)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        # main forward path - predict offsets, then apply deformable conv
        # (residual addition and activation handled by parent ResidualModule)

        #predict sampling offsets for the deformable convolution
        offset = self.offset_conv(x)
        #apply deformable convolution with the predicted offsets
        out = self.conv(x, offset)
        #apply the batch normalization
        return self.bn(out)
