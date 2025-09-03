"""CNN backbone architecture for text recognition."""

import torch

from model.modules.residual_convolution import ResidualConv
from model.modules.residual_deformable_convolution import (
    ResidualDeformableConvolutionModule,
)
from model.modules.triplet_attention import TripletAttention


class Backbone(torch.nn.Module):
    """
    CNN backbone that stacks residual and deformable conv blocks with Triplet Attention.

    Args:
        in_ch: Number of input channels (default: 3 for RGB).
    """

    def __init__(self, in_ch=3):
        super().__init__()

        self.stage1 = torch.nn.Sequential(
            ResidualConv(in_ch, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=2, padding=1),
        )
        self.tda1 = TripletAttention()

        self.stage2 = torch.nn.Sequential(
            ResidualConv(64, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=2, padding=1),
        )
        self.tda2 = TripletAttention()

        self.stage3 = ResidualDeformableConvolutionModule(
            128, 256, kernel_size=3, stride=2, padding=1
        )
        self.tda3 = TripletAttention()

        self.stage4 = ResidualDeformableConvolutionModule(
            256, 512, kernel_size=3, stride=1, padding=1
        )
        self.tda4 = TripletAttention()

    def forward(self, x):
        """
        Execute forward pass through the backbone.

        Args:
            x: Input tensor [batch, channels, height, width]

        Returns:
            Feature tensor [batch, 512, height/8, width/8]
        """

        x = self.stage1(x)
        x = self.tda1(x)

        x = self.stage2(x)
        x = self.tda2(x)

        x = self.stage3(x)
        x = self.tda3(x)

        x = self.stage4(x)
        x = self.tda4(x)

        return x
