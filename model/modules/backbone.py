import torch

from model.modules.residual_convolution import ResidualConv
from model.modules.residual_deformable_convolution import ResidualDeformableConvolutionModule
from model.triplet_attention import TripletAttention


class Backbone(torch.nn.Module):
    """
    Four-stage backbone, keeping the same downsampling ratio:
      1) [3x3, s=1] x2 + [3x3, s=2] -> 64  + TDA
      2) [3x3, s=1] x2 + [3x3, s=2] -> 128 + TDA
      3) DeformConv(3x3, s=2, 256)  + TDA
      4) DeformConv(3x3, s=1, 512)  + TDA

    Output feature map: (B, 512, ceil(H/8), ceil(W/8))
    """
    def __init__(self, in_ch=3):
        """
        Initialize the Backbone module.
        Args:
            in_ch (int): Number of input channels. Default is 3 for RGB images.
        """
        super().__init__()

        # Stage 1: replace 7x7, s=2 with three 3x3 layers, last one downsamples
        self.stage1 = torch.nn.Sequential(
            ResidualConv(in_ch, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=2, padding=1),
        )
        self.tda1 = TripletAttention()

        # Stage 2: replace 7x7, s=2 with three 3x3 layers, last one downsamples
        self.stage2 = torch.nn.Sequential(
            ResidualConv(64, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=2, padding=1),
        )
        self.tda2 = TripletAttention()

        # Stages 3 and 4 unchanged
        self.stage3 = ResidualDeformableConvolutionModule(128, 256, kernel_size=3, stride=2, padding=1)
        self.tda3 = TripletAttention()

        self.stage4 = ResidualDeformableConvolutionModule(256, 512, kernel_size=3, stride=1, padding=1)
        self.tda4 = TripletAttention()

    def forward(self, x):
        """
        Forward pass of the Backbone.
        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (B, 512, ceil(H/8), ceil(W/8)).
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
