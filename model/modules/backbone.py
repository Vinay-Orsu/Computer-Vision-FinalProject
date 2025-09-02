import torch

from model.modules.residual_convolution import ResidualConv
from model.modules.residual_deformable_convolution import ResidualDeformableConvolutionModule
from model.modules.triplet_attention import TripletAttention

class Backbone(torch.nn.Module):
    """
    CNN backbone with 4 stages for feature extraction
    reduces input by 8x and outputs 512-channel features
    uses residual blocks + triplet attention for better representation learning
    """
    def __init__(self, in_ch=3):
        """
        Initialize the Backbone module.
        Args:
            in_ch (int): Number of input channels. Default is 3 for RGB images.
        """
        super().__init__()

        # Stage 1: replace typical 7x7 conv with 3 consecutive 3x3 convs
        # last layer has stride=2 for 2x spatial downsampling
        self.stage1 = torch.nn.Sequential(
            ResidualConv(in_ch, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=1, padding=1),
            ResidualConv(64, 64, kernel_size=3, stride=2, padding=1),
        )
        self.tda1 = TripletAttention()

        # Stage 2: similar structure but with 128 channels
        # last layer downsamples by 2x again (total 4x reduction so far)
        self.stage2 = torch.nn.Sequential(
            ResidualConv(64, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=1, padding=1),
            ResidualConv(128, 128, kernel_size=3, stride=2, padding=1),
        )
        self.tda2 = TripletAttention()
        
        # Stage 3: switch to deformable convolution for better feature adaptation
        # downsample by 2x again (total 8x reduction)
        self.stage3 = ResidualDeformableConvolutionModule(128, 256, kernel_size=3, stride=2, padding=1)
        self.tda3 = TripletAttention()
        # Stage 4: final feature extraction with deformable conv
        # no downsampling here, just increase channels to 512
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
        # stage 1: input channels >> 64 channels, 2x downsample
        x = self.stage1(x)
        x = self.tda1(x) #apply triplet attention mechanism
        # stage 2: 64 >> 128 channels, 2x downsample  
        x = self.stage2(x)
        x = self.tda2(x)
        # stage 3: 128 >> 256 channels, 2x downsample (deformable conv)
        x = self.stage3(x)
        x = self.tda3(x)
        # stage 4: 256 >> 512 channels, no downsample (deformable conv)
        x = self.stage4(x)
        x = self.tda4(x)
        return x # final shape: (B, 512, H/8, W/8)
