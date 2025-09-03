"""
CNN backbone architecture for text recognition with progressive feature extraction.

This module implements a four-stage hierarchical pipeline combining standard and 
deformable convolutions with triplet attention.
"""
import torch

from model.modules.residual_convolution import ResidualConv
from model.modules.residual_deformable_convolution import ResidualDeformableConvolutionModule
from model.modules.triplet_attention import TripletAttention


class Backbone(torch.nn.Module):
    """
    Hierarchical CNN backbone with progressive downsampling and adaptive convolutions.
    
    Architectural design principles:
    
    Four-stage progression: Extracts features from low-level edges to high-level 
    semantic representations. Each stage increases feature complexity while 
    reducing spatial dimensions.
    
    Spatial downsampling strategy: Reduces input dimensions by factor of 8 total.
    Balances spatial detail preservation with computational efficiency needed
    for transformer processing.
    
    Channel expansion: Progressive increase provides sufficient representational capacity
    for character recognition while managing parameter count.
    
    Residual connections: Enable gradient flow across the network layers.
    
    Deformable convolution integration: Standard convolutions in early stages
    capture regular features, deformable convolutions in later stages adapt
    to geometric distortions common in CAPTCHA text.
    
    Attention mechanisms: TripletAttention after each stage enhances rotation and deformation
    invariance important for CAPTCHAs.
    """

    def __init__(self, in_ch=3):
        """
        Initialize the backbone with progressive feature extraction stages.
        
        Design considerations:
        - Supports common input formats (grayscale=1, RGB=3, RGBA=4 channels)
        - Progressive spatial reduction through learned downsampling
        - Transition from standard to deformable convolutions for distortion handling
        - Attention integration after each processing stage
        
        Args:
            in_ch: Input image channels (typically 3 for RGB)
        """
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

        self.stage3 = ResidualDeformableConvolutionModule(128, 256, kernel_size=3, stride=2, padding=1)
        self.tda3 = TripletAttention()

        self.stage4 = ResidualDeformableConvolutionModule(256, 512, kernel_size=3, stride=1, padding=1)
        self.tda4 = TripletAttention()

    def forward(self, x):
        """
        Execute hierarchical feature extraction with attention enhancement.
        
        Processing flow:
        - Sequential stage processing with progressive feature abstraction
        - Attention applied after each stage for feature refinement
        - Spatial dimensions reduced by factor of 8 total
        - Channel count increased to 512 for rich representation
        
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
