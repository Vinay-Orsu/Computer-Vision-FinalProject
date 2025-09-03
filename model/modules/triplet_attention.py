"""
Triplet attention module for cross-dimensional feature interaction in CNNs.

This module implements the triplet attention mechanism that captures dependencies across
three dimensions (height, width, and spatial) through rotation operations and residual
transformations. Critical for text recognition, where character features benefit from
multi-dimensional attention patterns that standard attention mechanisms miss.
"""

import torch
import torch.nn as nn

# Taken directly from the official paper implementation, with minor changes:
# https://github.com/landskape-ai/triplet-attention/blob/master/MODELS/triplet_attention.py


class BasicConv(nn.Module):
    """
    Fundamental convolution building block with normalization and activation.
    
    Design principles:
    - BatchNorm applied after convolution, following standard CNN conventions
    - GELU activation provides smooth gradients compared to ReLU
    - Bias is disabled when BatchNorm is used to prevent parameter redundancy
    - Configurable components enable flexible building block usage
    """

    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        gelu=True,
        bn=True,
        bias=False,
    ):
        

        super(BasicConv, self).__init__()
        self.out_channels = out_planes

        # Core convolution without bias when using BatchNorm
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,  # Disabled with BatchNorm to prevent parameter redundancy
        )

        # BatchNorm with attention-optimized parameters for stability
        self.bn = (
            (nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True))
            if bn
            else None
        )

        # GELU activation for smooth attention weight gradients
        self.gelu = nn.GELU() if gelu else None

    def forward(self, x):
        """Execute convolution -> normalization --> activation sequence."""

        # Convolution applies learned spatial transformations for attention
        x = self.conv(x)

        # Normalization stabilizes attention weight distributions across training
        if self.bn is not None:
            x = self.bn(x)
        # Smooth activation preserves attention weight gradient quality
        if self.gelu is not None:
            x = self.gelu(x)
        return x


class ChannelPool(nn.Module):
    """
    Channel wise pooling for spatial attention weight computation.
    
    Combines max and average pooling to capture both salient features
    and global context. Reduces channel dimension from C to 2 for
    efficient spatial attention computation while preserving spatial
    dimensions for attention map alignment.
    """
    

    def forward(self, x):
        """
        Compress channel information while preserving spatial structure.
        """
        return torch.cat(
            (
                torch.max(x, 1)[0].unsqueeze(
                    1
                ),  # Max pooling captures salient features
                torch.mean(x, 1).unsqueeze(1),
            ),  # Average pooling provides global context
            dim=1,
        )


class SpatialGate(nn.Module):
    """
    Spatial attention gate generating attention weights for feature enhancement.

    Spatial attention architecture and effectiveness analysis:

    7x7 kernel selection: A Larger receptive field captures the spatial context
    necessary for effective attention computation. Smaller kernels (3x3) miss
    long-range spatial dependencies that determine attention focus. Larger
    kernels (11x11+) increase computation quadratically without proportional
    attention quality improvement. 7x7 provides optimal context-computation
    trade-off for spatial attention.

    Sigmoid activation necessity: Maps attention weights to [0,1] range, enabling
    multiplicative gating. Without a sigmoid, unbounded attention weights cause
    feature magnitude explosion or suppression, destroying feature distributions.
    Alternative activations (tanh, softmax) either provide a  wrong range or
    normalize across spatial locations, reducing attention flexibility.

    Channel pooling integration: Two-channel input from ChannelPool provides
    sufficient information for spatial attention without the  computational overhead
    of full channel processing. Single-channel input would lose information
    diversity, and many-channel input would increase computation quadratically
    without attention quality gains.

    No activation in spatial conv: Final convolution uses linear activation
    (gelu=False) because sigmoid provides necessary non-linearity. Double
    non-linearity would distort attention weight distributions and reduce
    attention effectiveness. Linear convolution preserves spatial relationship
    learning while sigmoid handles output range constraints.
    """

    def __init__(self):

        super(SpatialGate, self).__init__()
        kernel_size = (
            7  # Optimal context-computation trade-off for spatial attention
        )
        self.compress = (
            ChannelPool()
        )  # Channel pooling compresses features for efficient attention computation

        # Spatial convolution learns attention patterns from pooled features
        self.spatial = BasicConv(
            2,
            1,
            kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            gelu=False,
        )

    def forward(self, x):
        """
        Generate spatial attention weights and apply to input features.
        """
        # Compress channel information while preserving spatial patterns
        x_compress = self.compress(x)

        # Learn spatial attention patterns from compressed features
        x_out = self.spatial(x_compress)

        # Map to multiplicative attention range and apply in-place for efficiency
        scale = torch.sigmoid_(x_out)
        return x * scale


class TripletAttention(nn.Module):
    """
    Triplet attention capturing cross-dimensional feature dependencies.
    
    Three-branch architecture processes different dimensional interactions:
    - Branch 1: Channel-Height interactions via (0,2,1,3) permutation
    - Branch 2: Channel-Width interactions via (0,3,2,1) permutation  
    - Branch 3: Height-Width (spatial) interactions without permutation
    
    Each branch uses SpatialGate for attention computation. Final output
    averages all three branches with equal weighting (1/3 each).
    """

    def __init__(self):

        super(TripletAttention, self).__init__()
        # Channel-Height attention gate for height-dimension interactions
        self.ChannelGateH = SpatialGate()

        # Channel-Width attention gate for width-dimension interactions
        self.ChannelGateW = SpatialGate()
        # Standard spatial attention gate for height-width interactions
        self.SpatialGate = SpatialGate()

    def forward(self, x):
        
        """
        Execute triplet attention with dimensional rotation and fusion.
        """

        # Branch 1: Channel-Height attention through dimension rotation
        # Permute to enable spatial gate processing of channel-height interactions
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.ChannelGateH(
            x_perm1
        )  # Apply attention to height dimension
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()

        # Branch 2: Channel-Width attention through complex dimension rotation
        # Permute to enable spatial gate processing of channel-width interactions
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.ChannelGateW(
            x_perm2
        )  # Apply attention to width dimension
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()

        # Branch 3: Standard spatial attention without rotation
        # Direct height-width attention processing without dimension manipulation
        x_out = self.SpatialGate(x)

        # Fuse three attention outputs through equal-weighted averaging
        return (1 / 3) * (x_out + x_out11 + x_out21)
