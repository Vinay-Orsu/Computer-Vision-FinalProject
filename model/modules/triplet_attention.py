"""Triplet attention module for cross-dimensional feature interaction in CNNs."""

import torch
import torch.nn as nn


class BasicConv(nn.Module):
    """
    Fundamental convolution building block with normalization and activation.

    This implementation is directly taken from the official paper implementation, with minor changes:
    https://github.com/landskape-ai/triplet-attention/blob/master/MODELS/triplet_attention.py

    Args:
        in_planes: Number of input channels.
        out_planes: Number of output channels.
        kernel_size: Size of the convolution kernel.
        stride: Stride of the convolution.
        padding: Padding added to all sides of the input.
        dilation: Dilation rate for the convolution.
        groups: Number of groups for grouped convolution.
        gelu: Whether to use GELU activation.
        bn: Whether to use BatchNorm.
        bias: Whether to include bias in the convolution.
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
        """Execute forward pass."""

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
    The spatial attention gate generates attention weights for feature enhancement.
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
    Triplet attention mechanism for cross-dimensional feature interaction.

    This mechanism captures relationships between different spatial dimensions
    (height, width) and channel information‚.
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

        # Channel-Height attention through dimension rotation
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.ChannelGateH(
            x_perm1
        )  # Apply attention to height dimension
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()

        # Channel-Width attention through complex dimension rotation
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.ChannelGateW(
            x_perm2
        )  # Apply attention to width dimension
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()

        # Channel-Spatial attention through direct height-width processing
        x_out = self.SpatialGate(x)

        # Equal-weighted averaging of the three attention outputs
        return (1 / 3) * (x_out + x_out11 + x_out21)
