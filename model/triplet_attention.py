import torch
import torch.nn as nn

# Taken directly from the official paper implementation, with minor changes:
# https://github.com/landskape-ai/triplet-attention/blob/master/MODELS/triplet_attention.py

class BasicConv(nn.Module):
    """A basic convolutional layer with optional batch normalization and GELU activation."""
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
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)) if bn else None
        self.gelu = nn.GELU() if gelu else None

    def forward(self, x):
        """
        Forward pass of the BasicConv layer.
        Applies convolution, followed by optional batch normalization and GELU activation."""
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.gelu is not None:
            x = self.gelu(x)
        return x


class ChannelPool(nn.Module):
    def forward(self, x):
        """
        Forward pass of the ChannelPool layer.
        Pools the input tensor along the channel dimension using max and mean operations,
        and concatenates the results."""
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )


class SpatialGate(nn.Module):
    def __init__(self):
        """
        Initialize the SpatialGate module.
        This module applies spatial attention to the input tensor.
        """
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv( 2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, gelu=False)

    def forward(self, x):
        """
        Forward pass of the SpatialGate.
        Applies spatial attention to the input tensor."""
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale


class TripletAttention(nn.Module):
    def __init__(self):
        """
        Initialize the TripletAttention module.
        This module applies attention along three different dimensions of the input tensor."""
        super(TripletAttention, self).__init__()
        self.ChannelGateH = SpatialGate()
        self.ChannelGateW = SpatialGate()
        self.SpatialGate = SpatialGate()

    def forward(self, x):
        """
        Forward pass of the TripletAttention.
        Applies attention along height, width, and spatial dimensions, and averages the results.
        """
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.ChannelGateH(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.ChannelGateW(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()
        x_out = self.SpatialGate(x)
        return (1 / 3) * (x_out + x_out11 + x_out21)