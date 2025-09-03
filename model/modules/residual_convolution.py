"""Residual convolutional block with Conv2d + BatchNorm inside a residual framework."""

import torch

from model.modules.residual_module import ResidualModule


class ResidualConv(ResidualModule):
    """
    Residual block: Conv2d -> BatchNorm, with skip connection handled by ResidualModule.
    
    Args:
        in_ch: Input channel count, determines projection necessity
        out_ch: Output channel count, affects feature representation capacity  
        kernel_size: Convolution kernel size, controls spatial receptive field
        stride: Convolution stride, enables learned spatial downsampling
        padding: Manual padding override, auto-calculates "same" padding if None
    """

    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1, padding=None):
        # Default to "same" padding if not specified
        if padding is None:
            padding = kernel_size // 2
           
        super().__init__(in_channels=in_ch, out_channels=out_ch, stride=stride)

        # Convolution (no bias since BN follows)
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = torch.nn.BatchNorm2d(out_ch)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: apply conv + batch norm."""
        return self.bn(self.conv(x))
