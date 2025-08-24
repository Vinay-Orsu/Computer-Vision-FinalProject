import torch

from model.modules.residual_module import ResidualModule


class ResidualConv(ResidualModule):
    """
    Residual 2D convolution block with:
      - Conv2d (configurable kernel/stride), BatchNorm2d, GELU
      - Residual 1x1 projection if shape changes
    """
    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1, padding=None):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(in_channels=in_ch, out_channels=out_ch, stride=stride)
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = torch.nn.BatchNorm2d(out_ch)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))
