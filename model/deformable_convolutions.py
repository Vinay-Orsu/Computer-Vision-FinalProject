import torch
import torch.nn as nn

# --- Backend selection ---------------------------------------------------------
_HAS_TV = False
_HAS_MMCV = False
try:
    # torchvision >= 0.13 usually
    from torchvision.ops import DeformConv2d  # forward(x, offset)
    _HAS_TV = True
except Exception:
    try:
        # mmcv (DCNv2): DeformConv2dPack has internal offset conv
        from mmcv.ops import DeformConv2dPack as MMCVDeformConv2dPack
        _HAS_MMCV = True
    except Exception:
        pass

# --- Deformable conv "pack" that always takes just x in forward ----------------
class DeformableConv2dPack(nn.Module):
    """
    A unified wrapper:
      - If torchvision is available, we learn offsets with an internal conv and feed
        them to torchvision.ops.DeformConv2d.
      - Else if mmcv is available, we use MMCV's DeformConv2dPack directly.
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
        bias: bool = True,
    ):
        super().__init__()
        self.deformable_groups = deformable_groups

        if _HAS_TV:
            self.conv = DeformConv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )
            # offset channels = 2*k*k*deformable_groups
            k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
            self.offset_conv = nn.Conv2d(
                in_channels,
                2 * k * k * deformable_groups,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=1,  # offsets are predicted per location
                bias=True,
            )
            nn.init.constant_(self.offset_conv.weight, 0.0)
            nn.init.constant_(self.offset_conv.bias, 0.0)
            self._use_tv = True

        elif _HAS_MMCV:
            # mmcv pack already learns offsets internally
            self.conv = MMCVDeformConv2dPack(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                deform_groups=deformable_groups,
                bias=bias,
            )
            self._use_tv = False
        else:
            raise ImportError(
                "No deformable conv backend found. Install torchvision>=0.13 or mmcv-full."
            )

    def forward(self, x):
        if self._use_tv:
            offset = self.offset_conv(x)          # learned Δp at each location
            return self.conv(x, offset)           # y(p0)=Σ w · x(p0+pn+Δpn)
        else:
            return self.conv(x)                   # mmcv pack handles offsets inside


# --- A slim ResNet-ish block that swaps 3x3 for deformable conv ----------------
class DeformableBottleneck(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, deformable=True, gelu=True):
        super().__init__()
        mid = out_ch // 4
        Act = nn.GELU if gelu else nn.ReLU

        self.conv1 = nn.Conv2d(in_ch, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act1 = Act()

        if deformable:
            self.conv2 = DeformableConv2dPack(mid, mid, kernel_size=3, stride=stride, padding=1, bias=False)
        else:
            self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.act2 = Act()

        self.conv3 = nn.Conv2d(mid, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)

        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.act3 = Act()

    def forward(self, x):
        identity = x
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.down is not None:
            identity = self.down(x)
        out += identity
        return self.act3(out)


# --- Minimal backbone: 4 stages, deformable in the last two --------------------
class CAPTCHADeformBackbone(nn.Module):
    """
    Spatial downsampling: /2 (stem), /2 (stage2), then
    stage3 stride=2 (deformable), stage4 stride=1 (deformable)
    -> overall 1/8 resolution, matching your transformer setup.
    """
    def __init__(self, in_ch=3, base=64, gelu=True, deformable_stages=(3, 4)):
        super().__init__()
        Act = nn.GELU if gelu else nn.ReLU

        # Stem (conv 7x7, s=2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base),
            Act(),
        )

        # Stage 2: s=2
        self.stage2 = DeformableBottleneck(base, base * 2, stride=2, deformable=False, gelu=gelu)

        # Stage 3: s=2, deformable
        self.stage3 = DeformableBottleneck(base * 2, base * 4, stride=2,
                                           deformable=(3 in deformable_stages), gelu=gelu)

        # Stage 4: s=1, deformable
        self.stage4 = DeformableBottleneck(base * 4, base * 8, stride=1,
                                           deformable=(4 in deformable_stages), gelu=gelu)

        self.out_channels = base * 8  # = 512 if base=64

    def forward(self, x):
        x = self.stem(x)     # -> H/2
        x = self.stage2(x)   # -> H/4
        x = self.stage3(x)   # -> H/8  (deformable)
        x = self.stage4(x)   # -> H/8  (deformable)
        return x  # (B, C=512, H/8, W/8)

# --- Example usage -------------------------------------------------------------
if __name__ == "__main__":
    model = CAPTCHADeformBackbone(in_ch=3, base=64, gelu=True, deformable_stages=(3,4))
    x = torch.randn(2, 3, 128, 256)
    y = model(x)
    print(y.shape)  # (2, 512, 16, 32) for input 128x256
