"""
DCNv3 Pure-PyTorch Blocks — No CUDA compilation required.

Uses DCNv3_pytorch (dcnv3_core_pytorch) as a drop-in replacement for
the CUDA-based DCNv3.  Same NHWC interface, fully differentiable.
"""
import torch.nn as nn
from ultralytics.nn.extra_modules.ops_dcnv3.modules.dcnv3 import DCNv3_pytorch
from ultralytics.nn.modules.block import C3k, C3k2, Bottleneck
from ultralytics.nn.modules.conv import Conv, autopad


class DCNV3_pytorch_YOLO(nn.Module):
    """Drop-in replacement for DCNV3_YOLO using pure-PyTorch DCNv3."""

    def __init__(self, inc, ouc, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        if inc != ouc:
            self.stem_conv = Conv(inc, ouc, k=1)
        self.dcnv3 = DCNv3_pytorch(
            channels=ouc, kernel_size=k, stride=s, pad=autopad(k, p, d),
            group=g, dilation=d,
        )
        self.bn = nn.BatchNorm2d(ouc)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        if hasattr(self, 'stem_conv'):
            x = self.stem_conv(x)
        x = x.permute(0, 2, 3, 1)  # NCHW → NHWC
        x = self.dcnv3(x)
        x = x.permute(0, 3, 1, 2)  # NHWC → NCHW
        x = self.act(self.bn(x))
        return x


class Bottleneck_DCNV3_pytorch(Bottleneck):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)
        self.cv2 = DCNV3_pytorch_YOLO(c_, c2, k[1])


class C3k_DCNv3_pytorch(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(
            Bottleneck_DCNV3_pytorch(c_, c_, shortcut, g, k=(k, k), e=1.0)
            for _ in range(n)
        ))


class C3k2_DCNv3_pytorch(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(
            C3k_DCNv3_pytorch(self.c, self.c, 2, shortcut, g) if c3k else
            Bottleneck_DCNV3_pytorch(self.c, self.c, shortcut, g)
            for _ in range(n)
        )
