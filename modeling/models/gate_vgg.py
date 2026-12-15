r"""
Weight-free shared-source gate VGG16 for CIFAR-10 (32x32x3), built from GateConv2d / GateLinear.

    conv 3x3 pad 1 gate layers in the VGG16 order, BN + tanh after each, 2x2 max-pool after every block,
    then gate linear 512 -> 10 (a single readout, as in the CIFAR VGG16 of python_scnn).

Input pixels are bipolar (2*p/255 - 1) like MNIST; each of the three colour channels is a level 0..16 in
hardware.  Padding is level 0 (an all-zero stream), which is pixel value 0, so "-1" bipolar padding.
Every gate layer's fan-in is in_ch*9 (conv) or 512 (readout).  CFG lists channels, "M" is a pool.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .gate_layer import GateLinear, LogitScale
from .gate_conv import GateConv2d, _GateNetMixin

VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


def quant_levels(h, L=16):
    """Snap a bipolar activation to the B2S level it deploys as, m = #{k : (k + 0.5)/L < (1 + h)/2}, i.e.
    h -> 2m/L - 1, with a straight-through gradient.  Same rule as stochastic.exact_inference.quantize."""
    m = torch.ceil((1 + h) / 2 * L - 0.5).clamp(0, L)
    return h + (2 * m / L - 1 - h).detach()


class GateVGG(nn.Module, _GateNetMixin):
    def __init__(self, cfg=VGG16_CFG, in_ch=3, n_classes=10, source="shr", pr=0.5, init_std=0.3):
        super().__init__()
        kw = dict(source=source, pr=pr, init_std=init_std)
        self.cfg = list(cfg)
        convs, bns = [], []
        c = in_ch
        for v in cfg:
            if v == "M":
                continue
            convs.append(GateConv2d(c, v, 3, **kw))
            bns.append(nn.BatchNorm2d(v))
            c = v
        self.convs, self.bns = nn.ModuleList(convs), nn.ModuleList(bns)
        self.fo = GateLinear(c, n_classes, **kw)
        self.scale = LogitScale(-0.5 * math.log(c))
        self.act_q = False      # train/evaluate on the deployed 17-level inputs and activations (STE)

    def forward(self, x):
        i = 0
        h = quant_levels(x) if self.act_q else x
        for v in self.cfg:
            if v == "M":
                h = F.max_pool2d(h, 2)
            else:
                h = torch.tanh(self.bns[i](self.convs[i](F.pad(h, (1, 1, 1, 1), value=-1.0))))
                if self.act_q:
                    h = quant_levels(h)
                i += 1
        return self.scale(self.fo(h.flatten(1)))


class FloatVGG(nn.Module):
    """The same architecture with real weights: the accuracy reference."""
    def __init__(self, cfg=VGG16_CFG, in_ch=3, n_classes=10):
        super().__init__()
        self.cfg = list(cfg)
        convs, bns = [], []
        c = in_ch
        for v in cfg:
            if v == "M":
                continue
            convs.append(nn.Conv2d(c, v, 3))
            bns.append(nn.BatchNorm2d(v))
            c = v
        self.convs, self.bns = nn.ModuleList(convs), nn.ModuleList(bns)
        self.fo = nn.Linear(c, n_classes)

    def forward(self, x):
        i = 0
        h = x
        for v in self.cfg:
            if v == "M":
                h = F.max_pool2d(h, 2)
            else:
                h = torch.tanh(self.bns[i](self.convs[i](F.pad(h, (1, 1, 1, 1), value=-1.0))))
                i += 1
        return self.fo(h.flatten(1))
