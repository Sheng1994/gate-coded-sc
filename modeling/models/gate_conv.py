r"""
Weight-free gate convolution and the gate LeNet-5.

GateConv2d: every kernel position (c, ky, kx) of every output channel is one of the 16 two-input gates,
shared across spatial positions exactly as a conv weight is.  Input 1 is the activation stream, input 2 the
layer's random-source stream.  The softmax mixture over gates collapses, as in GateLinear, to two ordinary
convolutions of fixed feature maps:
    u = 2 * [ conv(px, W1) + sum_s conv(q_s(px), W3_s) + const ] - n_in,     px = (1 + x) / 2
Column order of the (out, C*k*k) gate matrix is (c, ky, kx), the same as conv2d weights and Tensor.unfold.

GateLeNet5 (MNIST, 28x28 input padded to 32x32 with the background value -1):
    C1  gate conv 1->6, 5x5   -> BN, tanh -> 2x2 max-pool      fan-in 25
    C3  gate conv 6->16, 5x5  -> BN, tanh -> 2x2 max-pool      fan-in 150
    C5  gate conv 16->120, 5x5 (a 400-input fully connected layer) -> BN, tanh
    F6  gate linear 120->84   -> BN, tanh
    OUT gate linear 84->10    -> positive logit scale
Max-pooling in bitstream hardware is a 4-input OR; with the shared source every stream of a layer is
[s(t) < m], so OR = [s(t) < max m] exactly and pooling is exact on integer levels.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .gate_layer import GateLinear, LogitScale, source_q


class GateConv2d(GateLinear):
    def __init__(self, in_ch, out_ch, k, source="shr", pr=0.5, init_std=0.3, tau=1.0):
        super().__init__(in_ch * k * k, out_ch, source, pr, init_std, tau)
        self.in_ch, self.k = in_ch, k

    def forward(self, x):
        px = (1 + x) / 2
        A = self.mixed_coeffs()                                           # (out, n, S, 4)
        shp = (self.out_features, self.in_ch, self.k, self.k)
        const = (A[..., 0] + self.pr * A[..., 2]).sum(dim=(1, 2))
        u = F.conv2d(px, A[..., 1].sum(2).reshape(shp))
        for s, st in enumerate(self.states):
            u = u + F.conv2d(source_q(px, self.pr, st), A[:, :, s, 3].reshape(shp))
        return 2 * (u + const.view(1, -1, 1, 1)) - self.in_features


class _GateNetMixin:
    def gate_layers(self):
        return [m for m in self.modules() if isinstance(m, GateLinear)]

    def set_tau(self, tau):
        for m in self.gate_layers():
            m.tau = tau

    def set_hard(self, hard=True):
        for m in self.gate_layers():
            m.hard = hard

    def set_ste(self, ste=True):
        for m in self.gate_layers():
            m.ste = ste


class GateLeNet5(nn.Module, _GateNetMixin):
    def __init__(self, source="shr", pr=0.5, init_std=0.3):
        super().__init__()
        kw = dict(source=source, pr=pr, init_std=init_std)
        self.c1, self.bn1 = GateConv2d(1, 6, 5, **kw), nn.BatchNorm2d(6)
        self.c3, self.bn3 = GateConv2d(6, 16, 5, **kw), nn.BatchNorm2d(16)
        self.c5, self.bn5 = GateConv2d(16, 120, 5, **kw), nn.BatchNorm1d(120)
        self.f6, self.bn6 = GateLinear(120, 84, **kw), nn.BatchNorm1d(84)
        self.fo = GateLinear(84, 10, **kw)
        self.scale = LogitScale(-0.5 * math.log(84))

    def forward(self, x):
        x = F.pad(x, (2, 2, 2, 2), value=-1.0)
        h = F.max_pool2d(torch.tanh(self.bn1(self.c1(x))), 2)
        h = F.max_pool2d(torch.tanh(self.bn3(self.c3(h))), 2)
        h = torch.tanh(self.bn5(self.c5(h).flatten(1)))
        h = torch.tanh(self.bn6(self.f6(h)))
        return self.scale(self.fo(h))


class FloatLeNet5(nn.Module):
    """Same architecture with ordinary real-valued weights: the accuracy reference, not a stochastic model."""
    def __init__(self):
        super().__init__()
        self.c1, self.bn1 = nn.Conv2d(1, 6, 5), nn.BatchNorm2d(6)
        self.c3, self.bn3 = nn.Conv2d(6, 16, 5), nn.BatchNorm2d(16)
        self.c5, self.bn5 = nn.Conv2d(16, 120, 5), nn.BatchNorm1d(120)
        self.f6, self.bn6 = nn.Linear(120, 84), nn.BatchNorm1d(84)
        self.fo = nn.Linear(84, 10)

    def forward(self, x):
        x = F.pad(x, (2, 2, 2, 2), value=-1.0)
        h = F.max_pool2d(torch.tanh(self.bn1(self.c1(x))), 2)
        h = F.max_pool2d(torch.tanh(self.bn3(self.c3(h))), 2)
        h = torch.tanh(self.bn5(self.c5(h).flatten(1)))
        h = torch.tanh(self.bn6(self.f6(h)))
        return self.fo(h)
