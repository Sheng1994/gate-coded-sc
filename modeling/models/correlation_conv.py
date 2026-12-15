"""Correlation-programmable 2-D convolution:  y = Σ_{ij} Φ(x_{u+i,v+j}, w_ij; c_ij)  (via unfold)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .correlation_synapse import CorrelationXNORFunction, phi_xnor


class CorrelationConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride=1, padding=0, c_mode="learn", theta_init=0.0, bias=True):
        super().__init__()
        self.in_ch, self.out_ch, self.k, self.stride, self.padding = in_ch, out_ch, k, stride, padding
        self.c_mode = c_mode
        n = in_ch * k * k
        self.weight = nn.Parameter(torch.empty(out_ch, n).uniform_(-1 / math.sqrt(n), 1 / math.sqrt(n)))
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None
        if c_mode == "learn":
            self.theta = nn.Parameter(torch.full((out_ch, n), float(theta_init)))
        else:
            self.register_buffer("theta", torch.zeros(1, 1))

    def c(self):
        if self.c_mode == "zero":
            return torch.zeros(1, 1, device=self.weight.device)
        if self.c_mode == "one":
            return torch.ones(1, 1, device=self.weight.device)
        return torch.tanh(self.theta)

    def forward(self, x):
        B, C, H, W = x.shape
        cols = F.unfold(x, self.k, padding=self.padding, stride=self.stride)   # (B, n, P)
        cols = cols.transpose(1, 2).unsqueeze(2)                                # (B, P, 1, n)
        w = self.weight + (self.weight.clamp(-1, 1) - self.weight).detach()
        wb = w.unsqueeze(0).unsqueeze(0)                                        # (1,1,out,n)
        if self.c_mode == "learn":
            z = CorrelationXNORFunction.apply(cols, wb, self.theta.unsqueeze(0).unsqueeze(0))
        else:
            z = phi_xnor(cols, wb, self.c().unsqueeze(0).unsqueeze(0))
        y = z.sum(-1)                                                           # (B,P,out)
        if self.bias is not None:
            y = y + self.bias
        Ho = (H + 2 * self.padding - self.k) // self.stride + 1
        Wo = (W + 2 * self.padding - self.k) // self.stride + 1
        return y.transpose(1, 2).reshape(B, self.out_ch, Ho, Wo)
