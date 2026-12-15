"""Model zoo for the Stage 5 MNIST experiment (Baselines A/B, Models C/D/E/F)."""
import torch
import torch.nn as nn
from .correlation_linear import CorrelationLinear


class MLP(nn.Module):
    """Baseline A: ordinary MLP.  Inputs scaled to [-1,1] like the SC models."""
    def __init__(self, in_dim=784, hidden=(256,), n_classes=10):
        super().__init__()
        dims = [in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(dims[-1], n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class SCActivation(nn.Module):
    """Keeps activations bipolar in [-1,1]:  y = tanh(BN(u)).
    The APC output u is a binary number in hardware, so a learned per-neuron scale/offset (BatchNorm,
    folded at deploy time) is free; without it the similarity layers (c=+1) saturate tanh at init
    (Σ_i (1-|x_i-w_i|) ~ 0.3·fan_in), which kills the correlation gradient (Stage 1, Sec. 7.2)."""
    def __init__(self, n, norm="bn"):
        super().__init__()
        self.norm = nn.BatchNorm1d(n) if norm == "bn" else nn.Identity()

    def forward(self, u):
        return torch.tanh(self.norm(u))


class CorrelationMLP(nn.Module):
    """Baselines B (c_mode='zero'), C ('one'), D ('learn'), E ('ternary'), F (operator=True)."""
    def __init__(self, in_dim=784, hidden=(256,), n_classes=10, c_mode="learn", operator=False,
                 theta_init=0.0, norm="bn", w_scale=None, agg="sum", op_init=4.0):
        super().__init__()
        dims = [in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [CorrelationLinear(a, b, c_mode=c_mode, operator=operator, theta_init=theta_init,
                                        w_scale=w_scale, agg=agg, op_init=op_init),
                       SCActivation(b, norm)]
        # readout: ordinary sum of Φ; logits need no bipolar constraint
        # The readout always SUMS: with agg="mean" a 256-way average produces near-zero logits, so the
        # cross-entropy is dominated by the output scale rather than by the classification (observed as
        # 89% accuracy at train loss 1.59 in the first w_scale=1 run).  Aggregation only sets the scale
        # entering BN/tanh; it does not affect the |x| vs |w| ratio the reduction theorem depends on.
        layers += [CorrelationLinear(dims[-1], n_classes, c_mode=c_mode, operator=operator, theta_init=theta_init,
                                     w_scale=w_scale, agg="sum", op_init=op_init)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))

    def correlation_layers(self):
        return [m for m in self.modules() if isinstance(m, CorrelationLinear)]


def build_model(name, hidden=(256,), **kw):
    name = name.upper()
    if name == "A":
        return MLP(hidden=hidden)
    c_fixed = kw.pop("c_fixed", None)
    if c_fixed is not None:
        m = CorrelationMLP(hidden=hidden, c_mode="fixed", **kw)
        for mod in m.correlation_layers():
            mod.c_fixed = float(c_fixed)
        return m
    return CorrelationMLP(hidden=hidden, c_mode={"B": "zero", "C": "one", "D": "learn", "E": "ternary", "F": "learn"}[name],
                          operator=(name == "F"), **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
