r"""
Weight-free gate layers: every synapse is one of the 16 two-input Boolean gates, nothing else.

Synapse i -> j:  z_ij = F_ij(X_i, R).
  X_i : activation stream, bipolar x_i.  All activations of a sample share one RNG U (baseline paper).
  R   : random-source stream with P(R=1) = pr (default 0.5), ONE source per layer.
Training only chooses F_ij.  There is no weight.

Source state (a per-layer design choice):
  "ind": R = [V < pr], V a separate RNG                   -> independent of every X_i
  "shr": R = [U < pr], the activation RNG itself          -> maximal positive dependence, free in hardware
  "inv": R = [1-U < pr]                                   -> maximal negative dependence
  "mix": each synapse also picks "ind" or "shr"           -> extension beyond the one-choice spec
("inv" yields exactly the same 15 functions as "shr" with relabelled gates, so "mix" uses {ind, shr}.)

Since P(F=1) = a0 + a1*px + a2*pr + a3*q and q is fixed by the source state, a softmax mixture over
gates collapses to a linear layer on the fixed features px and q_s(px):
    u_j = 2 * [ sum_{i,s} (A0 + pr*A2) + px @ A1^T + sum_s q_s(px) @ A3_s^T ] - n_in,
with A = softmax(logits) @ (truth-table affine coefficients).  No (B, out, in, K) tensor is built.
Uniform logits give z = 0 on every synapse (the 16 gates form 8 complementary pairs that cancel),
so the logits MUST be initialised randomly to break the symmetry between hidden units.
"""
import math
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
from .correlation_synapse import GATE_TT, affine_coeffs, phi_gate

GATE_NAMES = list(GATE_TT)
STATES = {"ind": ["ind"], "shr": ["shr"], "inv": ["inv"], "mix": ["ind", "shr"]}
STATE_C = {"ind": 0.0, "shr": 1.0, "inv": -1.0}


def source_q(px, pr, state):
    """P(X=1, R=1) for the three physical source states."""
    if state == "ind":
        return px * pr
    if state == "shr":
        return px.clamp(max=pr)
    if state == "inv":
        return (px + pr - 1).clamp(min=0)
    raise ValueError(state)


@functools.lru_cache(maxsize=None)
def function_label(state, gate, pr=0.5):
    """Human-readable name of the univariate function a (state, gate) pair computes."""
    x = torch.linspace(-1, 1, 201)
    r = 2 * pr - 1
    z = phi_gate(gate, x, torch.full_like(x, r), torch.full_like(x, STATE_C[state]))
    T = {
        "-1": -torch.ones_like(x), "0": torch.zeros_like(x), "+1": torch.ones_like(x), "x": x, "-x": -x,
        "(x-1)/2": (x - 1) / 2, "(x+1)/2": (x + 1) / 2, "(-x-1)/2": (-x - 1) / 2, "(1-x)/2": (1 - x) / 2,
        "ReLU(x)": x.clamp(min=0), "-ReLU(x)": -x.clamp(min=0), "ReLU(-x)": (-x).clamp(min=0),
        "-ReLU(-x)": -(-x).clamp(min=0), "ReLU(x)-1": x.clamp(min=0) - 1, "ReLU(-x)-1": (-x).clamp(min=0) - 1,
        "1-ReLU(x)": 1 - x.clamp(min=0), "1-ReLU(-x)": 1 - (-x).clamp(min=0),
        "1-|x|": 1 - x.abs(), "|x|-1": x.abs() - 1,
    }
    for k, v in T.items():
        if torch.allclose(z, v, atol=1e-6):
            return k
    return f"{state}:{gate}"


class GateLinear(nn.Module):
    def __init__(self, in_features, out_features, source="shr", pr=0.5, init_std=1.0, tau=1.0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.source, self.states, self.pr = source, STATES[source], float(pr)
        self.logits = nn.Parameter(torch.randn(out_features, in_features, len(self.states) * 16) * init_std)
        self.register_buffer("coeff", torch.tensor([affine_coeffs(n) for n in GATE_NAMES], dtype=torch.float32))
        self.tau = tau
        self.hard = False          # deploy: argmax gates, no gradient to the logits
        self.ste = False           # train with the deployed (hard) gates, softmax gradient passed straight through
        self.frozen_hard = False   # control: this layer is fixed at its argmax gates for the whole run
        self.noise = 0.0           # scale of Gumbel noise added to the logits in soft training (0 = off)
        self.last_probs = None     # the gate distribution of the last forward, for an entropy penalty

    def probs(self):
        if self.hard or self.frozen_hard:
            idx = self.logits.argmax(-1, keepdim=True)
            return torch.zeros_like(self.logits).scatter_(-1, idx, 1.0)
        z = self.logits
        if self.noise and self.training and not self.ste:
            g = torch.rand_like(z).clamp_(1e-10, 1 - 1e-10).log_().neg_().log_().neg_()
            z = z + self.noise * g
        soft = F.softmax(z / max(self.tau, 1e-4), dim=-1)
        if self.ste:
            idx = self.logits.argmax(-1, keepdim=True)
            onehot = torch.zeros_like(soft).scatter_(-1, idx, 1.0)
            return onehot + soft - soft.detach()
        return soft

    def mixed_coeffs(self):
        # Without autograd (evaluation, BN re-estimation) the coefficients depend only on the logits and the mode,
        # so they are built once: rebuilding the (out, in, 16) distribution per batch dominated evaluation time.
        key = (self.logits._version, self.hard, self.frozen_hard, self.ste, self.tau, self.training and self.noise)
        if not torch.is_grad_enabled() and getattr(self, "_cache", None) is not None and self._cache[0] == key:
            return self._cache[1]
        pi = self.probs()
        self.last_probs = pi if torch.is_grad_enabled() else None
        A = pi.view(self.out_features, self.in_features, len(self.states), 16) @ self.coeff
        self._cache = None if torch.is_grad_enabled() else (key, A)
        return A                                        # (out, in, S, 4)

    def forward(self, x):
        px = (1 + x) / 2                                                # (B, in)
        A = self.mixed_coeffs()
        const = (A[..., 0] + self.pr * A[..., 2]).sum(dim=(1, 2))       # (out,)
        u = px @ A[..., 1].sum(2).t()
        for s, st in enumerate(self.states):
            u = u + source_q(px, self.pr, st) @ A[:, :, s, 3].t()
        return 2 * (u + const) - self.in_features

    @torch.no_grad()
    def hard_choice(self):
        """(gate_idx, state_idx), each (out, in): the gate and source state each synapse deploys."""
        k = self.logits.argmax(-1)
        return k % 16, k // 16

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, source={self.source}, pr={self.pr}"


class LogitScale(nn.Module):
    """One learnable scalar on the readout logits.  It cannot change the argmax, so it is free in hardware."""
    def __init__(self, init):
        super().__init__()
        self.log_s = nn.Parameter(torch.tensor(float(init)))

    def forward(self, u):
        return u * self.log_s.exp()


class GateMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=(256,), n_classes=10, source="shr", pr=0.5, init_std=1.0, norm="bn"):
        super().__init__()
        from .baseline import SCActivation
        dims = [in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [GateLinear(a, b, source, pr, init_std), SCActivation(b, norm)]
        layers += [GateLinear(dims[-1], n_classes, source, pr, init_std), LogitScale(-0.5 * math.log(dims[-1]))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))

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
