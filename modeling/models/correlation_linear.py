"""
Correlation-programmable dense layer:   u_j = Σ_i Φ(x_i, w_ij; c_ij) + b_j

c modes:
  'zero'      : c ≡ 0          -> standard SC XNOR layer (= xw)         (Baseline B)
  'one'       : c ≡ +1         -> similarity/prototype layer 1-|x-w|    (Model C)
  'learn'     : c = tanh(theta), continuous in [-1,1]                   (Model D)
  'ternary'   : c = round(tanh(theta)) with straight-through estimator  (Model E)
  'positive'  : c = sigmoid-like in [0,1] (ablation 3)
Operator mode ('operator=True') adds a per-synapse softmax/Gumbel mixture over
OPERATOR_CLASSES on top of the correlation parameter                     (Model F)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .correlation_synapse import (CorrelationXNORFunction, phi_gate_bank, gate_coeff_tensor,
                                  OPERATOR_CLASSES)


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c):
        return torch.round(c)

    @staticmethod
    def backward(ctx, g):
        return g


class CorrelationLinear(nn.Module):
    def __init__(self, in_features, out_features, c_mode="learn", operator=False,
                 theta_init=0.0, operator_tau=1.0, bias=True, w_scale=None, agg="sum", op_init=4.0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.c_mode, self.operator, self.agg = c_mode, operator, agg
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        # bipolar SC values must stay in [-1,1]; init small like a normal layer
        bound = w_scale if w_scale is not None else 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        self.c_fixed = 0.0
        self.last_var_term = None
        if c_mode in ("learn", "ternary", "positive"):
            self.theta = nn.Parameter(torch.full((out_features, in_features), float(theta_init)))
        else:
            self.register_buffer("theta", torch.zeros(1, 1))
        if operator:
            self.register_buffer("gate_coeffs", gate_coeff_tensor(OPERATOR_CLASSES))
            self.op_logits = nn.Parameter(torch.zeros(out_features, in_features, len(OPERATOR_CLASSES)))
            # start biased toward XNOR (index 0) so the model begins as Model D
            with torch.no_grad():
                self.op_logits[..., 0] = 4.0
            self.operator_tau = operator_tau
            self.hard_operator = False

    # ---- correlation parameter --------------------------------------------
    def c(self):
        if self.c_mode == "zero":
            return torch.zeros(1, 1, device=self.weight.device)
        if self.c_mode == "one":
            return torch.ones(1, 1, device=self.weight.device)
        if self.c_mode == "fixed":
            return torch.full((1, 1), self.c_fixed, device=self.weight.device)
        c = torch.tanh(self.theta)
        if self.c_mode == "positive":
            return c.clamp(min=0)
        if self.c_mode == "ternary":
            return _RoundSTE.apply(c)
        return c

    def clipped_weight(self):
        # bipolar SC requires |w| <= 1; clamp with straight-through gradient
        w = self.weight
        return w + (w.clamp(-1, 1) - w).detach()

    def operator_probs(self, hard=None):
        """Deterministic softmax mixture, IDENTICAL in train and eval.

        Two earlier variants both gave chance validation accuracy while the training loss fell:
        (a) soft Gumbel in train + plain softmax in eval, and (b) hard Gumbel sample in train +
        argmax in eval.  Both are train/eval mismatches -- the sampled operator per synapse
        differs from the deployed one, and the gates' constant offsets do not cancel between the
        two functions.  A deterministic mixture removes the mismatch; hardness is reached by
        annealing tau downward and only then switching to argmax (set hard_operator=True)."""
        hard = self.hard_operator if hard is None else hard
        if hard:
            idx = self.op_logits.argmax(-1, keepdim=True)
            return torch.zeros_like(self.op_logits).scatter_(-1, idx, 1.0)
        return F.softmax(self.op_logits / max(self.operator_tau, 1e-3), dim=-1)

    # ---- forward ----------------------------------------------------------
    def forward(self, x):
        # x: (B, in) bipolar in [-1,1]
        w = self.clipped_weight()
        xb = x.unsqueeze(1)          # (B,1,in)
        wb = w.unsqueeze(0)          # (1,out,in)
        if self.operator:
            c = self.c().unsqueeze(0).expand(1, self.out_features, self.in_features)
            phis = phi_gate_bank(self.gate_coeffs, xb, wb, c)          # (B,out,in,K)
            pi = self.operator_probs().unsqueeze(0)                     # (1,out,in,K)
            z = (phis * pi).sum(-1)
        elif self.c_mode in ("learn",):
            z = CorrelationXNORFunction.apply(xb, wb, self.theta.unsqueeze(0))
        else:
            from .correlation_synapse import phi_xnor
            z = phi_xnor(xb, wb, self.c().unsqueeze(0))
        # Exact finite-bitstream variance proxy.  One synapse's bipolar estimate over L bits has
        # Var = 4p(1-p)/L with p=(1+Phi)/2, i.e. (1-Phi^2)/L; summing over the fan-in under the
        # independence approximation gives Var(u) = sum_i (1-Phi_i^2)/L.  Validated against the
        # simulator to within 10% for c in {-1,0,0.5,1} and L in {16,256}.  Penalising this term is
        # what gives a network trained in analytical mode any reason to use correlation at all:
        # correlation lowers variance by pushing |Phi| toward 1.
        self.last_var_term = (1 - z ** 2).sum(-1).mean()
        u = z.mean(-1) if self.agg == "mean" else z.sum(-1)
        if self.bias is not None:
            u = u + self.bias
        return u

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, c_mode={self.c_mode}, operator={self.operator}, agg={self.agg}"


def variance_penalty(model):
    """Sum over layers of the per-sample finite-bitstream variance proxy (up to the 1/L factor)."""
    tot = 0.0
    for m in model.modules():
        if isinstance(m, CorrelationLinear) and getattr(m, "last_var_term", None) is not None:
            tot = tot + m.last_var_term
    return tot


def correlation_regularizer(model, kind="ternary"):
    """R(c) = min{(c+1)², c², (c-1)²} summed over all correlation params."""
    reg = 0.0
    for m in model.modules():
        if isinstance(m, CorrelationLinear) and isinstance(m.theta, nn.Parameter):
            c = torch.tanh(m.theta)
            reg = reg + torch.min(torch.stack([(c + 1) ** 2, c ** 2, (c - 1) ** 2]), 0).values.sum()
    return reg
