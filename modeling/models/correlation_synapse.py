"""
Correlation-programmable synapses (Stage 3/4).

Φ_XNOR(x, w; c) = (1-|c|)·x·w + max(c,0)·(1-|x-w|) + max(-c,0)·(|x+w|-1)

Compact form used for the manual backward (s = sign(c), a = |c|, d = x - s·w):
    Φ      = (1-a)·x·w + s·a·(1-|d|)
    ∂Φ/∂x  = (1-a)·w - s·a·sign(d)
    ∂Φ/∂w  = (1-a)·x + a·sign(d)
    ∂Φ/∂c  = (1-|d|) - s·x·w          (right-derivative convention at c=0: s=+1)
All identities were verified in theory/verify_stage1.py.
"""
import itertools
import torch

# --------------------------------------------------------------------------
# XNOR synapse with explicit autograd Function
# --------------------------------------------------------------------------
class CorrelationXNORFunction(torch.autograd.Function):
    """Elementwise Φ_XNOR(x, w, theta) with c = tanh(theta).  Inputs broadcast."""

    @staticmethod
    def forward(ctx, x, w, theta):
        c = torch.tanh(theta)
        s = torch.where(c < 0, -1.0, 1.0)
        a = c.abs()
        d = x - s * w
        phi = (1 - a) * x * w + s * a * (1 - d.abs())
        ctx.save_for_backward(x, w, c)
        return phi

    @staticmethod
    def backward(ctx, g):
        x, w, c = ctx.saved_tensors
        s = torch.where(c < 0, -1.0, 1.0)
        a = c.abs()
        d = x - s * w
        sd = torch.sign(d)
        gx = g * ((1 - a) * w - s * a * sd)
        gw = g * ((1 - a) * x + a * sd)
        gc = g * ((1 - d.abs()) - s * x * w)
        gtheta = gc * (1 - c * c)
        # reduce broadcast dims
        return _unbroadcast(gx, x), _unbroadcast(gw, w), _unbroadcast(gtheta, c)


def _unbroadcast(grad, ref):
    if grad.shape == ref.shape:
        return grad
    # sum over leading extra dims, then over dims where ref has size 1
    while grad.dim() > ref.dim():
        grad = grad.sum(0)
    for i, (gs, rs) in enumerate(zip(grad.shape, ref.shape)):
        if rs == 1 and gs != 1:
            grad = grad.sum(i, keepdim=True)
    return grad


def phi_xnor(x, w, c):
    """Plain-autograd reference implementation (c given directly, not theta)."""
    return (1 - c.abs()) * x * w + c.clamp(min=0) * (1 - (x - w).abs()) + (-c).clamp(min=0) * ((x + w).abs() - 1)


def phi_xnor_smooth(x, w, c, eps=1e-3):
    """Soft-absolute-value variant |u| ≈ sqrt(u²+eps)."""
    sabs = lambda u: torch.sqrt(u * u + eps)
    return (1 - c.abs()) * x * w + c.clamp(min=0) * (1 - sabs(x - w)) + (-c).clamp(min=0) * (sabs(x + w) - 1)


# --------------------------------------------------------------------------
# General two-input gate family  Φ_F(x, w; c) = 2·(a0 + a1·px + a2·pw + a3·q(c)) - 1
# --------------------------------------------------------------------------
GATE_TT = {  # name -> (f00, f01, f10, f11)
    "FALSE": (0, 0, 0, 0), "AND": (0, 0, 0, 1), "X&~Y": (0, 0, 1, 0), "X": (0, 0, 1, 1),
    "~X&Y": (0, 1, 0, 0), "Y": (0, 1, 0, 1), "XOR": (0, 1, 1, 0), "OR": (0, 1, 1, 1),
    "NOR": (1, 0, 0, 0), "XNOR": (1, 0, 0, 1), "~Y": (1, 0, 1, 0), "X|~Y": (1, 0, 1, 1),
    "~X": (1, 1, 0, 0), "~X|Y": (1, 1, 0, 1), "NAND": (1, 1, 1, 0), "TRUE": (1, 1, 1, 1),
}
# Correlation-sensitive gates, one representative per equivalence class (output negation is free in SC).
OPERATOR_CLASSES = ["XNOR", "AND", "OR", "X&~Y", "X|~Y"]
# Full sensitive set (10 gates)
SENSITIVE_GATES = [n for n, tt in GATE_TT.items() if tt[3] - tt[2] - tt[1] + tt[0] != 0]


def affine_coeffs(name):
    f00, f01, f10, f11 = GATE_TT[name]
    return f00, f10 - f00, f01 - f00, f11 - f10 - f01 + f00


def joint_q(px, pw, c):
    """SCC parameterisation of the joint probability, differentiable in all args."""
    q0 = px * pw
    qmax = torch.minimum(px, pw)
    qmin = (px + pw - 1).clamp(min=0)
    return torch.where(c >= 0, (1 - c) * q0 + c * qmax, (1 + c) * q0 - c * qmin)


def phi_gate(name, x, w, c):
    """Bipolar output of an arbitrary two-input gate under dependence c (plain autograd)."""
    a0, a1, a2, a3 = affine_coeffs(name)
    px, pw = (1 + x) / 2, (1 + w) / 2
    p = a0 + a1 * px + a2 * pw + a3 * joint_q(px, pw, c)
    return 2 * p - 1


def gate_coeff_tensor(names):
    """(K,4) tensor of affine coefficients for a list of gate names."""
    return torch.tensor([affine_coeffs(n) for n in names], dtype=torch.float32)


def phi_gate_bank(coeffs, x, w, c):
    """Evaluate all K gates at once.  coeffs (K,4); x,w,c broadcastable; returns (..., K)."""
    px, pw = (1 + x) / 2, (1 + w) / 2
    q = joint_q(px, pw, c)
    px, pw, q = torch.broadcast_tensors(px, pw, q)
    feats = torch.stack([torch.ones_like(q), px, pw, q], dim=-1)  # (...,4)
    return 2 * (feats @ coeffs.t()) - 1
