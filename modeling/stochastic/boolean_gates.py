"""All 16 two-input Boolean functions on bit tensors, plus their probability models."""
import torch
from models.correlation_synapse import GATE_TT, affine_coeffs  # single source of truth

def gate_bits(name, X, Y):
    f00, f01, f10, f11 = GATE_TT[name]
    lut = torch.tensor([[f00, f01], [f10, f11]], dtype=torch.int8, device=X.device)
    return lut[X.long(), Y.long()]

def gate_prob(name, px, py, q):
    a0, a1, a2, a3 = affine_coeffs(name)
    return a0 + a1 * px + a2 * py + a3 * q

def apc(bits, dim):
    """Accumulative parallel counter: integer sum of bits along `dim`."""
    return bits.to(torch.int32).sum(dim)
