"""Bitstream <-> value conversion and stream statistics."""
import torch


def to_unipolar(x):
    return (1 + x) / 2


def to_bipolar(p):
    return 2 * p - 1


def estimate_bipolar(bits):
    """bits (L, ...) -> bipolar estimate (...)"""
    return 2 * bits.float().mean(0) - 1


def joint_prob(X, Y):
    return ((X == 1) & (Y == 1)).float().mean(0)


def scc(X, Y):
    """Alaghi–Hayes stochastic cross-correlation measured on finite streams."""
    px, py, q = X.float().mean(0), Y.float().mean(0), joint_prob(X, Y)
    q0 = px * py
    qmax = torch.minimum(px, py)
    qmin = (px + py - 1).clamp(min=0)
    up = (q - q0) / (qmax - q0).clamp(min=1e-12)
    dn = (q - q0) / (q0 - qmin).clamp(min=1e-12)
    return torch.where(q >= q0, up, dn)
