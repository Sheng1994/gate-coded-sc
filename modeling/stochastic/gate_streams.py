r"""
Exact Mode-B (real finite bitstream) evaluation of a HARDENED gate layer.

Synapse output bit:  z_ij(t) = F_ij(X_i(t), R_s(t)).  R_s(t) is one bit shared by the whole layer
(one source per layer, the cheap hardware choice), so the APC count factorises exactly:
    F(X, R) = (1-R) [f00 + (f10-f00) X] + R [f01 + (f11-f01) X]
    count_j(t) = sum_s (1-R_s(t)) (c0_sj + X(t) @ D0_s[:, j]) + R_s(t) (c1_sj + X(t) @ D1_s[:, j])
This is integer arithmetic on the actual bits, and no (B, out, in) tensor is formed.

rng = "iid": U(t), V(t) i.i.d. uniform every clock (what all earlier Mode-B runs used).
rng = "lds": over the L clocks U takes every value (k+0.5)/L exactly once, in a random order.  This is
             an IDEALISED full-period sequence.  V is an independent permutation.
rng = "lfsr": a real n-bit maximal-length Fibonacci LFSR, L = 2^n, U = state / 2^n.  Its period is
             2^n - 1 and it never visits state 0, so over L clocks one value repeats and 0 is missing:
             the small systematic offset that the idealised "lds" hides.  Each sample starts at a random
             nonzero state; the second RNG (V, or the weight RNG) uses a DIFFERENT primitive polynomial,
             because two LFSRs with the same polynomial are only time shifts of each other.
"""
import functools
import itertools
import torch
from models.correlation_synapse import GATE_TT
from models.gate_layer import GATE_NAMES

TT = torch.tensor([GATE_TT[n] for n in GATE_NAMES], dtype=torch.float32)       # (16, 4): f00 f01 f10 f11


def _period(n, taps):
    s = start = 1
    for k in range(1, 1 << n):
        fb = 0
        for t in taps:
            fb ^= (s >> (t - 1)) & 1
        s = ((s << 1) | fb) & ((1 << n) - 1)
        if s == start:
            return k
    return None


@functools.lru_cache(maxsize=None)
def maximal_taps(n):
    """The first two tap sets (searched, then verified) that give a maximal-length n-bit LFSR."""
    found = []
    for r in (1, 3):
        for rest in itertools.combinations(range(1, n), r):
            taps = (n,) + tuple(sorted(rest, reverse=True))
            if _period(n, taps) == (1 << n) - 1:
                found.append(taps)
                if len(found) == 2:
                    return tuple(found)
    raise ValueError(f"no two maximal tap sets found for n={n}")


def lfsr_uniforms(L, B, which=0, generator=None, device="cpu"):
    n = L.bit_length() - 1
    assert 1 << n == L and n >= 3, "lfsr mode needs L = 2^n"
    taps = maximal_taps(n)[which]
    mask = (1 << n) - 1
    state = torch.randint(1, 1 << n, (B,), generator=generator, dtype=torch.int64)
    out = torch.empty(L, B, dtype=torch.float32)
    for t in range(L):
        out[t] = state.float() / (1 << n)
        fb = torch.zeros_like(state)
        for tp in taps:
            fb ^= (state >> (tp - 1)) & 1
        state = ((state << 1) | fb) & mask
    return out.to(device)


def uniforms(L, B, rng, generator=None, device="cpu", which=0):
    if rng == "iid":
        return torch.rand(L, B, generator=generator, device=device)
    if rng == "lds":
        perm = torch.rand(L, B, generator=generator, device=device).argsort(0).float()
        return (perm + 0.5) / L
    if rng == "lfsr":
        return lfsr_uniforms(L, B, which, generator, device)
    raise ValueError(rng)


def source_bits(state, u, v, pr):
    if state == "shr":
        return (u < pr).float()
    if state == "inv":
        return ((1 - u) < pr).float()
    return (v < pr).float()


@torch.no_grad()
def gate_layer_stochastic(x, gate_idx, state_idx, states, L, pr=0.5, rng="iid", generator=None, chunk=64,
                          U=None, V=None, return_count=False):
    """x (B, in) bipolar.  Returns the bipolar APC output u (B, out) = 2 * mean_t count - n_in, or the raw
    APC total over the L clocks when return_count=True."""
    B, n_in = x.shape
    dev = x.device
    px = (1 + x) / 2
    f00, f01, f10, f11 = TT.to(dev)[gate_idx].unbind(-1)                        # each (out, in)
    if U is None:
        U = uniforms(L, B, rng, generator, dev, which=0)
    if V is None:
        V = uniforms(L, B, rng, generator, dev, which=1)
    terms = []
    for s, st in enumerate(states):
        m = (state_idx == s).float()
        terms.append((st, (m * f00).sum(1), (m * f01).sum(1), (m * (f10 - f00)).t(), (m * (f11 - f01)).t()))
    count = torch.zeros(B, gate_idx.shape[0], device=dev)
    for t0 in range(0, L, chunk):
        u, v = U[t0:t0 + chunk], V[t0:t0 + chunk]                                 # (l, B)
        X = (u.unsqueeze(-1) < px.unsqueeze(0)).float()                          # (l, B, in)
        for st, c0, c1, D0, D1 in terms:
            R = source_bits(st, u, v, pr).unsqueeze(-1)                          # (l, B, 1)
            count += ((1 - R) * (c0 + X @ D0) + R * (c1 + X @ D1)).sum(0)
    return count if return_count else 2 * count / L - n_in


@torch.no_grad()
def gate_mlp_stochastic(model, x, L, rng="iid", generator=None):
    """Layer-by-layer Mode B for a GateMLP in eval mode: bits through every gate, APC, then the digital
    per-neuron BN+tanh on the counted value, re-encoded as the next layer's streams."""
    from models.gate_layer import GateLinear
    h = x.flatten(1)
    for m in model.net:
        if isinstance(m, GateLinear):
            g, s = m.hard_choice()
            h = gate_layer_stochastic(h, g, s, m.states, L, m.pr, rng, generator)
        else:
            h = m(h)
    return h
