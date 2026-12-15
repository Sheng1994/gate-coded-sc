r"""
Exact, integer, bit-level inference for a trained SHARED-SOURCE gate network (source="shr", pr=0.5).

Hardware model, per layer and per sample, over L = 2^n clocks with one state sequence s(t) in {0..L-1}:
  B2S     X_i(t) = [s(t) < m_i]          m_i in {0..L}: the input level held in the B2S register
  source  R(t)   = [s(t) < L/2]          the same state s(t): this is what "shared source" means
  synapse z_ij(t) = F_ij(X_i(t), R(t))   F_ij: one of the 16 gates, a 4-bit id
  APC     c_j = sum_t sum_i z_ij(t)      integer in 0 .. n_in*L
  hidden  m_j = #{k : c_j >= T_jk}       (or <= T_jk for a decreasing neuron): L integer thresholds per neuron,
                                          folded at export time from BN + tanh + the next layer's B2S quantiser
  readout argmax_j c_j                   (the logit scale is positive, so it cannot change the argmax)

Sequences s(t):
  full-period  every state 0..L-1 exactly once (binary counter, de Bruijn = LFSR with the zero state inserted,
               any permutation).  Every bit of the layer is a function of s(t) alone, so c_j depends only on
               the MULTISET of states: all full-period sequences give identical counts.
  "lfsr"       plain maximal-length LFSR: states 1..L-1 once each, the start state s0 once more, never 0.

Closed form.  For a multiset S of states and integer thresholds m and r (r = L/2):
  cnt(v) = #{s in S : s < v},   N11 = cnt(min(m, r)),   N10 = cnt(m) - N11,   N01 = cnt(r) - N11,
  N00 = L - cnt(m) - cnt(r) + N11,   c_j = sum_i  f00 N00 + f01 N01 + f10 N10 + f11 N11.
  full period: cnt(v) = v.     LFSR: cnt(v) = v - [v > 0] + [s0 < v].
"""
import torch
from models.gate_layer import GateLinear, LogitScale
from models.baseline import SCActivation
from stochastic.gate_streams import TT, maximal_taps, gate_layer_stochastic

LUT = TT.to(torch.uint8).flatten()          # index = 4*gate + 2*X + R   (TT columns: f00 f01 f10 f11)


def grid(L):
    """Comparator values of a full-period sequence as the float simulators see them: (k + 0.5) / L."""
    return (torch.arange(L, dtype=torch.float32) + 0.5) / L


def quantize(p, L):
    """B2S register level m = #{k : (k + 0.5)/L < p}.  With this rule the integer model reproduces the float
    'lds' simulator bit for bit, because that simulator computes X = [(k + 0.5)/L < p]."""
    return torch.searchsorted(grid(L), p.float().contiguous(), right=False)


# ------------------------------------------------------------------------------------------ export
@torch.no_grad()
def _fold_neuron(act, n_in, n_out, L, chunk=1 << 16):
    """Integer thresholds equivalent to  count -> tanh(BN(2c/L - n_in)) -> next-layer B2S level.
    Evaluates the float neuron on every possible count once, checks it is monotone, and returns
    thr (n_out, L) and dir (n_out,) such that  m = #{k : c >= thr_k}  (dir=+1)  or  #{k : c <= thr_k}  (dir=-1)."""
    C = n_in * L + 1
    g = grid(L)
    w = act.norm.weight if isinstance(act.norm, torch.nn.BatchNorm1d) else torch.ones(n_out)
    direction = torch.where(w < 0, -1, 1)
    hist = torch.zeros(n_out, L + 1, dtype=torch.int64)
    prev = None
    for c0 in range(0, C, chunk):
        c = torch.arange(c0, min(C, c0 + chunk), dtype=torch.float32)
        u = (2 * c / L - n_in).unsqueeze(1).expand(-1, n_out).contiguous()   # same float ops as the simulator
        m = torch.searchsorted(g, ((1 + act(u)) / 2).contiguous(), right=False)
        seq = m if prev is None else torch.cat([prev, m])
        d = seq[1:] - seq[:-1]
        ok = torch.where(direction > 0, (d >= 0).all(0), (d <= 0).all(0))
        assert bool(ok.all()), "a neuron is not monotone in its count; thresholds would be invalid"
        prev = m[-1:]
        hist.scatter_add_(1, m.t().contiguous(), torch.ones(n_out, m.shape[0], dtype=torch.int64))
    ge = hist.flip(1).cumsum(1).flip(1)[:, 1:]          # ge[:, k-1] = #{c : m(c) >= k},  k = 1..L
    thr = torch.where(direction[:, None] > 0, C - ge, ge - 1)
    return thr, direction


@torch.no_grad()
def export_config(model, L):
    """Deployed, all-integer description of a trained shared-source GateMLP for stream length L."""
    model.eval()
    for g in model.gate_layers():
        assert g.source == "shr" and g.pr == 0.5, "exact inference is defined for the shared source, pr = 0.5"
    mods, layers, i = list(model.net), [], 0
    while i < len(mods):
        g = mods[i]
        assert isinstance(g, GateLinear)
        gates, _ = g.hard_choice()
        e = {"gates": gates.long(), "n_in": g.in_features, "n_out": g.out_features}
        nxt = mods[i + 1] if i + 1 < len(mods) else None
        if isinstance(nxt, SCActivation):
            e["kind"] = "hidden"
            e["thr"], e["dir"] = _fold_neuron(nxt, g.in_features, g.out_features, L)
        else:
            e["kind"] = "readout"
            if isinstance(nxt, LogitScale):
                assert float(nxt.log_s.exp()) > 0
        layers.append(e)
        i += 2 if nxt is not None else 1
    return {"L": L, "layers": layers}


def neuron_levels(c, thr, direction):
    """Integer neuron: counts (B, out) -> next-layer levels (B, out) using only comparisons."""
    out = torch.empty_like(c)
    L = thr.shape[1]
    for j in range(c.shape[1]):
        cj = c[:, j].contiguous()
        if direction[j] > 0:
            out[:, j] = torch.searchsorted(thr[j].contiguous(), cj, right=True)             # #{k : thr_k <= c}
        else:
            out[:, j] = L - torch.searchsorted(thr[j].flip(0).contiguous(), cj, right=False)  # #{k : thr_k >= c}
    return out


# ------------------------------------------------------------------------------------- sequences
def _step(state, taps, mask, debruijn):
    fb = torch.zeros_like(state)
    for tp in taps:
        fb ^= (state >> (tp - 1)) & 1
    if debruijn:                                         # NOR of the low n-1 bits inserts the all-zero state
        fb ^= ((state & (mask >> 1)) == 0).long()
    return ((state << 1) | fb) & mask


def lfsr_states(L, start, which=0, debruijn=False):
    """(L, B) integer states of an n-bit Fibonacci LFSR (L = 2^n) from start states (B,).
    debruijn=True adds the zero state, giving period exactly L."""
    n = L.bit_length() - 1
    taps, mask = maximal_taps(n)[which], L - 1
    s, out = start.clone().long(), torch.empty(L, start.numel(), dtype=torch.long)
    for t in range(L):
        out[t] = s
        s = _step(s, taps, mask, debruijn)
    return out


def make_sequence(kind, L, B, generator):
    """Returns (states (L, B), s0 (B,) or None).  s0 is the start state that matters for the plain LFSR."""
    if kind == "counter":
        start = torch.randint(0, L, (B,), generator=generator)
        return (start[None] + torch.arange(L)[:, None]) % L, None
    if kind == "perm":
        return torch.rand(L, B, generator=generator).argsort(0), None
    if kind == "debruijn":
        return lfsr_states(L, torch.randint(0, L, (B,), generator=generator), debruijn=True), None
    if kind == "lfsr":
        s0 = torch.randint(1, L, (B,), generator=generator)
        return lfsr_states(L, s0), s0
    raise ValueError(kind)


# ------------------------------------------------------------------------ three implementations
def _cnt(v, L, s0):
    base = v.clamp(0, L)
    if s0 is None:
        return base
    return base - (v > 0).long() + (s0.view(-1, 1) < v).long()


def closed_form_layer(m, gates, L, s0=None):
    f = TT[gates].double()                                                  # (out, in, 4)
    r = torch.full_like(m, L // 2)
    cm, cr, c11 = _cnt(m, L, s0), _cnt(r, L, s0), _cnt(torch.minimum(m, r), L, s0)
    N = [L - cm - cr + c11, cr - c11, cm - c11, c11]                        # N00 N01 N10 N11
    return sum(N[k].double() @ f[..., k].t() for k in range(4)).round().long()


def factorized_layer(m, gates, L, states):
    """The fast matmul simulator on explicit integer states: U = (s + 0.5)/L, x = 2m/L - 1."""
    U = (states.float() + 0.5) / L
    cnt = gate_layer_stochastic(2 * m.float() / L - 1, gates, torch.zeros_like(gates), ["shr"], L, 0.5,
                                U=U, V=U, return_count=True)
    c = cnt.round().long()
    assert (cnt - c).abs().max() < 1e-3, "fast simulator returned a non-integer count"
    return c


def bit_true_layer(m, gates, L, states, bchunk=16):
    """Literal hardware: every clock, every synapse looks up its own 4-bit gate on the actual bits."""
    B, out = m.shape[0], gates.shape[0]
    c = torch.zeros(B, out, dtype=torch.long)
    base = (gates * 4).unsqueeze(0)
    for b0 in range(0, B, bchunk):
        mb, sb = m[b0:b0 + bchunk], states[:, b0:b0 + bchunk]
        acc = torch.zeros(mb.shape[0], out, dtype=torch.long)
        for t in range(L):
            X = (sb[t][:, None] < mb).long()                                   # B2S comparators
            R = (sb[t] < L // 2).long()                                        # the shared source bit
            acc += LUT[base + (2 * X)[:, None, :] + R[:, None, None]].sum(-1, dtype=torch.long)
        c[b0:b0 + bchunk] = acc
    return c


def run(cfg, m0, impl, seqs=None, s0s=None):
    """Whole network.  impl in {closed, factorized, bit}.  seqs: per-layer (L, B) states (factorized, bit);
    s0s: per-layer LFSR start states for the closed form (None = full period).  Returns (counts, levels, pred)."""
    L, m, counts, levels = cfg["L"], m0, [], [m0]
    for li, e in enumerate(cfg["layers"]):
        if impl == "closed":
            c = closed_form_layer(m, e["gates"], L, None if s0s is None else s0s[li])
        elif impl == "factorized":
            c = factorized_layer(m, e["gates"], L, seqs[li])
        else:
            c = bit_true_layer(m, e["gates"], L, seqs[li])
        counts.append(c)
        if e["kind"] == "hidden":
            m = neuron_levels(c, e["thr"], e["dir"])
            levels.append(m)
    return counts, levels, counts[-1].argmax(1)
