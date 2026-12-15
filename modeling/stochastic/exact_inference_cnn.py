r"""
Exact integer and bit-true inference for the shared-source gate LeNet-5 (models/gate_conv.py).

Per layer, L = 16 clocks, one state s(t) shared by every stream of the layer:
  B2S          X(t) = [s(t) < m]              m: level of the source neuron (0..L)
  source       R(t) = [s(t) < L/2]
  synapse      z(t) = TT[gate][2 X(t) + R(t)]
  APC          exact count over the patch (conv) or fan-in (fc) and the L clocks
  neuron       per-channel integer thresholds (BN + tanh + next-layer B2S folded)
  2x2 pool     literal 4-input OR of the B2S bits; = [s(t) < max m] because all four use the same s(t)
  C1 padding   level 0, i.e. an all-zero stream (background)
The closed form uses the same multiset counting as stochastic/exact_inference.py.
"""
import torch
from stochastic.exact_inference import grid, LUT, neuron_levels
from stochastic.gate_streams import TT

LAYERS = [("C1", "c1", "bn1", 2, 2), ("C3", "c3", "bn3", 0, 2), ("C5", "c5", "bn5", 0, 0),
          ("F6", "f6", "bn6", 0, 0), ("OUT", "fo", None, 0, 0)]


def fold_thresholds(f, n_in, n_out, L, direction, chunk=1 << 16, L_out=None):
    """Integer thresholds for  count -> f(2c/L - n_in) -> next B2S level, checked monotone on every count.
    L is this layer's stream length (the count range), L_out the next layer's (the number of thresholds), default L."""
    L_out = L if L_out is None else L_out
    C = n_in * L + 1
    g = grid(L_out)
    hist = torch.zeros(n_out, L_out + 1, dtype=torch.int64)
    prev = None
    for c0 in range(0, C, chunk):
        c = torch.arange(c0, min(C, c0 + chunk), dtype=torch.float32)
        u = (2 * c / L - n_in).unsqueeze(1).expand(-1, n_out).contiguous()
        m = torch.searchsorted(g, ((1 + f(u)) / 2).contiguous(), right=False)
        seq = m if prev is None else torch.cat([prev, m])
        d = seq[1:] - seq[:-1]
        assert bool(torch.where(direction > 0, (d >= 0).all(0), (d <= 0).all(0)).all()), "neuron not monotone"
        prev = m[-1:]
        hist.scatter_add_(1, m.t().contiguous(), torch.ones(n_out, m.shape[0], dtype=torch.int64))
    ge = hist.flip(1).cumsum(1).flip(1)[:, 1:]
    return torch.where(direction[:, None] > 0, C - ge, ge - 1)


@torch.no_grad()
def export_lenet5(model, L):
    model.eval()
    layers = []
    for name, gname, bname, pad, pool in LAYERS:
        g = getattr(model, gname)
        gates, _ = g.hard_choice()
        e = {"name": name, "gates": gates.long(), "n_in": g.in_features, "n_out": g.out_features,
             "conv": name in ("C1", "C3"), "k": getattr(g, "k", None), "in_ch": getattr(g, "in_ch", None),
             "pad": pad, "pool": pool}
        if bname is not None:
            bn = getattr(model, bname)
            d = torch.where(bn.weight < 0, -1, 1)
            if isinstance(bn, torch.nn.BatchNorm2d):
                f = lambda u, bn=bn: torch.tanh(bn(u[:, :, None, None]))[:, :, 0, 0]
            else:
                f = lambda u, bn=bn: torch.tanh(bn(u))
            e["thr"], e["dir"] = fold_thresholds(f, g.in_features, g.out_features, L, d), d
        layers.append(e)
    assert float(model.scale.log_s.exp()) > 0
    return {"L": L, "layers": layers}


def cols(m, k, pad):
    """(B, C, H, W) -> (B, C*k*k, Ho*Wo), zero padding, column order (c, ky, kx), positions row-major."""
    if pad:
        m = torch.nn.functional.pad(m, (pad,) * 4, value=0)
    B, C = m.shape[:2]
    w = m.unfold(2, k, 1).unfold(3, k, 1)                                   # (B, C, Ho, Wo, k, k)
    Ho, Wo = w.shape[2], w.shape[3]
    return w.permute(0, 1, 4, 5, 2, 3).reshape(B, C * k * k, Ho * Wo), Ho, Wo


def pool2(m):
    B, C, H, W = m.shape
    return m.reshape(B, C, H // 2, 2, W // 2, 2).amax(dim=(3, 5))


def _neuron(c, e):
    """c (B, C, P) or (B, C) counts -> levels, per-channel thresholds."""
    if c.dim() == 2:
        return neuron_levels(c, e["thr"], e["dir"])
    B, C, P = c.shape
    return neuron_levels(c.permute(0, 2, 1).reshape(B * P, C).contiguous(), e["thr"], e["dir"]).reshape(B, P, C).permute(0, 2, 1)


def _cnt(v, L, s0):
    base = v.clamp(0, L)
    if s0 is None:
        return base
    return base - (v > 0).long() + (s0.view(-1, *([1] * (v.dim() - 1))) < v).long()


def counts_closed(mc, gates, L, s0=None):
    """mc (B, n, P) levels -> counts (B, out, P) from the multiset closed form."""
    f = TT[gates].double()
    r = torch.full_like(mc, L // 2)
    cm, cr, c11 = _cnt(mc, L, s0), _cnt(r, L, s0), _cnt(torch.minimum(mc, r), L, s0)
    N = [L - cm - cr + c11, cr - c11, cm - c11, c11]
    return sum(f[..., k] @ N[k].double() for k in range(4)).round().long()


def run_closed(cfg, m0, s0s=None):
    """m0 (B, 28, 28) input levels.  Returns (record, pred); record[name] has count / level / pooled."""
    L, src, rec = cfg["L"], (m0.unsqueeze(1) if m0.dim() == 3 else m0), {}      # (B, H, W) or (B, C, H, W)
    for li, e in enumerate(cfg["layers"]):
        s0 = None if s0s is None else s0s[li]
        if e["conv"]:
            mc, Ho, Wo = cols(src, e["k"], e["pad"])
            c = counts_closed(mc, e["gates"], L, s0)
            lev = _neuron(c, e)
            r = {"count": c.reshape(-1, e["n_out"], Ho, Wo), "level": lev.reshape(-1, e["n_out"], Ho, Wo)}
            src = pool2(r["level"]) if e["pool"] else r["level"]
            r["pooled"] = src
        else:
            c = counts_closed(src.flatten(1).unsqueeze(-1), e["gates"], L, s0)[..., 0]
            r = {"count": c}
            if "thr" in e:
                src = r["level"] = neuron_levels(c, e["thr"], e["dir"])
        rec[e["name"]] = r
    return rec, rec["OUT"]["count"].argmax(1)


def run_bit(cfg, m0, seqs, record_clock=False, record_synapse=False, bchunk=16):
    """Literal hardware, clock by clock: B2S comparators, 4-input OR pooling on bits, every synapse evaluating
    its own 4-bit gate, exact APC.  seqs[li]: (L, B) states for layer li.  Returns (record, pred)."""
    outs = []
    for b0 in range(0, m0.shape[0], bchunk):
        sl = slice(b0, b0 + bchunk)
        outs.append(_run_bit(cfg, m0[sl], [s[:, sl] for s in seqs], record_clock, record_synapse))
    rec = {}
    for name in outs[0][0]:
        rec[name] = {k: torch.cat([o[0][name][k] for o in outs]) for k in outs[0][0][name]}
    return rec, torch.cat([o[1] for o in outs])


def _run_bit(cfg, m0, seqs, record_clock, record_synapse):
    L, rec = cfg["L"], {}
    src, src_pool = (m0.unsqueeze(1) if m0.dim() == 3 else m0), False
    for li, e in enumerate(cfg["layers"]):
        s = seqs[li]
        acc, in_bits, apcs, syn = None, [], [], []
        base = (e["gates"] * 4).view(1, e["n_out"], e["n_in"], 1)
        for t in range(L):
            b = (s[t].view(-1, *([1] * (src.dim() - 1))) < src).to(torch.uint8)       # B2S of every source neuron
            if src_pool:
                b = pool2(b)                                                         # 4-input OR on bits
            if e["conv"]:
                bits, Ho, Wo = cols(b, e["k"], e["pad"])
            else:
                bits = b.flatten(1).unsqueeze(-1)
            R = (s[t] < L // 2).long().view(-1, 1, 1, 1)
            z = LUT[base + 2 * bits.long().unsqueeze(1) + R]                         # (B, out, n, P)
            apc = z.sum(2, dtype=torch.long)
            acc = apc if acc is None else acc + apc
            if record_clock:
                in_bits.append(b); apcs.append(apc)
            if record_synapse:
                syn.append(z)
        r = {}
        if e["conv"]:
            r["count"] = acc.reshape(-1, e["n_out"], Ho, Wo)
            r["level"] = _neuron(acc, e).reshape(-1, e["n_out"], Ho, Wo)
            nxt, nxt_pool = r["level"], bool(e["pool"])
        else:
            r["count"] = acc[..., 0]
            nxt, nxt_pool = (neuron_levels(r["count"], e["thr"], e["dir"]) if "thr" in e else None), False
            if "thr" in e:
                r["level"] = nxt
        if record_clock:
            r["in_bits"] = torch.stack(in_bits, 1)                                  # (B, L, *input shape)
            r["apc"] = torch.stack(apcs, 1).reshape(r["count"].shape[0], L, *r["count"].shape[1:])
        if record_synapse:
            r["synapse_bits"] = torch.stack(syn, 1)                                 # (B, L, out, n, P)
        rec[e["name"]] = r
        src, src_pool = nxt, nxt_pool
    return rec, rec["OUT"]["count"].argmax(1)
