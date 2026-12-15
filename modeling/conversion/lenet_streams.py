r"""
Other random-source arrangements for the gate LeNet-5.  Every layer shares one activation source A (the 16 values its
B2S comparators see: X(t) = [A(t) < m]) and one random-input stream R (16 bits).  The deployed arrangement is A = de
Bruijn and R(t) = [A(t) < 8], the same source (maximally correlated); here A and R can come from independent
generators.  The pair (A, R) is fixed per layer and repeats for every image and position, so a gate's count at input
level m is still an exact integer function of m.  With
    cm(m)  = #{t : A(t) < m}             (ones in the activation stream)
    n11(m) = #{t : A(t) < m, R(t) = 1}   r = #{t : R(t) = 1}
gate g (truth table f00 f01 f10 f11, index 2X + R) adds
    count_g(m) = k_g + p_g cm(m) + q_g n11(m),   k = f01 r + f00 (16 - r),  p = f10 - f00,  q = f11 - f10 - f01 + f00
(the deployed table is cm = m, n11 = min(m, 8), r = 8).  So the conversion runs unchanged on the layer's table
(gate_dictionary.use_table), the integer model is two convolutions of the level features cm, n11 plus a constant,
and a clock-by-clock simulator with the two streams checks it bit for bit.

Arrangements (layer_sources):
    correlated  A = de Bruijn (start 1), R = [A < 8]                                   the deployed hardware
    db_lfsr     A = de Bruijn, random start; R = [B < 8], B an independent 4-bit LFSR  (other primitive polynomial)
    lfsr_lfsr   A = 4-bit LFSR, R = [B < 8], B a 4-bit LFSR on the other polynomial; random nonzero starts
                (a 4-bit LFSR has period 15 and never visits 0: over 16 clocks one value repeats, so cm(m) != m)
    tap0/1/2    A = de Bruijn (start 1), R = bit k of A itself: no second generator, only another wire of the
                register.  Any full-period A encodes the levels exactly (cm = m); what the arrangement sets is
                n11(m) = #{a < m : bit k of a = 1}: tap0 floor(m / 2) (the ideal's m / 2 up to rounding), tap1 and tap2
                coarser staircases; the deployed R = [A < 8] = NOT bit 3 gives min(m, 8).
    ideal       the infinite-length limit of independent streams (cm = m, n11 = m / 2, r = 8): the gates become
                5-level linear weights {-1, -1/2, 0, 1/2, 1}; float only, no integer model.
"""
import torch
import torch.nn.functional as F
from stochastic.gate_streams import TT
from stochastic.exact_inference import lfsr_states, LUT, neuron_levels
from stochastic.exact_inference_cnn import cols, pool2, _neuron
from conversion import gate_dictionary as gd
from conversion.gate_dictionary import L, debruijn_sequence
from conversion.lenet import ConvertedLeNet, level_value

KINDS = ("correlated", "db_lfsr", "lfsr_lfsr", "tap0", "tap1", "tap2", "ideal")


def layer_sources(kind, n_layers=5, seed=0):
    """Per layer (A, R), each (16,) long: A the source values of the layer's B2S, R its random-input bits."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda lo: int(torch.randint(lo, L, (1,), generator=g))
    out = []
    for _ in range(n_layers):
        if kind == "correlated":
            A = debruijn_sequence()
            R = (A < L // 2).long()
        elif kind in ("tap0", "tap1", "tap2"):
            A = debruijn_sequence()
            R = (A >> int(kind[-1])) & 1
        elif kind in ("db_lfsr", "lfsr_lfsr"):
            A = debruijn_sequence(rnd(0)) if kind == "db_lfsr" else lfsr_states(L, torch.tensor([rnd(1)]), 0)[:, 0]
            R = (lfsr_states(L, torch.tensor([rnd(1)]), 1)[:, 0] < L // 2).long()
        else:
            raise ValueError(kind)
        out.append((A.long(), R.long()))
    return out


def _coefs(r, n=L):
    f = TT.long()                                                             # (16, 4): f00 f01 f10 f11
    return f[:, 2] - f[:, 0], f[:, 3] - f[:, 2] - f[:, 1] + f[:, 0], f[:, 1] * r + f[:, 0] * (n - r)


def stream_table(A, R):
    """Exact per-gate counts of a layer with sources (A, R), clock by clock, (16, 17) long, and their rank-3 form
    {cm, n11 (17,) float64; p, q, k (16,) long; r}.  A stream of length n gives levels 0..n (17 for the deployed 16)."""
    n = len(A)
    m = torch.arange(n + 1)
    X = (A[None, :] < m[:, None]).long()                                      # (17 levels, 16 clocks)
    count = TT.long()[:, 2 * X + R[None, :]].sum(-1)                          # (16, 17)
    cm, n11, r = X.sum(1), (X * R[None, :]).sum(1), int(R.sum())
    p, q, k = _coefs(r, n)
    assert torch.equal(count, k[:, None] + p[:, None] * cm[None] + q[:, None] * n11[None]), "rank-3 form"
    return count, {"cm": cm.double(), "n11": n11.double(), "p": p, "q": q, "k": k, "r": r}


def ideal_table():
    """Expected counts of independent streams (infinite length): cm = m, n11 = m / 2, r = 8 (not integers)."""
    m = torch.arange(L + 1, dtype=torch.float64)
    p, q, k = _coefs(L // 2)
    tb = {"cm": m, "n11": m / 2, "p": p, "q": q, "k": k, "r": L // 2}
    return table_counts(tb), tb


def table_counts(tb):
    return tb["k"][:, None] + tb["p"][:, None] * tb["cm"][None] + tb["q"][:, None] * tb["n11"][None]


def tables_for(kind, seed=0, n_layers=5):
    """(tables, sources): per layer rank-3 tables and, except for 'ideal', the (A, R) streams they come from."""
    if kind == "ideal":
        return [ideal_table()[1] for _ in range(n_layers)], None
    src = layer_sources(kind, n_layers, seed)
    return [stream_table(A, R)[1] for A, R in src], src


def correlated_tables(Ls):
    """(tables, sources) of the shared-source hardware with stream length Ls[li] in layer li: A a de Bruijn register
    of that length, R = [A < Ls[li] / 2].  Ls all 16 is the deployed arrangement."""
    src = []
    for n in Ls:
        A = gd.debruijn_states(n).long()
        src.append((A, (A < n // 2).long()))
    return [stream_table(A, R)[1] for A, R in src], src


def _length(tb):
    return len(tb["cm"]) - 1


def use(tb):
    """Make tb the gate dictionary's table (the conversion of one layer runs on it)."""
    n = _length(tb)
    assert n == gd.L, "gd.set_levels(n) first"
    basis = torch.stack([tb["cm"], tb["n11"], torch.ones(n + 1, dtype=torch.float64)], 1)
    coef = torch.stack([2 * tb["p"] / n, 2 * tb["q"] / n, 2 * tb["k"] / n - 1], 1).double()
    gd.use_table(table_counts(tb).double(), basis, coef)


def _kernels(tb, g):
    return tb["p"][g].double(), tb["q"][g].double(), tb["k"][g].sum(1).double()


# ------------------------------------------------------------------------------------------ float model
class TableLeNet(ConvertedLeNet):
    """ConvertedLeNet whose converted layers count with their own stream tables instead of the shared-source gate
    modules.  A converted layer must read levels (quant 'all' or 'auto'); thresholds fold exactly as before, because
    u = 2 count / L - n_in holds for any table."""
    IN_CH = (1, 6, 16)

    def __init__(self, fp, tables):
        super().__init__(fp)
        self.tables, self.gates = tables, [None] * 5

    def set_layer(self, li, s, t, gates=None, logits=None):
        assert gates is not None, "stream tables need hard gates"
        super().set_layer(li, s, t, gates=gates)
        self.gates[li] = gates.long().reshape(self.gate(li).out_features, -1)

    def _gate_u(self, li, v):
        tb, g = self.tables[li], self.gates[li]
        n = _length(tb)
        m = ((v + 1) * n / 2).round().long()
        assert float((level_value(m, n) - v).abs().max()) < 1e-4, "stream-table layers read levels"
        fc, fn = tb["cm"].float()[m], tb["n11"].float()[m]
        P, Q, K0 = (w.float() for w in _kernels(tb, g))
        if li <= 2:
            shp = (g.shape[0], self.IN_CH[li], 5, 5)
            c = F.conv2d(fc, P.reshape(shp)) + F.conv2d(fn, Q.reshape(shp)) + K0.view(1, -1, 1, 1)
        else:
            c = fc.flatten(1) @ P.t() + fn.flatten(1) @ Q.t() + K0
        return 2 * c / n - g.shape[1]


# ------------------------------------------------------------------------------------------ integer models
@torch.no_grad()
def run_table(cfg, m0, tables):
    """Integer model: record / prediction as exact_inference_cnn.run_closed, counts from the per-layer tables."""
    src, rec = (m0.unsqueeze(1) if m0.dim() == 3 else m0), {}
    for li, e in enumerate(cfg["layers"]):
        tb, g = tables[li], e["gates"].long()
        P, Q, K0 = _kernels(tb, g)
        if e["conv"]:
            mc, Ho, Wo = cols(src, e["k"], e["pad"])                            # padding = level 0
            c = (P @ tb["cm"][mc] + Q @ tb["n11"][mc] + K0.view(1, -1, 1)).round().long()
            lev = _neuron(c, e)
            r = {"count": c.reshape(-1, e["n_out"], Ho, Wo), "level": lev.reshape(-1, e["n_out"], Ho, Wo)}
            src = pool2(r["level"]) if e["pool"] else r["level"]
            r["pooled"] = src
        else:
            x = src.flatten(1)
            c = (tb["cm"][x] @ P.t() + tb["n11"][x] @ Q.t() + K0).round().long()
            r = {"count": c}
            if "thr" in e:
                src = r["level"] = neuron_levels(c, e["thr"], e["dir"])
        rec[e["name"]] = r
    return rec, rec["OUT"]["count"].argmax(1)


@torch.no_grad()
def run_bit_two(cfg, m0, sources, bchunk=32):
    """Literal clock-by-clock hardware with each layer's two streams: X(t) = [A(t) < m] for every source neuron,
    4-input OR pooling on bits, z = TT[gate][2 X + R(t)], exact APC.  Returns (record, pred) like run_bit."""
    outs = [_run_bit_two(cfg, m0[b0:b0 + bchunk], sources) for b0 in range(0, m0.shape[0], bchunk)]
    rec = {nm: {k: torch.cat([o[0][nm][k] for o in outs]) for k in outs[0][0][nm]} for nm in outs[0][0]}
    return rec, torch.cat([o[1] for o in outs])


def _run_bit_two(cfg, m0, sources):
    rec = {}
    src, src_pool = (m0.unsqueeze(1) if m0.dim() == 3 else m0), False
    for li, e in enumerate(cfg["layers"]):
        A, R = sources[li]
        acc = None
        base = (e["gates"].long() * 4).view(1, e["n_out"], e["n_in"], 1)
        for t in range(len(A)):
            b = (A[t] < src).to(torch.uint8)                                    # B2S of every source neuron
            if src_pool:
                b = pool2(b)                                                    # 4-input OR on bits
            bits = cols(b, e["k"], e["pad"])[0] if e["conv"] else b.flatten(1).unsqueeze(-1)
            z = LUT[base + 2 * bits.long().unsqueeze(1) + int(R[t])]            # (B, out, n, P)
            apc = z.sum(2, dtype=torch.long)
            acc = apc if acc is None else acc + apc
        r = {}
        if e["conv"]:
            Ho = Wo = int(round(acc.shape[-1] ** 0.5))
            r["count"] = acc.reshape(-1, e["n_out"], Ho, Wo)
            r["level"] = _neuron(acc, e).reshape(-1, e["n_out"], Ho, Wo)
            nxt, nxt_pool = r["level"], bool(e["pool"])
        else:
            r["count"] = acc[..., 0]
            nxt, nxt_pool = (neuron_levels(r["count"], e["thr"], e["dir"]) if "thr" in e else None), False
            if "thr" in e:
                r["level"] = nxt
        rec[e["name"]] = r
        src, src_pool = nxt, nxt_pool
    return rec, rec["OUT"]["count"].argmax(1)


@torch.no_grad()
def integer_eval_table(model, cfg, m0, labels, x, tables, sources=None, deploy_n=0, chunk=500):
    """exact = run_table on every image; deploy = run_bit_two on the first deploy_n images (needs the streams).
    Cross-checks as lenet.integer_eval: the float hard-q model's levels / OUT counts vs exact on every image, and every
    count and level of exact vs deploy."""
    pe, ph, pd = [], [], []
    mm = {"hardq_vs_exact_levels": 0, "hardq_vs_exact_out_counts": 0, "exact_vs_deploy_values": 0, "values_compared": 0}
    nxt = {"C1": ("C3", "pooled"), "C3": ("C5", "pooled"), "C5": ("F6", "level"), "F6": ("OUT", "level")}
    for i in range(0, len(m0), chunk):
        rc, pc = run_table(cfg, m0[i:i + chunk], tables)
        pe.append(pc)
        logits, rh = model(x[i:i + chunk], quant="all", record=True)
        ph.append(logits.argmax(1))
        for nm, (to, key) in nxt.items():
            mm["hardq_vs_exact_levels"] += int((rh[to] != rc[nm][key]).sum())
        c = (rh["OUT_u"].double() + cfg["layers"][-1]["n_in"]) * _length(tables[-1]) / 2
        mm["hardq_vs_exact_out_counts"] += int((c.round().long() != rc["OUT"]["count"]).sum())
        if sources is not None and i < deploy_n:
            n = min(len(pc), deploy_n - i)
            rb, pb = run_bit_two(cfg, m0[i:i + n], sources)
            pd.append(pb)
            for nm in rb:
                for k in rb[nm]:
                    mm["exact_vs_deploy_values"] += int((rc[nm][k][:n] != rb[nm][k]).sum())
                    mm["values_compared"] += rb[nm][k].numel()
            mm["exact_vs_deploy_values"] += int((pc[:n] != pb).sum())
    pe = torch.cat(pe)
    mm["hardq_vs_exact_predictions"] = int((torch.cat(ph) != pe).sum())
    deploy = (torch.cat(pd) == labels[:deploy_n]).float().mean().item() if pd else None
    return {"exact": (pe == labels).float().mean().item(), "deploy": deploy, "mismatch": mm}
