r"""
The 16 x 17 response table of the hard gates, read off the existing exact CPC arithmetic (not assumed).

count[k, m]: what ONE synapse with gate k adds to its neuron's APC count over the L = 16 clocks of a full-period
shared-source sequence when its input neuron sits at level m (0..16):
    X(t) = [s(t) < m],  R(t) = [s(t) < L/2],  z(t) = TT[k][2 X(t) + R(t)],  count = sum_t z(t)
phi[k, m] = 2 count / L - 1 is the same thing in the bipolar units the float model uses, so a layer's
    u = 2 c / L - n_in = sum_i phi[k_i, m_i]
exactly.  Level m encodes the bipolar value x(m) = 2 m / L - 1 (level 0 = -1, level 8 = 0, level 16 = +1).

build_table() computes the table five independent ways and requires them to agree bit for bit:
    closed   stochastic/exact_inference_cnn.run_closed      (integer multiset closed form)
    bit      stochastic/exact_inference_cnn.run_bit         (literal clocks, de Bruijn sequence, all 16 rotations)
    numpy    completed_cpsnn_lenet5/reference                (the standalone reference the board goldens came from,
                                                              fed raw pixels, so its input quantiser is covered too)
    float    models/gate_layer.GateLinear in hard mode       (the analytic model the network was trained with)
    ternary  experiments/verify_ternary_equivalence          (8 (f01+f00) + (f11-f01) a + (f10-f00) b)
"""
import os
import sys
import numpy as np
import torch
from models.gate_layer import GATE_NAMES, GateLinear, function_label
from stochastic.gate_streams import TT
from stochastic.exact_inference import lfsr_states, make_sequence
from stochastic.exact_inference_cnn import run_closed, run_bit

L = 16
LEVELS = torch.arange(L + 1)
X_OF_M = 2 * LEVELS.double() / L - 1                  # bipolar value a level encodes
XNEG, XPOS = X_OF_M.clamp(max=0), X_OF_M.clamp(min=0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def debruijn_sequence(start=1):
    """The deployed 4-bit de Bruijn state sequence (LFSR x^4+x+1 plus NOR zero insertion), reset value 1."""
    return lfsr_states(16, torch.tensor([start]), 0, debruijn=True)[:, 0]


def debruijn_states(n):
    """(n,) states of a k-bit de Bruijn shift register, n = 2^k: every value 0..n-1 once per period.  n = 16 is the
    deployed sequence; other lengths come from the FKM construction.  With the shared source any full-period order
    gives the same counts, so the order only matters to the clock-by-clock check."""
    if n == 16:
        return debruijn_sequence()
    k = n.bit_length() - 1
    assert n == 1 << k and k >= 1, "de Bruijn register lengths are powers of two"
    a, bits = [0] * (k + 1), []

    def fkm(t, p):
        if t > k:
            if k % p == 0:
                bits.extend(a[1:p + 1])
            return
        a[t] = a[t - p]
        fkm(t + 1, p)
        for j in range(a[t - p] + 1, 2):
            a[t] = j
            fkm(t + 1, t)

    fkm(1, 1)
    return torch.tensor([sum(bits[(t + i) % n] << (k - 1 - i) for i in range(k)) for t in range(n)])


def _single_synapse_cfg():
    """One fc layer, 16 neurons, fan-in 1: neuron k is a single synapse with gate k."""
    return {"L": L, "layers": [{"name": "OUT", "gates": torch.arange(16).view(16, 1), "n_in": 1, "n_out": 16,
                                "conv": False}]}


def table_closed():
    rec, _ = run_closed(_single_synapse_cfg(), LEVELS.view(L + 1, 1))
    return rec["OUT"]["count"].t().contiguous()                                   # (16, 17)


def table_bit(seq):
    rec, _ = run_bit(_single_synapse_cfg(), LEVELS.view(L + 1, 1), [seq.view(L, 1).expand(L, L + 1).contiguous()])
    return rec["OUT"]["count"].t().contiguous()


def pixel_for_level(m):
    """A raw uint8 pixel the deployed input quantiser (#{k : 255 (2k+1) < 32 p}) maps to level m."""
    return min(255, (255 * (2 * m + 1)) // 32)


def table_numpy_reference():
    sys.path.insert(0, os.path.join(ROOT, "completed_cpsnn_lenet5", "reference"))
    import cpsnn_lenet5_ref as ref
    sys.path.pop(0)
    seq = debruijn_sequence().numpy()
    net = {"L": L, "seq": seq, "tt": TT.numpy().astype(np.uint8),
           "layers": [{"name": "OUT", "type": "fc", "gates": np.arange(16, dtype=np.uint8).reshape(16, 1),
                       "neuron": "readout"}]}
    pix = np.array([pixel_for_level(m) for m in range(L + 1)], dtype=np.uint8).reshape(L + 1, 1, 1)
    out = ref.infer(net, pix)
    assert out["m0"].reshape(-1).tolist() == list(range(L + 1)), "pixel -> level mapping"
    return torch.from_numpy(out["OUT_count"].astype(np.int64)).t().contiguous()


def table_float():
    g = GateLinear(1, 16)
    with torch.no_grad():
        g.logits.zero_()
        g.logits[torch.arange(16), 0, torch.arange(16)] = 1.0
    g.hard = True
    with torch.no_grad():
        u = g(X_OF_M.float().view(L + 1, 1))                                      # (17, 16) bipolar
    c = (u.double() + 1) * L / 2
    assert (c - c.round()).abs().max() < 1e-9
    return c.round().long().t().contiguous()


def table_ternary():
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from verify_ternary_equivalence import contrib_table
    sys.path.pop(0)
    return torch.from_numpy(contrib_table(TT.numpy().astype(np.int64)))


def build_table(verbose=False):
    """Returns (count (16, 17) int64, report dict).  Raises if any implementation disagrees."""
    ref = table_closed()
    checks = {"closed_form": 0}
    for st in range(L):                                                           # all 16 rotations of the sequence
        checks[f"bit_debruijn_start{st}"] = int((table_bit(debruijn_sequence(st)) != ref).sum())
    g = torch.Generator().manual_seed(0)
    for kind in ("counter", "perm"):
        seq, _ = make_sequence(kind, L, 1, g)
        checks[f"bit_{kind}"] = int((table_bit(seq[:, 0]) != ref).sum())
    checks["numpy_reference"] = int((table_numpy_reference() != ref).sum())
    checks["float_analytic_hard"] = int((table_float() != ref).sum())
    checks["ternary_closed_form"] = int((table_ternary() != ref).sum())
    bad = {k: v for k, v in checks.items() if v}
    assert not bad, f"gate table disagrees between implementations: {bad}"
    if verbose:
        print("gate table: " + ", ".join(f"{k}={v}" for k, v in checks.items()))
    return ref, checks


COUNT = None
PHI = None           # (16, 17) float64 bipolar response
ABC = None           # (16, 3) float64: the gates' coefficients on BASIS: alpha (on min(x,0)), beta (on max(x,0)), c
BASIS = None         # (17, 3) float64: per-level features ABC multiplies, [min(x,0), max(x,0), 1] unless use_table()


def _init():
    global COUNT, PHI, ABC, BASIS
    if COUNT is not None:
        return
    # the closed form is the cheapest of the five; build_table() (run by the analysis script) checks it against the rest
    COUNT = table_closed()
    PHI = 2 * COUNT.double() / L - 1
    basis = torch.stack([XNEG, XPOS, torch.ones(L + 1, dtype=torch.float64)], 1)  # (17, 3)
    sol = torch.linalg.lstsq(basis, PHI.t()).solution.t()                         # (16, 3)
    ABC = sol.round()
    assert torch.allclose(basis @ ABC.t(), PHI.t(), atol=1e-12), "gate is not c + alpha x- + beta x+"
    BASIS = basis


def phi():
    _init()
    return PHI


def abc():
    _init()
    return ABC


def basis():
    """(17, 3) level features the rows of abc() multiply; the last column is 1."""
    _init()
    return BASIS


def use_table(count, basis_, coef):
    """Make another random-source arrangement's (16, 17) counts the gate table (conversion/lenet_streams.py), given
    as coef (16, 3) on a level basis (17, 3) whose last column is 1.  phi / abc / basis follow until reset_table()."""
    global COUNT, PHI, ABC, BASIS
    _init()
    PHI = 2 * count.double() / L - 1
    BASIS, ABC = basis_.double(), coef.double()
    assert BASIS.shape == (L + 1, 3) and torch.equal(BASIS[:, 2], torch.ones(L + 1, dtype=torch.float64))
    assert torch.allclose(BASIS @ ABC.t(), PHI.t(), atol=1e-9), "coef on basis does not reproduce the table"
    COUNT = count


def reset_table():
    """Back to the deployed shared-source table."""
    global COUNT
    COUNT = None
    _init()


ALLOWED = None       # gate ids the mapping may choose (set_gate_set); None = all 16


def set_gate_set(ids):
    """Restrict every later gate choice (weight_mapping.assign, the layer reconstruction's moves) to the gate ids given;
    None restores all 16.  A gate's constant folds into the thresholds, so a set is characterised by its (alpha, beta)
    pairs: 9 classes cover every function the 16 gates have."""
    global ALLOWED
    ALLOWED = None if ids is None else torch.zeros(16, dtype=torch.bool).index_fill_(0, torch.tensor(list(ids)), True)


def allowed_mask():
    return torch.ones(16, dtype=torch.bool) if ALLOWED is None else ALLOWED


def set_levels(n):
    """Stream length L = n of the layer being converted (n even, so R = [s < L/2] is exact): levels 0..n, and the
    shared-source table of that length.  The gates' coefficients on the bipolar basis [min(x,0), max(x,0), 1] do not
    depend on L, only the levels do.  set_levels(16) is the deployed network."""
    global L, LEVELS, X_OF_M, XNEG, XPOS, COUNT
    assert n >= 2 and n % 2 == 0, "the shared source needs an even stream length"
    abc0 = abc().clone()
    L, LEVELS = n, torch.arange(n + 1)
    X_OF_M = 2 * LEVELS.double() / L - 1
    XNEG, XPOS = X_OF_M.clamp(max=0), X_OF_M.clamp(min=0)
    COUNT = None
    _init()
    assert torch.equal(ABC, abc0), "gate coefficients changed with the stream length"


def functional_classes(table):
    """Groups of gates with identical rows."""
    groups = {}
    for k in range(table.shape[0]):
        groups.setdefault(tuple(table[k].tolist()), []).append(k)
    return list(groups.values())


def describe():
    """Per-gate summary rows used by the analysis script and the design note."""
    _init()
    rows = []
    for k, nm in enumerate(GATE_NAMES):
        a, b, c = (int(v) for v in ABC[k])
        rows.append({"id": k, "name": nm, "truth_table_f00_f01_f10_f11": [int(v) for v in TT[k]],
                     "count_m0_to_m16": COUNT[k].tolist(), "alpha_xneg": a, "beta_xpos": b, "const": c,
                     "function": function_label("shr", nm, 0.5)})
    return rows
