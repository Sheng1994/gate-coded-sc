"""Exact level-domain form of the shared-source de Bruijn gate networks, checked against the golden counts.

With every stream of a layer reading the same full-period state s(t) (t = 0..15, each state once),
X = [s < m] and R = [s < 8], the four (X, R) cases occur a = min(m,8), b = max(m-8,0), 8-a and 8-b times.
So one synapse's 16-clock count is
    g(m) = f11*a + f10*b + f01*(8-a) + f00*(8-b) = 8*(f01+f00) + (f11-f01)*a + (f10-f00)*b,
a constant plus a ternary (-1/0/+1) combination of a and b.  Every layer count is therefore an exact
ternary sum.  This script recomputes all five LeNet-5 counts and both MLP counts that way from the stored
golden levels and compares them to the stored golden counts.

    .venv/bin/python experiments/verify_ternary_equivalence.py [--n 10000]     # numpy only, about 30 s
"""
import argparse
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLP, LENET = os.path.join(ROOT, "completed_cpsnn_mlp"), os.path.join(ROOT, "completed_cpsnn_lenet5")


def contrib_table(tt):
    """(16 gates, 17 levels): the count one synapse adds over the 16 clocks."""
    m = np.arange(17)
    a, b = np.minimum(m, 8), np.maximum(m - 8, 0)
    tt = tt.astype(np.int64)
    return tt[:, 3, None] * a + tt[:, 2, None] * b + tt[:, 1, None] * (8 - a) + tt[:, 0, None] * (8 - b)


def fc(levels, gates, T):
    return T[gates[None], levels[:, None, :]].sum(-1)


def import_ref(pkg, module):
    sys.path.insert(0, os.path.join(pkg, "reference"))
    mod = __import__(module)
    sys.path.pop(0)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=500)
    n, bs = p.parse_args().n, p.parse_args().batch
    total = 0

    M = import_ref(MLP, "cpsnn_mlp_ref")
    net = M.load_model()
    T = contrib_table(net["tt"])
    print("gate  alpha(a)  beta(b)  const")
    for k in range(16):
        f00, f01, f10, f11 = (int(v) for v in net["tt"][k])
        print(f"{k:4d}  {f11 - f01:+8d}  {f10 - f00:+7d}  {8 * (f01 + f00):5d}")
    g = np.load(os.path.join(MLP, "data", "golden_bitlevel_L16.npz"))
    for lname, lv, gi, cname in (("MLP layer0", "m0", 0, "c0"), ("MLP layer1", "m1", 1, "c1")):
        bad = sum(int((fc(g[lv][i:i + bs].astype(np.int64), net["gates"][gi], T) != g[cname][i:i + bs]).sum())
                  for i in range(0, n, bs))
        total += bad
        print(f"{lname:12s} counts {n * net['gates'][gi].shape[0]:>11,d}  mismatches {bad}")

    Lr = import_ref(LENET, "cpsnn_lenet5_ref")
    ln = Lr.load_model()
    T = contrib_table(ln["tt"])
    G = np.load(os.path.join(LENET, "data", "golden_all_L16.npz"))
    source = {"C1": None, "C3": "C1_level", "C5": "C3_level", "F6": "C5_level", "OUT": "F6_level"}
    for e in ln["layers"]:
        name, bad, cnt = e["name"], 0, 0
        for i in range(0, n, bs):
            if name == "C1":
                x = G["m0"][i:i + bs, None].astype(np.int64)
            else:
                x = G[source[name]][i:i + bs].astype(np.int64)
                if name in ("C3", "C5"):
                    x = Lr.pool2(x)                      # 2x2 OR on bits == max on levels
            B = x.shape[0]
            if e["type"] == "conv":
                cols, Ho, Wo = Lr.cols(x, e["kernel"], e["padding_level0"])
                c = T[e["gates"][None, :, :, None], cols[:, None]].sum(2).reshape(B, e["n_out"], Ho, Wo)
            else:
                c = fc(x.reshape(B, -1), e["gates"], T)
            bad += int((c != G[f"{name}_count"][i:i + bs]).sum())
            cnt += c.size
        total += bad
        print(f"LeNet {name:6s} counts {cnt:>11,d}  mismatches {bad}")
    print(f"TOTAL MISMATCHES: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
