"""Bit-level exact inference verification of a TRAINED shared-source gate network, plus export of the
deployed configuration and golden vectors (for an RTL testbench).

Checks, for each stream length L:
  closed   integer closed-form model on the whole test set, full-period sequence and plain LFSR
  lds      the original float simulator: predictions must equal the integer model's exactly
  fact     fast matmul simulator on explicit integer sequences: every count of every layer must match
  bit      literal gate-by-gate, clock-by-clock simulation on a subset: every count must match
Every mismatch counter printed below is expected to be 0.

    .venv/bin/python experiments/verify_exact_inference.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time
import numpy as np
import torch
from models.gate_layer import GateMLP, GATE_NAMES
from models.correlation_synapse import GATE_TT
from stochastic.gate_streams import gate_mlp_stochastic
from stochastic.exact_inference import export_config, quantize, run, make_sequence
from experiments.common import mnist_loaders

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="results/gates/mnist_Gshr_h256_s0_hft3_is0.3_lr0.02.pt")
p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--lengths", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024])
p.add_argument("--n_fact", type=int, default=2000)
p.add_argument("--n_bit", type=int, default=100)
p.add_argument("--bit_lengths", type=int, nargs="+", default=[16, 64, 256])
p.add_argument("--export_lengths", type=int, nargs="+", default=[16, 64])
p.add_argument("--n_golden", type=int, default=100)
p.add_argument("--out", default="results/gates/exact")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

model = GateMLP(hidden=tuple(a.hidden), source="shr")
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model.eval(); model.set_hard(True)
_, te = mnist_loaders("./data", 1000)
X = torch.cat([x for x, _ in te]).flatten(1)
Y = torch.cat([y for _, y in te])
N = X.shape[0]
with torch.no_grad():
    analytic = torch.cat([model(X[i:i + 1000]) for i in range(0, N, 1000)]).argmax(1)
acc_an = (analytic == Y).float().mean().item()
print(f"checkpoint {a.ckpt}\nfloat analytic (hard gates) accuracy on {N}: {acc_an:.4f}\n")
g = torch.Generator().manual_seed(a.seed)
tag = os.path.basename(a.ckpt).replace(".pt", "")


def batched(cfg, m0, impl, seqs=None, s0s=None, bs=250):
    outs = []
    for b0 in range(0, m0.shape[0], bs):
        sl = slice(b0, b0 + bs)
        outs.append(run(cfg, m0[sl], impl,
                        seqs=None if seqs is None else [s[:, sl] for s in seqs],
                        s0s=None if s0s is None else [s[sl] for s in s0s]))
    cat = lambda k: [torch.cat([o[k][l] for o in outs]) for l in range(len(outs[0][k]))]
    return cat(0), cat(1), torch.cat([o[2] for o in outs])


def mismatches(A, B):
    return sum(int((x != y).sum()) for x, y in zip(A, B))


def export(cfg, L, m0, full, lfsr, s0s):
    d = os.path.join(a.out, f"{tag}_L{L}")
    base, v = d, 2
    while os.path.exists(d):                       # never overwrite an earlier export
        d, v = f"{base}_v{v}", v + 1
    os.makedirs(d)
    n = a.n_golden
    meta = {"checkpoint": a.ckpt, "L": L, "n_bits": L.bit_length() - 1, "source": "shared, R(t) = [s(t) < L/2]",
            "gate_ids": {i: {"name": nm, "truth_table_f00_f01_f10_f11": GATE_TT[nm]} for i, nm in enumerate(GATE_NAMES)},
            "rules": {"B2S": "X_i(t) = [s(t) < m_i], m_i in 0..L",
                      "synapse": "z_ij(t) = TT[gate_ij][2*X_i(t) + R(t)]",
                      "APC": "c_j = sum over the L clocks and the fan-in of z_ij(t)",
                      "hidden neuron": "m_j = #{k: c_j >= T_jk} if dir=+1, #{k: c_j <= T_jk} if dir=-1",
                      "readout": "prediction = argmax_j c_j, first index on ties",
                      "input quantiser": "m0 = #{k : (k + 0.5)/L < (1 + x)/2}, x = normalised pixel in [-1, 1]",
                      "full-period sequence": "any order of all states 0..L-1 gives the same counts",
                      "plain LFSR": "states 1..L-1 plus the start state s0 again; golden s0 per layer and image in golden.npz"},
            "layers": [{"kind": e["kind"], "n_in": e["n_in"], "n_out": e["n_out"]} for e in cfg["layers"]],
            "accuracy_full_period_10k": full["acc"], "accuracy_lfsr_10k": lfsr["acc"], "float_analytic_10k": acc_an}
    json.dump(meta, open(os.path.join(d, "config.json"), "w"), indent=1)
    arrays = {"label": Y[:n].numpy().astype(np.int8), "m0": m0[:n].numpy().astype(np.uint16),
              "pred_full": full["pred"][:n].numpy().astype(np.int8), "pred_lfsr": lfsr["pred"][:n].numpy().astype(np.int8)}
    for li, e in enumerate(cfg["layers"]):
        with open(os.path.join(d, f"layer{li}_gates.hex"), "w") as f:             # one line per output neuron
            for row in e["gates"].tolist():
                f.write("".join(f"{v:x}" for v in row) + "\n")
        if e["kind"] == "hidden":
            with open(os.path.join(d, f"layer{li}_thresholds.csv"), "w") as f:
                f.write("neuron,dir," + ",".join(f"T{k}" for k in range(1, L + 1)) + "\n")
                for j in range(e["n_out"]):
                    f.write(f"{j},{int(e['dir'][j])}," + ",".join(map(str, e["thr"][j].tolist())) + "\n")
        arrays[f"count_full_layer{li}"] = full["counts"][li][:n].numpy().astype(np.int32)
        arrays[f"count_lfsr_layer{li}"] = lfsr["counts"][li][:n].numpy().astype(np.int32)
        arrays[f"lfsr_s0_layer{li}"] = s0s[li][:n].numpy().astype(np.int32)
    for li, lv in enumerate(full["levels"][1:], start=1):
        arrays[f"level_full_layer{li}"] = lv[:n].numpy().astype(np.int16)
    np.savez_compressed(os.path.join(d, "golden.npz"), **arrays)
    return d


summary = []
for L in a.lengths:
    t0 = time.time()
    cfg = export_config(model, L)
    m0 = quantize((1 + X) / 2, L)
    cf, lf, pf = batched(cfg, m0, "closed")
    s0s = [torch.randint(1, L, (N,), generator=g) for _ in cfg["layers"]]
    cl, ll, pl = batched(cfg, m0, "closed", s0s=s0s)
    row = {"L": L, "acc_full": (pf == Y).float().mean().item(), "acc_lfsr": (pl == Y).float().mean().item(),
           "agree_full_vs_analytic": (pf == analytic).float().mean().item()}
    # the original float simulator (random permutations) must give exactly the integer model's predictions
    nf = a.n_fact
    with torch.no_grad():
        plds = torch.cat([gate_mlp_stochastic(model, X[i:min(i + 250, nf)], L, "lds", g).argmax(1) for i in range(0, nf, 250)])
    row["mism_pred_lds"] = int((plds != pf[:nf]).sum())
    # fast simulator on explicit integer sequences: every count, every layer
    for kind in ["counter", "lfsr"]:
        seqs, s0 = zip(*[make_sequence(kind, L, nf, g) for _ in cfg["layers"]])
        fc = batched(cfg, m0[:nf], "factorized", seqs=list(seqs))
        ref = [c[:nf] for c in cf] if kind == "counter" else batched(cfg, m0[:nf], "closed", s0s=list(s0))[0]
        row[f"mism_count_fact_{kind}"] = mismatches(fc[0], ref)
    # literal gate-by-gate simulation on a subset
    if L in a.bit_lengths:
        nb = a.n_bit
        for kind in ["counter", "perm", "debruijn", "lfsr"]:
            seqs, s0 = zip(*[make_sequence(kind, L, nb, g) for _ in cfg["layers"]])
            bt = run(cfg, m0[:nb], "bit", seqs=list(seqs))
            ref = [c[:nb] for c in cf] if kind != "lfsr" else run(cfg, m0[:nb], "closed", s0s=list(s0))[0]
            row[f"mism_count_bit_{kind}"] = mismatches(bt[0], ref)
    if L in a.export_lengths:
        row["export"] = export(cfg, L, m0, {"acc": row["acc_full"], "pred": pf, "counts": cf, "levels": lf},
                               {"acc": row["acc_lfsr"], "pred": pl, "counts": cl}, s0s)
    row["seconds"] = round(time.time() - t0, 1)
    summary.append(row)
    mm = {k: v for k, v in row.items() if k.startswith("mism")}
    print(f"L={L:5d}  acc full-period={row['acc_full']:.4f}  acc LFSR={row['acc_lfsr']:.4f}  "
          f"agree-with-analytic={row['agree_full_vs_analytic']:.4f}  mismatches={mm}  [{row['seconds']}s]", flush=True)

os.makedirs(a.out, exist_ok=True)
json.dump({"checkpoint": a.ckpt, "float_analytic_acc": acc_an, "rows": summary},
          open(os.path.join(a.out, f"{tag}_verification.json"), "w"), indent=1)
total = sum(v for r in summary for k, v in r.items() if k.startswith("mism"))
print(f"\nTOTAL MISMATCHES ACROSS ALL CHECKS: {total}")
