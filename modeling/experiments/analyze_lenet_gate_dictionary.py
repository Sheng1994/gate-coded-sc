"""The 16 x 17 gate response table of the current CPC arithmetic, checked against every existing implementation.

    .venv/bin/python experiments/analyze_lenet_gate_dictionary.py [--ckpt gate_lenet5.pt ...]
Prints the table (APC count per synapse over 16 clocks, and bipolar phi), each gate's function, the functionally
equivalent gates, the rank of the function space, and the gate histogram of any hard gate LeNet-5 checkpoints given
(default: the trained-from-scratch gate LeNet-5).  Writes results/lenet_conversion/gate_dictionary.json.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, json
import torch
from models.gate_layer import GATE_NAMES
from conversion import gate_dictionary as gd

p = argparse.ArgumentParser()
p.add_argument("--ckpt", nargs="*", default=["results/lenet5/mnist_Gshr_lenet5_s0_hft3_is0.3_lr0.02.pt"])
p.add_argument("--out", default="results/lenet_conversion/gate_dictionary.json")
a = p.parse_args()

count, checks = gd.build_table(verbose=True)
phi = gd.phi()
rows = gd.describe()
print("\nAPC count of one synapse over 16 clocks, input level m = 0..16   (bipolar phi = count/8 - 1)")
print(f"{'id':>2} {'gate':6s} " + " ".join(f"{m:>2d}" for m in range(17)) + "   alpha beta  c   function of x")
for r in rows:
    print(f"{r['id']:2d} {r['name']:6s} " + " ".join(f"{v:2d}" for v in r["count_m0_to_m16"])
          + f"   {r['alpha_xneg']:+5d} {r['beta_xpos']:+4d} {r['const']:+2d}   {r['function']}")
classes = gd.functional_classes(count)
equiv = [[GATE_NAMES[k] for k in c] for c in classes if len(c) > 1]
rank_phi = int(torch.linalg.matrix_rank(phi))
rank_count = int(torch.linalg.matrix_rank(count.double()))
rank_slope = int(torch.linalg.matrix_rank(phi - phi.mean(1, keepdim=True)))
print(f"\nunique gate functions: {len(classes)} of 16;  functionally equivalent: {equiv}")
print(f"function-space rank: phi {rank_phi}, count {rank_count}, after removing each gate's constant {rank_slope}")
print("every gate is  phi_k(x) = c_k + alpha_k * min(x, 0) + beta_k * max(x, 0),  alpha, beta, c in {-1, 0, +1};")
pairs = collections.Counter((r["alpha_xneg"], r["beta_xpos"]) for r in rows)
print(f"(alpha, beta) pairs reachable: {len(pairs)} of 9 -> {sorted(pairs)}")

hists = {}
for path in a.ckpt:
    sd = torch.load(path, map_location="cpu")
    use = collections.Counter()
    for k, v in sd.items():
        if k.endswith("logits"):
            use.update(v.argmax(-1).flatten().tolist())
    n = sum(use.values())
    hists[path] = {GATE_NAMES[k]: use[k] / n for k in range(16)}
    print(f"\ngate histogram of {path} ({n} synapses):")
    print("  " + "  ".join(f"{GATE_NAMES[k]} {100 * use[k] / n:.1f}%" for k in range(16)))

os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"L": gd.L, "level_value": "x(m) = 2 m / 16 - 1", "count_table": count.tolist(), "phi_table": phi.tolist(),
           "gates": rows, "implementation_checks_mismatches": checks, "unique_functions": len(classes),
           "equivalent_gates": equiv, "rank_phi": rank_phi, "rank_count": rank_count,
           "rank_without_constant": rank_slope, "alpha_beta_pairs": [list(k) for k in sorted(pairs)],
           "gate_histograms": hists}, open(a.out, "w"), indent=1)
print(f"\nwritten {a.out}")
