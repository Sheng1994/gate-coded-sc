"""Markdown table of gate VGG16 runs (training logs written by train_gate_vgg16_cifar.py), validation split only.

    ../.venv/bin/python experiments/summarize_vgg16_probes.py [results/vgg16/probes] [--base pA0_base_s0]

Columns: soft = soft accuracy at the last annealing epoch; hard = hard gates with the BN statistics as trained,
hard_bn = after re-estimating BN under the hard gates, q = the same on the 17-level activations (all at the last
epoch); best = epoch with the best q and its q; deploy = exact integer closed form of that checkpoint;
deploy_bnq = the same with BN re-estimated on the 17-level network (from eval_<tag>_best_val.json, if present).
"""
import sys, os, json, glob

args = [x for x in sys.argv[1:] if not x.startswith("--")]
root = args[0] if args else "results/vgg16/probes"
base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "pA0_base_s0"
IGNORE = {"tag", "seed", "out", "device", "data"}
logs = {}
for f in sorted(glob.glob(os.path.join(root, "*.json"))):
    if os.path.basename(f).startswith("eval_"):
        continue
    d = json.load(open(f))
    if "epochs" in d and d["epochs"] and "best" in d:
        logs[os.path.basename(f)[:-5]] = d
b_args = logs[base]["args"] if base in logs else {}
print("| run | change vs base | soft | hard | hard_bn | q | best ep: q | deploy | deploy_bnq |")
print("|---|---|---|---|---|---|---|---|---|")
for tag, d in logs.items():
    A = d["args"]
    diff = ", ".join(f"{k}={v}" for k, v in A.items() if k not in IGNORE and b_args.get(k) != v) or "-"
    if A["seed"] != b_args.get("seed", A["seed"]):
        diff = (diff + f", seed={A['seed']}") if diff != "-" else f"seed={A['seed']}"
    n_anneal = max(A["epochs"] - A["hard_ft"], 1)
    E, last = d["epochs"], d["epochs"][-1]
    soft = E[min(n_anneal, len(E)) - 1]["val_acc_soft"]
    ev = os.path.join(root, f"eval_{tag}_best_val.json")
    bnq = f"{json.load(open(ev))['deploy_bnq']:.4f}" if os.path.exists(ev) else ""
    print(f"| {tag} | {diff} | {soft:.4f} | {last['val_acc_hard']:.4f} | {last['val_acc_hard_bn']:.4f} | {last['val_acc_hard_bn_q']:.4f}"
          f" | {d['best']['epoch']}: {d['best']['acc']:.4f} | {d['best'].get('val_acc_deploy', float('nan')):.4f} | {bnq} |")
