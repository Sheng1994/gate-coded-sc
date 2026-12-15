"""Score a gate VGG16 checkpoint on the validation split (default) or, once, on the test set.

    ../.venv/bin/python experiments/eval_gate_vgg16.py --ckpt results/vgg16/<tag>_best.pt [--split test] [--stats]

Prints: hard (BN as stored) / hard_bn (BN re-estimated under the hard gates) / hard_bn_q (the same on the deployed
17-level activations) / deploy (exact integer closed form of the exported network).  --recal_q also re-estimates BN
on the 17-level network before folding thresholds.  --stats adds per-layer statistics of the BN output under the hard
gates: tanh saturation and how the 17 levels are used.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, torch
from models.gate_vgg import GateVGG
from experiments.common import get_device, cifar_split_loaders, cifar_test_loader, evaluate, recalibrate_bn
from stochastic.deploy_eval_vgg import deploy_accuracy

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--split", choices=["val", "test"], default="val")
p.add_argument("--bn_batches", type=int, default=40); p.add_argument("--no_recal", action="store_true",
               help="the checkpoint already holds re-estimated BN (a <tag>_best.pt)")
p.add_argument("--recal_q", action="store_true"); p.add_argument("--stats", action="store_true")
p.add_argument("--data", default="../../python_scnn/data"); p.add_argument("--device", default=None)
p.add_argument("--out", default="./results/vgg16")
a = p.parse_args()

dev = get_device(a.device)
D = cifar_split_loaders(a.data, 128)
ev = cifar_test_loader(a.data) if a.split == "test" else D["val"]
model = GateVGG().to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))
model.eval(); model.set_hard(True)
res = {"ckpt": a.ckpt, "split": a.split, "images": len(ev.dataset)}
res["hard"] = evaluate(model, ev, dev)[1]
if not a.no_recal:
    recalibrate_bn(model, D["bn"], dev, a.bn_batches)
res["hard_bn"] = evaluate(model, ev, dev)[1]
model.act_q = True
res["hard_bn_q"] = evaluate(model, ev, dev)[1]
model.act_q = False
res["deploy"] = deploy_accuracy(model, ev, dev)[0]

if a.stats:
    rows, hooks = [], []
    def hook(mod, inp, out):
        z = out.detach()
        t = torch.tanh(z)
        lev = torch.ceil((1 + t) / 2 * 16 - 0.5).clamp(0, 16)
        rows.append({"std_bn_out": z.std().item(), "frac_sat_0.95": (t.abs() > 0.95).float().mean().item(),
                     "hist": torch.bincount(lev.flatten().long(), minlength=17).float().cpu()})
    for bn in model.bns:
        hooks.append(bn.register_forward_hook(hook))
    with torch.no_grad():
        for i, (x, _) in enumerate(D["val"]):
            if i == 2:
                break
            model(x.to(dev))
    for h in hooks:
        h.remove()
    nl = len(model.bns)
    stats = []
    for l in range(nl):
        rs = rows[l::nl]
        hist = sum(r["hist"] for r in rs); hist = hist / hist.sum()
        stats.append({"layer": l, "std_bn_out": sum(r["std_bn_out"] for r in rs) / len(rs),
                      "frac_sat_0.95": sum(r["frac_sat_0.95"] for r in rs) / len(rs),
                      "frac_level_0_or_16": (hist[0] + hist[16]).item(), "level_hist": [round(v, 4) for v in hist.tolist()]})
        s = stats[-1]
        print(f"conv{l:2d}  BN-out std {s['std_bn_out']:.2f}  |tanh|>0.95 {s['frac_sat_0.95']:.3f}  level 0 or 16 {s['frac_level_0_or_16']:.3f}"
              f"  levels 0..16: " + " ".join(f"{v*100:.0f}" for v in hist.tolist()))
    res["stats"] = stats

if a.recal_q:
    model.act_q = True
    recalibrate_bn(model, D["bn"], dev, a.bn_batches)
    res["hard_bnq_q"] = evaluate(model, ev, dev)[1]
    model.act_q = False
    res["deploy_bnq"] = deploy_accuracy(model, ev, dev)[0]

print(" ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float)))
out = os.path.join(a.out, f"eval_{os.path.basename(a.ckpt)[:-3]}_{a.split}.json")
json.dump(res, open(out, "w"), indent=1)
print("saved", out)
