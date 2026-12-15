"""Mode B for a trained gate network: hardened gates, real bitstreams, rng in {iid, lds}.

    .venv/bin/python experiments/stream_length_gates.py --ckpt results/gates/mnist_Gshr_h256_s0.pt --source shr
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, torch
from models.gate_layer import GateMLP
from stochastic.gate_streams import gate_mlp_stochastic
from experiments.common import mnist_loaders, save_json

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--source", default="shr")
p.add_argument("--pr", type=float, default=0.5); p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--norm", default="bn")
p.add_argument("--lengths", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024])
p.add_argument("--rngs", nargs="+", default=["iid", "lds"])
p.add_argument("--n", type=int, default=2000); p.add_argument("--batch", type=int, default=250)
p.add_argument("--fashion", action="store_true"); p.add_argument("--synthetic", action="store_true")
p.add_argument("--data", default="./data"); p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

model = GateMLP(hidden=tuple(args.hidden), source=args.source, pr=args.pr, norm=args.norm)
model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
model.eval(); model.set_hard(True)
_, te = mnist_loaders(args.data, args.batch, args.fashion, args.synthetic)
xs, ys = [], []
for x, y in te:
    xs.append(x); ys.append(y)
    if sum(len(t) for t in ys) >= args.n:
        break
X, Y = torch.cat(xs)[:args.n], torch.cat(ys)[:args.n]
with torch.no_grad():
    la = torch.cat([model(X[i:i + args.batch]) for i in range(0, args.n, args.batch)])
res = {"ckpt": args.ckpt, "n": args.n, "analytic_hard_acc": (la.argmax(1) == Y).float().mean().item(), "curves": {}}
print(f"analytic (hard gates) acc on {args.n}: {res['analytic_hard_acc']:.4f}")
g = torch.Generator().manual_seed(args.seed)
for rng in args.rngs:
    res["curves"][rng] = {}
    for L in args.lengths:
        lb = torch.cat([gate_mlp_stochastic(model, X[i:i + args.batch], L, rng, g) for i in range(0, args.n, args.batch)])
        acc = (lb.argmax(1) == Y).float().mean().item()
        agree = (lb.argmax(1) == la.argmax(1)).float().mean().item()
        res["curves"][rng][L] = {"acc": acc, "agree": agree}
        print(f"rng={rng}  L={L:5d}  acc={acc:.4f}  agree-with-analytic={agree:.4f}")
save_json(res, args.ckpt.replace(".pt", "_streams.json"))
