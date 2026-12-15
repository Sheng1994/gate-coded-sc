"""Stream-length curve of Baseline B under the faithful two-RNG architecture, iid and lds, same images
and same protocol as experiments/stream_length_gates.py so the curves are directly comparable."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, torch
from models.baseline import build_model
from stochastic.frasser_streams import correlation_mlp_frasser
from experiments.common import mnist_loaders, save_json

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="results/mnist_B_h256_s0.pt"); p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--lengths", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024])
p.add_argument("--rngs", nargs="+", default=["iid", "lds"])
p.add_argument("--n", type=int, default=2000); p.add_argument("--batch", type=int, default=25)
p.add_argument("--data", default="./data"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--no_rescale", action="store_true", help="skip the per-neuron full-scale weight mapping")
a = p.parse_args()
model = build_model("B", hidden=tuple(a.hidden)); model.load_state_dict(torch.load(a.ckpt, map_location="cpu")); model.eval()
_, te = mnist_loaders(a.data, 250)
xs, ys = [], []
for x, y in te:
    xs.append(x); ys.append(y)
    if sum(len(t) for t in ys) >= a.n:
        break
X, Y = torch.cat(xs)[:a.n], torch.cat(ys)[:a.n]
with torch.no_grad():
    la = torch.cat([model(X[i:i + 250]) for i in range(0, a.n, 250)])
res = {"ckpt": a.ckpt, "n": a.n, "analytic_acc": (la.argmax(1) == Y).float().mean().item(), "curves": {}}
print(f"analytic acc on {a.n}: {res['analytic_acc']:.4f}")
g = torch.Generator().manual_seed(a.seed)
for rng in a.rngs:
    res["curves"][rng] = {}
    for L in a.lengths:
        lb = torch.cat([correlation_mlp_frasser(model, X[i:i + a.batch], L, rng, g, rescale=not a.no_rescale) for i in range(0, a.n, a.batch)])
        acc = (lb.argmax(1) == Y).float().mean().item(); agree = (lb.argmax(1) == la.argmax(1)).float().mean().item()
        res["curves"][rng][L] = {"acc": acc, "agree": agree}
        print(f"rng={rng}  L={L:5d}  acc={acc:.4f}  agree-with-analytic={agree:.4f}", flush=True)
res["rescale"] = not a.no_rescale
save_json(res, a.ckpt.replace(".pt", "_frasser_streams" + ("_norescale" if a.no_rescale else "") + ".json"))
