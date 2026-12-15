"""Stage 6 / Ablation 5+8: evaluate a trained CorrelationMLP with real finite bitstreams (Mode B)
for L in {16,...,1024} and compare with the analytical forward (Mode A).

    .venv/bin/python experiments/stream_length.py --ckpt results/mnist_D_h256_s0.pt --model D --n 500
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, torch
from models.baseline import build_model
from models.correlation_linear import CorrelationLinear
from models.baseline import SCActivation
from stochastic.correlation import layer_apc_stochastic
from experiments.common import mnist_loaders, save_json

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--model", default="D")
p.add_argument("--c_fixed", type=float, default=None)
p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--lengths", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024])
p.add_argument("--n", type=int, default=500, help="number of test images")
p.add_argument("--batch", type=int, default=25)
p.add_argument("--synthetic", action="store_true"); p.add_argument("--fashion", action="store_true")
p.add_argument("--data", default="./data"); p.add_argument("--out", default="./results")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

model = build_model(args.model, hidden=tuple(args.hidden),
                    **({"c_fixed": args.c_fixed} if args.c_fixed is not None else {}))
model.load_state_dict(torch.load(args.ckpt, map_location="cpu")); model.eval()
_, te = mnist_loaders(args.data, args.batch, args.fashion, args.synthetic)
g = torch.Generator().manual_seed(args.seed)


@torch.no_grad()
def forward_stochastic(model, x, L):
    """Layer-by-layer Mode B: each dense layer is evaluated with L-bit streams; the APC output is
    converted back to a value and re-encoded for the next layer (as the baseline paper's S2B/B2S)."""
    h = x.flatten(1)
    for m in model.net:
        if isinstance(m, CorrelationLinear):
            w = m.weight.clamp(-1, 1)
            c = m.c().expand_as(w) if m.c().numel() == 1 else m.c()
            h = layer_apc_stochastic(h, w, c, L, generator=g) + m.bias
        elif isinstance(m, SCActivation):
            h = m(h)
    return h


res = {"analytical": None, "stochastic": {}}
xs, ys = [], []
for x, y in te:
    xs.append(x); ys.append(y)
    if sum(len(t) for t in ys) >= args.n:
        break
X, Y = torch.cat(xs)[:args.n], torch.cat(ys)[:args.n]
with torch.no_grad():
    logits_a = torch.cat([model(X[i:i + args.batch]) for i in range(0, args.n, args.batch)])
res["analytical"] = (logits_a.argmax(1) == Y).float().mean().item()
print(f"Mode A (analytical) acc on {args.n}: {res['analytical']:.4f}")
for L in args.lengths:
    logits_b = torch.cat([forward_stochastic(model, X[i:i + args.batch], L) for i in range(0, args.n, args.batch)])
    acc = (logits_b.argmax(1) == Y).float().mean().item()
    mse = ((logits_b - logits_a) ** 2).mean().item()
    agree = (logits_b.argmax(1) == logits_a.argmax(1)).float().mean().item()
    res["stochastic"][L] = {"acc": acc, "logit_mse": mse, "agree_with_A": agree}
    print(f"L={L:5d}  acc={acc:.4f}  logit_mse={mse:.4f}  argmax-agreement={agree:.4f}")
save_json(res, f"{args.out}/stream_length_{args.model}{'' if args.c_fixed is None else f'_cf{args.c_fixed:g}'}.json")
