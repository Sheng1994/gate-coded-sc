"""Train weight-free gate networks: each synapse chooses one of the 16 two-input gates, one input is the
activation stream and the other is the layer's random-source stream.  No weights.

    .venv/bin/python experiments/train_gates.py --source shr --epochs 10
Softmax over gates, temperature annealed from --tau_start to --tau_end, then argmax (hard) deployment.
Both the soft and the hard (deployed) accuracy are logged every epoch.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, math, time, torch, torch.nn as nn
from models.gate_layer import GateMLP, GATE_NAMES, function_label
from experiments.common import get_device, mnist_loaders, evaluate, SaturationMonitor, save_json

p = argparse.ArgumentParser()
p.add_argument("--source", default="shr", choices=["ind", "shr", "inv", "mix"])
p.add_argument("--pr", type=float, default=0.5)
p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=5e-3)
p.add_argument("--init_std", type=float, default=1.0)
p.add_argument("--tau_start", type=float, default=1.0)
p.add_argument("--tau_end", type=float, default=0.05)
p.add_argument("--norm", default="bn", choices=["bn", "none"])
p.add_argument("--freeze_first", action="store_true",
               help="control: fix the first gate layer at its random initial ARGMAX gates (hard) for the whole run")
p.add_argument("--hard_ft", type=int, default=0,
               help="last N epochs train with the deployed hard gates (straight-through softmax gradient)")
p.add_argument("--fashion", action="store_true"); p.add_argument("--synthetic", action="store_true")
p.add_argument("--subset", type=int, default=None); p.add_argument("--device", default=None)
p.add_argument("--seed", type=int, default=0); p.add_argument("--data", default="./data")
p.add_argument("--out", default="./results/gates")
args = p.parse_args()

torch.manual_seed(args.seed)
dev = get_device(args.device)
tr, te = mnist_loaders(args.data, args.batch, args.fashion, args.synthetic, args.subset)
model = GateMLP(hidden=tuple(args.hidden), source=args.source, pr=args.pr, init_std=args.init_std, norm=args.norm).to(dev)
if args.freeze_first:
    model.gate_layers()[0].logits.requires_grad_(False)
    model.gate_layers()[0].frozen_hard = True
init_choice = [m.logits.detach().argmax(-1).clone() for m in model.gate_layers()]
opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad], lr=args.lr)
loss_fn = nn.CrossEntropyLoss()
mon = SaturationMonitor(model)
tag = (f"{'fmnist' if args.fashion else 'mnist'}_G{args.source}_h{'-'.join(map(str, args.hidden))}_s{args.seed}"
       + (f"_pr{args.pr:g}" if args.pr != 0.5 else "") + (f"_tau{args.tau_end:g}" if args.tau_end != 0.05 else "")
       + ("_nobn" if args.norm == "none" else "") + ("_frzhard" if args.freeze_first else "") + (f"_hft{args.hard_ft}" if args.hard_ft else "")
       + (f"_is{args.init_std:g}" if args.init_std != 1.0 else "") + (f"_lr{args.lr:g}" if args.lr != 5e-3 else "") + (f"_sub{args.subset}" if args.subset else "") + ("_syn" if args.synthetic else ""))
n_syn = sum(m.in_features * m.out_features for m in model.gate_layers())
K = len(model.gate_layers()[0].states) * 16
log = {"args": vars(args), "n_synapses": n_syn, "deployed_bits_per_synapse": math.log2(K),
       "n_nonsynapse_params": sum(p_.numel() for n, p_ in model.named_parameters() if "logits" not in n), "epochs": []}
print(f"G-{args.source}  synapses={n_syn}  choices/synapse={K} ({math.log2(K):.2f} bits)  device={dev}")


def gate_stats():
    out = []
    for li, m in enumerate(model.gate_layers()):
        g, s = m.hard_choice()
        gates = collections.Counter(GATE_NAMES[k] for k in g.flatten().tolist())
        funcs = collections.Counter(function_label(m.states[si], GATE_NAMES[gi], m.pr)
                                    for gi, si in zip(g.flatten().tolist(), s.flatten().tolist()))
        n = g.numel()
        out.append({"layer": li,
                    "gate_frac": {k: v / n for k, v in gates.most_common()},
                    "function_frac": {k: v / n for k, v in funcs.most_common()},
                    "state_frac": {m.states[k]: (s == k).float().mean().item() for k in range(len(m.states))},
                    "mean_max_prob": m.probs().max(-1).values.mean().item(),
                    # how many deployed choices differ from the random initial argmax: the part actually learned
                    "frac_changed_from_init": (m.logits.argmax(-1) != init_choice[li].to(m.logits.device)).float().mean().item()})
    return out


t0 = time.time()
for ep in range(args.epochs):
    n_anneal = args.epochs - args.hard_ft
    tau = args.tau_start * (args.tau_end / args.tau_start) ** (min(ep, n_anneal - 1) / max(n_anneal - 1, 1))
    model.set_tau(tau)
    model.set_ste(ep >= n_anneal)
    model.train()
    tl, n = 0.0, 0
    for x, y in tr:
        x, y = x.to(dev), y.to(dev)
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tl += loss.item() * y.numel(); n += y.numel()
    headroom = mon.pop()
    vl, va = evaluate(model, te, dev)
    model.set_hard(True); hl, ha = evaluate(model, te, dev); model.set_hard(False)
    mon.pop()
    st = gate_stats()
    log["epochs"].append({"epoch": ep, "tau": tau, "train_loss": tl / n, "val_loss_soft": vl, "val_acc_soft": va,
                          "val_loss_hard": hl, "val_acc_hard": ha, "headroom": headroom, "time": time.time() - t0, "gates": st})
    top = " | ".join(f"L{s_['layer']}: " + ", ".join(f"{k}={v:.2f}" for k, v in list(s_["function_frac"].items())[:4]) for s_ in st)
    chg = " ".join(f"{s_['frac_changed_from_init']:.2f}" for s_ in st)
    print(f"ep{ep:02d} {'STE ' if ep >= n_anneal else ''}tau={tau:.3f} train={tl/n:.4f} soft_acc={va:.4f} hard_acc={ha:.4f} "
          f"maxp={st[0]['mean_max_prob']:.2f} changed=[{chg}] [{time.time()-t0:.0f}s]  {top}")

model.set_hard(True)
os.makedirs(args.out, exist_ok=True)
save_json(log, f"{args.out}/{tag}.json")
torch.save(model.state_dict(), f"{args.out}/{tag}.pt")
print(f"final hard (deployed) accuracy {log['epochs'][-1]['val_acc_hard']:.4f}   saved {args.out}/{tag}.json")
