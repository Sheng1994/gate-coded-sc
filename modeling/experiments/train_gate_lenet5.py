"""Train the weight-free shared-source gate LeNet-5 (or, with --float, the same LeNet-5 with real weights).

    .venv/bin/python experiments/train_gate_lenet5.py --epochs 15 --hard_ft 3
    .venv/bin/python experiments/train_gate_lenet5.py --float --epochs 15
Gate model: softmax over gates, temperature annealed over the first (epochs - hard_ft) epochs, then hard_ft
epochs with the deployed argmax gates and a straight-through softmax gradient.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, time, torch, torch.nn as nn
from models.gate_conv import GateLeNet5, FloatLeNet5
from models.gate_layer import GATE_NAMES
from experiments.common import get_device, mnist_loaders, evaluate, save_json

p = argparse.ArgumentParser()
p.add_argument("--float", action="store_true", help="train the real-weight reference instead")
p.add_argument("--epochs", type=int, default=15); p.add_argument("--hard_ft", type=int, default=3)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--float_lr", type=float, default=1e-3)
p.add_argument("--init_std", type=float, default=0.3)
p.add_argument("--tau_start", type=float, default=1.0); p.add_argument("--tau_end", type=float, default=0.05)
p.add_argument("--batch", type=int, default=128); p.add_argument("--subset", type=int, default=None)
p.add_argument("--device", default=None); p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="./data"); p.add_argument("--out", default="./results/lenet5")
a = p.parse_args()

torch.manual_seed(a.seed)
dev = get_device(a.device)
tr, te = mnist_loaders(a.data, a.batch, subset=a.subset)
model = (FloatLeNet5() if a.float else GateLeNet5(init_std=a.init_std)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.float_lr if a.float else a.lr)
if a.float:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(tr))
loss_fn = nn.CrossEntropyLoss()
tag = (f"mnist_{'float' if a.float else 'Gshr'}_lenet5_s{a.seed}"
       + ("" if a.float else f"_hft{a.hard_ft}_is{a.init_std:g}_lr{a.lr:g}") + (f"_sub{a.subset}" if a.subset else ""))
gl = [] if a.float else model.gate_layers()
log = {"args": vars(a), "gate_configs": sum(g.in_features * g.out_features for g in gl), "epochs": []}
print(f"{tag}  gate configurations={log['gate_configs']}  device={dev}")
t0 = time.time()
for ep in range(a.epochs):
    if not a.float:
        n_anneal = a.epochs - a.hard_ft
        tau = a.tau_start * (a.tau_end / a.tau_start) ** (min(ep, n_anneal - 1) / max(n_anneal - 1, 1))
        model.set_tau(tau); model.set_ste(ep >= n_anneal)
    model.train()
    tl, n = 0.0, 0
    for x, y in tr:
        x, y = x.to(dev), y.to(dev)
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if a.float:
            sched.step()
        tl += loss.item() * y.numel(); n += y.numel()
    rec = {"epoch": ep, "train_loss": tl / n}
    rec["val_loss_soft"], rec["val_acc_soft"] = evaluate(model, te, dev)
    if not a.float:
        model.set_hard(True); rec["val_loss_hard"], rec["val_acc_hard"] = evaluate(model, te, dev); model.set_hard(False)
        rec["tau"] = tau
        rec["max_prob"] = [g.probs().max(-1).values.mean().item() for g in gl]
    log["epochs"].append(rec)
    extra = "" if a.float else f" {'STE ' if ep >= n_anneal else ''}tau={tau:.3f} hard_acc={rec['val_acc_hard']:.4f} maxp={min(rec['max_prob']):.2f}"
    print(f"ep{ep:02d} train={tl/n:.4f} acc={rec['val_acc_soft']:.4f}{extra} [{time.time()-t0:.0f}s]", flush=True)
if not a.float:
    model.set_hard(True)
    use = collections.Counter(GATE_NAMES[k] for g in gl for k in g.hard_choice()[0].flatten().tolist())
    log["gate_usage"] = {k: v / log["gate_configs"] for k, v in use.most_common()}
os.makedirs(a.out, exist_ok=True)
save_json(log, f"{a.out}/{tag}.json")
torch.save(model.state_dict(), f"{a.out}/{tag}.pt")
final = log["epochs"][-1]["val_acc_soft" if a.float else "val_acc_hard"]
print(f"final {'float' if a.float else 'hard (deployed)'} accuracy {final:.4f}   saved {a.out}/{tag}.pt")
