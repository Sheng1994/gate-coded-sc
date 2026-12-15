"""Train the weight-free shared-source gate VGG16 on CIFAR-10 (or, with --float, the real-weight reference).

    ../.venv/bin/python experiments/train_gate_vgg16_cifar.py --epochs 30 --hard_ft 5 --init_std 2 --lr 0.005   # 2026-09-12 recipe, ~5 min/epoch (M4, MPS)
    ../.venv/bin/python experiments/train_gate_vgg16_cifar.py --subset 8000 --epochs 5 --hard_ft 1 --init_std 2 --lr 0.005   # a probe
    ../.venv/bin/python experiments/train_gate_vgg16_cifar.py --float --epochs 30
Softmax over gates with the temperature annealed over the first (epochs - hard_ft) epochs, then hard_ft epochs on
the deployed argmax gates with a straight-through gradient.

Data: a fixed 5,000-image validation split of the training set chooses checkpoints (common.cifar_split_loaders);
this script never reads the test set (experiments/eval_gate_vgg16.py --split test, once, for the final report).
Every epoch logs on the validation split: soft; hard with the BN statistics as trained; hard_bn = hard after
re-estimating BN under the hard gates (the model's own statistics are restored afterwards); hard_bn_q = the same on
the deployed 17-level inputs and activations, which is the integer network.  The checkpoint with the best hard_bn_q
is saved as <tag>_best.pt WITH the re-estimated BN (build it with --bn_batches 0), and the exact integer closed form
is run on it at the end.

Options, all off by default (= the recipe above):
  --sched cos [--lr_min f] [--ste_lr x]     cosine decay over the run (over the annealing only if --ste_lr is set)
  --aug autoaug, --cutout N, --label_smooth e
  --teacher PATH [--kd_alpha --kd_T]        distil from the CIFAR-10 VGG16-BN (ReLU, models/teacher_vgg.py)
  --gumbel g, --ent_reg l [--late_from f]   Gumbel noise on the logits / entropy penalty on the gate distribution,
                                             from annealing epoch f*(epochs-hard_ft) to the end of annealing
  --ema d [--ema_start ep]                  EMA of all parameters from epoch ep (default: the first STE epoch);
                                             evaluated, hardened and saved in place of the raw parameters
  --act_q all|ste                           train on the deployed 17-level activations (straight-through)
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, math, time, torch, torch.nn as nn, torch.nn.functional as F
from models.gate_vgg import GateVGG, FloatVGG
from models.gate_layer import GATE_NAMES
from experiments.common import get_device, cifar_split_loaders, evaluate, recalibrate_bn, save_json

p = argparse.ArgumentParser()
p.add_argument("--float", action="store_true")
p.add_argument("--epochs", type=int, default=30); p.add_argument("--hard_ft", type=int, default=5)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--float_lr", type=float, default=1e-3)
p.add_argument("--init_std", type=float, default=0.3)
p.add_argument("--tau_start", type=float, default=1.0); p.add_argument("--tau_end", type=float, default=0.05)
p.add_argument("--batch", type=int, default=128); p.add_argument("--subset", type=int, default=None)
p.add_argument("--n_val", type=int, default=5000)
p.add_argument("--sched", choices=["const", "cos"], default="const")
p.add_argument("--lr_min", type=float, default=0.0, help="cosine floor, as a fraction of --lr")
p.add_argument("--ste_lr", type=float, default=None, help="constant lr for the hard_ft epochs")
p.add_argument("--aug", choices=["cropflip", "autoaug", "none"], default="cropflip")
p.add_argument("--cutout", type=int, default=0); p.add_argument("--label_smooth", type=float, default=0.0)
p.add_argument("--teacher", default=None)
p.add_argument("--kd_alpha", type=float, default=0.9); p.add_argument("--kd_T", type=float, default=4.0)
p.add_argument("--gumbel", type=float, default=0.0); p.add_argument("--ent_reg", type=float, default=0.0)
p.add_argument("--late_from", type=float, default=0.5)
p.add_argument("--ema", type=float, default=0.0); p.add_argument("--ema_start", type=int, default=None)
p.add_argument("--act_q", choices=["off", "all", "ste"], default="off")
p.add_argument("--bn_batches", type=int, default=40, help="256-image batches for the BN re-estimation")
p.add_argument("--device", default=None); p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="../../python_scnn/data"); p.add_argument("--out", default="./results/vgg16")
p.add_argument("--tag", default=None)
a = p.parse_args()

torch.manual_seed(a.seed)
dev = get_device(a.device)
D = cifar_split_loaders(a.data, a.batch, subset=a.subset, n_val=a.n_val, aug=a.aug, cutout=a.cutout)
tr, va = D["train"], D["val"]
model = (FloatVGG() if a.float else GateVGG(init_std=a.init_std)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.float_lr if a.float else a.lr)
tag = a.tag or (f"cifar_{'float' if a.float else 'Gshr'}_vgg16_s{a.seed}"
                + ("" if a.float else f"_hft{a.hard_ft}_is{a.init_std:g}_lr{a.lr:g}") + (f"_sub{a.subset}" if a.subset else ""))
gl = [] if a.float else model.gate_layers()
steps = len(tr)
n_anneal = a.epochs if a.float else max(a.epochs - a.hard_ft, 1)
ema_start = n_anneal if a.ema_start is None else a.ema_start

teacher = None
if a.teacher:
    from models.teacher_vgg import load_cifar_vgg16_bn
    teacher = load_cifar_vgg16_bn(a.teacher).to(dev).eval()
ce = nn.CrossEntropyLoss(label_smoothing=a.label_smooth)


def lr_at(ep, it):
    base = a.float_lr if a.float else a.lr
    if not a.float and a.ste_lr is not None and ep >= n_anneal:
        return a.ste_lr
    if not a.float and a.sched == "const":
        return base
    horizon = (n_anneal if a.ste_lr is not None else a.epochs) * steps
    t, lo = min(ep * steps + it, horizon), base * a.lr_min
    return lo + (base - lo) * 0.5 * (1 + math.cos(math.pi * t / horizon))


def loss_of(out, x, y):
    loss = ce(out, y)
    if teacher is not None:
        with torch.no_grad():
            t = teacher(x)
        kd = F.kl_div(F.log_softmax(out / a.kd_T, 1), F.log_softmax(t / a.kd_T, 1), reduction="batchmean", log_target=True)
        loss = (1 - a.kd_alpha) * loss + a.kd_alpha * a.kd_T ** 2 * kd
    return loss


params = list(model.parameters())
ema = None


def swap_ema():
    """Exchange the raw parameters with their EMA (call twice to restore)."""
    with torch.no_grad():
        for p_, e in zip(params, ema):
            tmp = p_.detach().clone(); p_.copy_(e); e.copy_(tmp)


@torch.no_grad()
def eval_epoch(best, ep):
    """Validation metrics; saves <tag>_best.pt (re-estimated BN) when hard_bn_q improves."""
    r = {}
    if ema is not None:
        swap_ema()
    act_q_train = getattr(model, "act_q", False)
    if not a.float:
        model.act_q = False
    r["val_loss_soft"], r["val_acc_soft"] = evaluate(model, va, dev)
    if not a.float:
        model.set_hard(True)
        r["val_loss_hard"], r["val_acc_hard"] = evaluate(model, va, dev)
        saved = {k: v.clone() for k, v in model.state_dict().items() if "running" in k or "num_batches" in k}
        recalibrate_bn(model, D["bn"], dev, a.bn_batches)
        r["val_acc_hard_bn"] = evaluate(model, va, dev)[1]
        model.act_q = True
        r["val_acc_hard_bn_q"] = evaluate(model, va, dev)[1]
        if r["val_acc_hard_bn_q"] > best["acc"]:
            best.update(acc=r["val_acc_hard_bn_q"], epoch=ep)
            torch.save(model.state_dict(), f"{a.out}/{tag}_best.pt")
        model.load_state_dict(saved, strict=False)
        model.act_q = act_q_train
        model.set_hard(False)
    elif r["val_acc_soft"] > best["acc"]:
        best.update(acc=r["val_acc_soft"], epoch=ep)
        torch.save(model.state_dict(), f"{a.out}/{tag}_best.pt")
    if ema is not None:
        swap_ema()
    return r


os.makedirs(a.out, exist_ok=True)
log = {"args": vars(a), "gate_configs": sum(g.in_features * g.out_features for g in gl), "epochs": []}
print(f"{tag}  gate configurations={log['gate_configs']}  device={dev}  batches/epoch={steps}  train images={len(tr.dataset)}  val={len(va.dataset)}")
best = {"acc": -1.0, "epoch": None}
t0 = time.time()
for ep in range(a.epochs):
    tau = None
    if not a.float:
        tau = a.tau_start * (a.tau_end / a.tau_start) ** (min(ep, n_anneal - 1) / max(n_anneal - 1, 1))
        model.set_tau(tau); model.set_ste(ep >= n_anneal)
        late = n_anneal > 1 and a.late_from * n_anneal <= ep < n_anneal
        for g in gl:
            g.noise = a.gumbel if late else 0.0
        model.act_q = a.act_q == "all" or (a.act_q == "ste" and ep >= n_anneal)
        use_ent = a.ent_reg > 0 and late
    if a.ema and ep == ema_start:
        ema = [p_.detach().clone() for p_ in params]
    model.train()
    tl, th, n = 0.0, 0.0, 0
    for it, (x, y) in enumerate(tr):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(ep, it)
        x, y = x.to(dev), y.to(dev)
        loss = loss_of(model(x), x, y)
        if not a.float and use_ent:
            # -p log p with the log clamped: entr()'s gradient -log p - 1 is infinite once a probability underflows
            h = torch.stack([-(g.last_probs * g.last_probs.clamp_min(1e-12).log()).sum(-1).mean() for g in gl]).mean() / math.log(16)
            loss = loss + a.ent_reg * h
            th += h.item() * y.numel()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if ema is not None:
            torch._foreach_lerp_(ema, [p_.detach() for p_ in params], 1 - a.ema)
        tl += loss.item() * y.numel(); n += y.numel()
    for g in gl:
        g.last_probs = None
    rec = {"epoch": ep, "train_loss": tl / n, "lr_end": lr_at(ep, steps - 1)}
    if th:
        rec["gate_entropy"] = th / n
    rec.update(eval_epoch(best, ep))
    if not a.float:
        rec["tau"] = tau
        rec["max_prob"] = [g.probs().max(-1).values.mean().item() for g in gl]
    log["epochs"].append(rec)
    extra = "" if a.float else (f" {'STE ' if ep >= n_anneal else ''}tau={tau:.3f} hard={rec['val_acc_hard']:.4f}"
                                f" hard_bn={rec['val_acc_hard_bn']:.4f} q={rec['val_acc_hard_bn_q']:.4f} maxp={min(rec['max_prob']):.2f}")
    print(f"ep{ep:02d} train={tl/n:.4f} lr={rec['lr_end']:.2e} soft={rec['val_acc_soft']:.4f}{extra} [{time.time()-t0:.0f}s]", flush=True)
    if ema is not None:
        swap_ema(); torch.save(model.state_dict(), f"{a.out}/{tag}.pt"); swap_ema()
    else:
        torch.save(model.state_dict(), f"{a.out}/{tag}.pt")          # checkpoint every epoch
    save_json(log, f"{a.out}/{tag}.json")
log["best"] = dict(best)
if not a.float:
    from stochastic.deploy_eval_vgg import deploy_accuracy
    m = GateVGG().to(dev)
    m.load_state_dict(torch.load(f"{a.out}/{tag}_best.pt", map_location=dev))
    m.eval(); m.set_hard(True)
    log["best"]["val_acc_deploy"], cfg = deploy_accuracy(m, va, dev)
    use = collections.Counter(GATE_NAMES[k] for e in cfg["layers"] for k in e["gates"].flatten().tolist())
    log["gate_usage"] = {k: v / log["gate_configs"] for k, v in use.most_common()}
save_json(log, f"{a.out}/{tag}.json")
if a.float:
    print(f"best float val accuracy {best['acc']:.4f} (epoch {best['epoch']})   saved {a.out}/{tag}_best.pt")
else:
    print(f"best epoch {best['epoch']}: val hard_bn_q {best['acc']:.4f}  integer closed form (deploy) {log['best']['val_acc_deploy']:.4f}"
          f"   saved {a.out}/{tag}_best.pt (BN re-estimated; build with --bn_batches 0)")
