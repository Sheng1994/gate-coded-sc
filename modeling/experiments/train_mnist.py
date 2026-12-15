"""Stage 5: train models A-F on MNIST (or Fashion-MNIST) with matched architecture.

    .venv/bin/python experiments/train_mnist.py --model D --epochs 10
    .venv/bin/python experiments/train_mnist.py --model D --synthetic --epochs 1   # pipeline smoke test

Logs per epoch: train/val loss, val acc, #params, c histogram per layer, operator choice
distribution, activation headroom mean(1-|x|), theta gradient norm.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, time, torch, torch.nn as nn
from models.baseline import build_model, count_params
from models.correlation_linear import correlation_regularizer, variance_penalty
from experiments.common import get_device, mnist_loaders, evaluate, correlation_stats, SaturationMonitor, save_json

p = argparse.ArgumentParser()
p.add_argument("--model", default="D", choices=list("ABCDEF"))
p.add_argument("--hidden", type=int, nargs="+", default=[256])
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--lr_theta", type=float, default=None, help="separate LR for correlation params")
p.add_argument("--theta_init", type=float, default=0.0)
p.add_argument("--lambda_var", type=float, default=0.0, help="weight on the finite-bitstream variance penalty sum_i (1-Phi_i^2)")
p.add_argument("--reg_ternary", type=float, default=0.0, help="weight of R(c)=min{(c+1)²,c²,(c-1)²}")
p.add_argument("--positive", action="store_true", help="ablation 3: restrict c to [0,1]")
p.add_argument("--op_init", type=float, default=4.0, help="logit bias toward XNOR in Model F; 0 = unbiased operator selection")
p.add_argument("--c_fixed", type=float, default=None, help="uniform NON-trainable c for every synapse; sweeps the fixed-c Pareto frontier")
p.add_argument("--w_scale", type=float, default=None, help="uniform init bound for weights; 1.0 leaves the degenerate small-|w| regime")
p.add_argument("--agg", default="sum", choices=["sum", "mean"], help="fan-in aggregation of the synapse outputs")
p.add_argument("--norm", default="bn", choices=["bn", "none"], help="per-neuron affine after the APC")
p.add_argument("--op_tau_end", type=float, default=None, help="anneal operator softmax temperature to this value, then report hard-argmax accuracy")
p.add_argument("--fashion", action="store_true")
p.add_argument("--synthetic", action="store_true")
p.add_argument("--subset", type=int, default=None)
p.add_argument("--device", default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="./data")
p.add_argument("--out", default="./results")
args = p.parse_args()

torch.manual_seed(args.seed)
dev = get_device(args.device)
tr, te = mnist_loaders(args.data, args.batch, args.fashion, args.synthetic, args.subset)
if args.model == "A":
    model = build_model("A", hidden=tuple(args.hidden)).to(dev)
else:
    model = build_model(args.model, hidden=tuple(args.hidden), theta_init=args.theta_init,
                        w_scale=args.w_scale, agg=args.agg, norm=args.norm, op_init=args.op_init,
                        **({"c_fixed": args.c_fixed} if args.c_fixed is not None else {})).to(dev)
if args.positive:
    for m in model.modules():
        if getattr(m, "c_mode", None) == "learn":
            m.c_mode = "positive"
n_params = count_params(model)
theta_params = [p_ for n, p_ in model.named_parameters() if n.endswith("theta") or "op_logits" in n]
other_params = [p_ for n, p_ in model.named_parameters() if not (n.endswith("theta") or "op_logits" in n)]
groups = [{"params": other_params, "lr": args.lr}]
if theta_params:
    groups.append({"params": theta_params, "lr": args.lr_theta or args.lr})
opt = torch.optim.Adam(groups)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(tr))
loss_fn = nn.CrossEntropyLoss()
mon = SaturationMonitor(model)
tag = f"{'fmnist' if args.fashion else 'mnist'}_{args.model}_h{'-'.join(map(str,args.hidden))}_s{args.seed}" + ("_syn" if args.synthetic else "") \
    + (f"_ti{args.theta_init:g}" if args.theta_init else "") + (f"_lrt{args.lr_theta:g}" if args.lr_theta else "") \
    + ("_pos" if args.positive else "") + (f"_cf{args.c_fixed:g}" if args.c_fixed is not None else "") + (f"_oi{args.op_init:g}" if args.op_init != 4.0 else "") + (f"_w{args.w_scale:g}" if args.w_scale else "") \
    + (f"_{args.agg}" if args.agg != "sum" else "") + ("_nobn" if args.norm == "none" else "") + (f"_reg{args.reg_ternary:g}" if args.reg_ternary else "") + (f"_lv{args.lambda_var:g}" if args.lambda_var else "") + (f"_sub{args.subset}" if args.subset else "")
log = {"args": vars(args), "n_params": n_params, "epochs": []}
print(f"model {args.model}  params={n_params}  device={dev}")
t0 = time.time()
for ep in range(args.epochs):
    model.train()
    tl, n, stats = 0.0, 0, None
    for x, y in tr:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss = loss_fn(out, y)
        if args.lambda_var > 0:
            loss = loss + args.lambda_var * variance_penalty(model)
        if args.reg_ternary > 0:
            loss = loss + args.reg_ternary * correlation_regularizer(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if n == 0:
            stats = correlation_stats(model)   # grad norms from first batch
        opt.step(); sched.step()
        tl += loss.item() * y.numel(); n += y.numel()
    headroom = mon.pop()
    if args.op_tau_end:
        from models.correlation_linear import CorrelationLinear
        frac = (ep + 1) / max(args.epochs - 1, 1)
        tau = 1.0 * (args.op_tau_end / 1.0) ** min(frac, 1.0)
        for m in model.modules():
            if isinstance(m, CorrelationLinear) and m.operator:
                m.operator_tau = tau
    vl, va = evaluate(model, te, dev)
    rec = {"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_acc": va, "headroom": headroom,
           "time": time.time() - t0, "corr": correlation_stats(model)}
    if stats:
        rec["theta_grad_norm_first_batch"] = [s.get("theta_grad_norm") for s in stats]
    log["epochs"].append(rec)
    csum = " ".join(f"L{s['layer']}|c|={s['mean_abs_c']:.2f}(-1:{s['frac_near_m1']:.2f},0:{s['frac_near_0']:.2f},+1:{s['frac_near_p1']:.2f})"
                    for s in rec["corr"] if "mean_abs_c" in s)
    print(f"ep{ep:02d} train={tl/n:.4f} val={vl:.4f} acc={va:.4f} headroom={headroom:.3f} {csum} [{time.time()-t0:.0f}s]")
if any(getattr(m, "operator", False) for m in model.modules()):
    from models.correlation_linear import CorrelationLinear
    for m in model.modules():
        if isinstance(m, CorrelationLinear) and m.operator:
            m.hard_operator = True
    hl, ha = evaluate(model, te, dev)
    log["hard_operator"] = {"val_loss": hl, "val_acc": ha}
    print(f"hard-argmax operator deployment: val={hl:.4f} acc={ha:.4f}")
save_json(log, f"{args.out}/{tag}.json")
torch.save(model.state_dict(), f"{args.out}/{tag}.pt")
print("saved", f"{args.out}/{tag}.json")
