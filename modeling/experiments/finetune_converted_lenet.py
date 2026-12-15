"""Optional last step: 1-5 epochs of distillation from the FP32 teacher into a converted CPC LeNet-5.

    .venv/bin/python experiments/finetune_converted_lenet.py --teacher results/lenet5/mnist_float_lenet5_s0.pt \
        --student results/lenet_conversion/runs/E_layer_recon.pt --epochs 3 --kd --temperature 4 [--no_labels]
    add --max_steps 20 for a cost estimate without a full epoch.

The student has no FP weights.  Trained: the gate logits (straight-through: the forward pass always uses the deployed
argmax gates, the softmax gradient is passed through), the folded BN affine of each hidden layer (= channel scale and
offset) and the readout scale.  Activations are on the 17 levels in the forward pass (straight-through quantiser).
Loss: alpha * CE + (1 - alpha) * T^2 KL(p_teacher || p_student), or KL only with --no_labels.
Evaluation after every epoch and at the end uses the hardened network; the final model goes through exact and deploy.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time
import torch
import torch.nn.functional as F
from experiments.common import get_device, mnist_loaders
from conversion.lenet import (LAYERS, load_fp, load_converted, save_converted, mnist, to_level, accuracy, export_cfg,
                              integer_eval)

p = argparse.ArgumentParser()
p.add_argument("--teacher", default="results/lenet5/mnist_float_lenet5_s0.pt")
p.add_argument("--student", required=True)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--kd", action="store_true", help="distil from the teacher (otherwise plain CE on labels)")
p.add_argument("--no_labels", action="store_true", help="KL to the teacher only, no labels")
p.add_argument("--temperature", type=float, default=4.0)
p.add_argument("--alpha", type=float, default=0.5, help="weight of the CE term")
p.add_argument("--lr_gate", type=float, default=1e-2)
p.add_argument("--lr_affine", type=float, default=1e-3)
p.add_argument("--init_logit", type=float, default=1.0, help="logit of the current gate, others 0")
p.add_argument("--ste_tau", type=float, default=1.0)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--max_steps", type=int, default=None)
p.add_argument("--no_deploy", action="store_true")
p.add_argument("--device", default=None)
p.add_argument("--data", default="./data")
p.add_argument("--out", default=None)
a = p.parse_args()
assert 1 <= a.epochs <= 5, "this step is limited to 1-5 epochs"
assert a.kd or not a.no_labels, "--no_labels needs --kd"
dev = get_device(a.device)
fp = load_fp(a.teacher)
model, meta = load_converted(a.student, fp)
x_te, y_te, _ = mnist(a.data, False)


def evaluate():
    model.cpu()
    model.cpc.set_hard(True)
    r = accuracy(model, x_te, y_te, "all")
    for li in range(5):
        g = model.gate(li)
        g.hard, g._cache = False, None
    return r


params_gate, params_aff = [], [model.cpc.scale.log_s]
for li, (_, _, bname, _, _) in enumerate(LAYERS):
    g = model.gate(li)
    with torch.no_grad():
        g.logits.copy_(a.init_logit * F.one_hot(g.logits.argmax(-1), 16).float())
    g.logits.requires_grad_(True)
    g.hard, g.ste, g.tau = False, True, a.ste_tau
    params_gate.append(g.logits)
    if bname is not None:
        bn = getattr(model.cpc, bname)
        params_aff += [bn.weight, bn.bias]
for q in params_gate + params_aff:
    q.requires_grad_(True)
opt = torch.optim.Adam([{"params": params_gate, "lr": a.lr_gate}, {"params": params_aff, "lr": a.lr_affine}])
tr, _ = mnist_loaders(a.data, a.batch)
T = a.temperature
log = {"args": vars(a), "start": meta["tag"], "acc_hard_q_before": evaluate(), "epochs": []}
print(f"student {meta['tag']}: hard-q {100 * log['acc_hard_q_before']:.2f}%   device={dev}  "
      f"{len(tr)} steps/epoch, labels {'not used' if a.no_labels else 'used'}")
step, t0 = 0, time.time()
for ep in range(a.epochs):
    model.to(dev)
    model.eval()                                     # BN stays folded (eval), only its affine is trained
    tot = 0.0
    for x, y in tr:
        x, y = x.to(dev), y.to(dev)
        s_logit = model(x, quant="all", ste=True)
        loss = 0.0
        if a.kd:
            with torch.no_grad():
                t_logit = fp(x)
            kl = F.kl_div(F.log_softmax(s_logit / T, 1), F.softmax(t_logit / T, 1), reduction="batchmean") * T * T
            loss = kl if a.no_labels else a.alpha * F.cross_entropy(s_logit, y) + (1 - a.alpha) * kl
        else:
            loss = F.cross_entropy(s_logit, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
        step += 1
        if a.max_steps and step >= a.max_steps:
            break
    dt = time.time() - t0
    acc = evaluate()
    log["epochs"].append({"epoch": ep, "loss": tot / max(step, 1), "acc_hard_q": acc, "seconds": round(dt, 1)})
    print(f"epoch {ep}: loss {tot / max(step, 1):.4f}  hard-q {100 * acc:.2f}%  [{dt:.0f}s, {dt / step * 1000:.0f} ms/step]",
          flush=True)
    if a.max_steps and step >= a.max_steps:
        print(f"stopped after {step} steps: one full epoch would take ~{dt / step * len(tr):.0f}s on {dev}")
        break

model.cpu()
for li in range(5):
    g = model.gate(li)
    g.logits.requires_grad_(False)
    g.ste = False
model.cpc.set_hard(True)
for li in range(5):
    model.gate(li)._cache = None
m0 = to_level(x_te)[:, 0]
ie = integer_eval(model, export_cfg(model), m0, y_te, x_te, deploy=not a.no_deploy)
log.update(acc_hard_q=accuracy(model, x_te, y_te, "all"), exact=ie["exact"], deploy=ie["deploy"], consistency=ie["mismatch"])
dep = "-" if ie["deploy"] is None else f"{100 * ie['deploy']:.2f}%"
print(f"final: hard-q {100 * log['acc_hard_q']:.2f}%  exact {100 * ie['exact']:.2f}%  deploy {dep}")
out = a.out or a.student.replace(".pt", f"_kd{a.epochs}{'_nolabel' if a.no_labels else ''}.pt")
save_converted(model, out, dict(meta, tag=os.path.basename(out)[:-3], finetune=log))
json.dump(log, open(out.replace(".pt", ".json"), "w"), indent=1)
print(f"saved {out}")
