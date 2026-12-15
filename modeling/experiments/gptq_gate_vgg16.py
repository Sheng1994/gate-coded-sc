"""GPTQ as the gate-conversion engine: the same function class as the deployed gate VGG16, a different algorithm.

A hidden gate layer computes, per output channel, s * sum_i (alpha_i a_i + beta_i b_i) + t with a = min(m, 8),
b = max(m - 8, 0) and (alpha_i, beta_i) any of the nine ternary pairs (Proposition 1; the gate constant folds into t).
That is a linear layer on the 2 n_in features [a; b] with ternary weights and one scale per channel.  The FP teacher,
written on input levels, has weight u_i = w_i sc_i / 16 on level m_i = a_i + b_i, i.e. the target [u; u] on [a; b].
So GPTQ (ternary grid, per-channel scale, Hessian of the [a; b] features of the converted network's own input levels)
yields (alpha, beta) per synapse, which map to gate codes; then the conversion's per-channel affine refit and range
recalibration, exactly as experiments/convert_fp_vgg16_to_cpc.py does.  Evaluated with the exact integer model
(conversion/vgg.prepare_fast / run_fast) on the 10,000 test images, also on test_a / test_b.

    ../.venv/bin/python experiments/gptq_gate_vgg16.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time
import torch
import torch.nn.functional as F
from models.teacher_vgg import DEFAULT_PATH
from experiments.common import get_device
from stochastic.exact_inference import quantize
from conversion.gate_dictionary import L
from conversion.vgg import (VGGTeacher, ConvertedVGG, cifar, calibration_images, act_range, fit_scale, gate_output,
                            metrics, prepare_fast, run_fast, fmt, _bc)

p = argparse.ArgumentParser()
p.add_argument("--calib_samples", type=int, default=4096)
p.add_argument("--max_positions", type=int, default=1 << 18)
p.add_argument("--damp", type=float, default=0.01)
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--device", default=None)
p.add_argument("--out", default="results/ptq_vgg16")
a = p.parse_args()
dev = get_device(a.device)
torch.manual_seed(0)
# representative code of each (alpha, beta): alpha = f11 - f01, beta = f10 - f00
CODE = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3, (-1, 0): 4, (-1, 1): 6, (0, -1): 8, (1, -1): 9, (-1, -1): 12}
LUT = torch.zeros(3, 3, dtype=torch.long)
for (al, be), c in CODE.items():
    LUT[al + 1, be + 1] = c


def tern(w, s):
    return s * torch.sign(w) * (w.abs() > s / 2)


def best_scale(w, steps=100):
    mx = w.abs().amax(1, keepdim=True).clamp(min=1e-12)
    best, err = mx.clone(), torch.full_like(mx, float("inf"))
    for f in torch.linspace(0.02, 1.0, steps):
        s = mx * f
        e = ((w - tern(w, s)) ** 2).sum(1, keepdim=True)
        better = e < err
        best, err = torch.where(better, s, best), torch.where(better, e, err)
    return best


def gptq(W, Hm, s, damp, block=128):
    W, Hm = W.clone(), Hm.clone()
    n = W.shape[1]
    dead = torch.diag(Hm) == 0
    Hm[dead, dead] = 1
    W[:, dead] = 0
    Hm += damp * torch.mean(torch.diag(Hm)) * torch.eye(n, dtype=Hm.dtype)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1, E1 = W[:, i1:i2].clone(), torch.zeros(W.shape[0], i2 - i1, dtype=W.dtype)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i:i + 1]
            q = tern(w, s)
            Q[:, i1 + i] = q[:, 0]
            e = (w - q) / U1[i, i]
            W1[:, i:] -= e @ U1[i:i + 1, i:]
            E1[:, i] = e[:, 0]
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q


x_te, y_te, pix_te = cifar(a.data, False)
m0_te = quantize((1 + x_te) / 2, L)
x_cal = calibration_images(a.data, a.calib_samples, 0)
T = VGGTeacher(DEFAULT_PATH, dev)
teacher, net = ConvertedVGG(T), ConvertedVGG(T)
for li, e in enumerate(T.layers[:-1]):                    # the conversion's teacher ranges
    hw = 4 ** (5 - sum(i < li for i in (1, 3, 6, 9, 12))) if e["conv"] else 1
    n_l = max(1, min(a.calib_samples, a.max_positions // hw))
    h = teacher.batched(x_cal[:n_l], quant="none", record="h", stop_at=li + 1)["h"]
    teacher.a[li] = act_range(h)
net.a = [t.clone() for t in teacher.a]
t_start = time.time()
for li, e in enumerate(T.layers):
    t1 = time.time()
    conv, shared = e["conv"], e["name"] == "OUT"
    rec0 = net.batched(x_cal[:1], quant="all", record=True, stop_at=li)[e["name"]]
    hw = rec0[0, 0].numel() if conv else 1
    n_l = max(1, min(a.calib_samples, a.max_positions // hw))
    n = e["n_in"]
    Hm, N = torch.zeros(2 * n, 2 * n, device=dev), 0
    for lo in range(0, n_l, 128):
        lev = net.batched(x_cal[lo:min(lo + 128, n_l)], quant="all", record=True, stop_at=li)[e["name"]].float()
        fa, fb = lev.clamp(max=8), (lev - 8).clamp(min=0)
        if conv:
            fa, fb = F.pad(fa, (1, 1, 1, 1)), F.pad(fb, (1, 1, 1, 1))
            X = torch.cat([F.unfold(fa, 3), F.unfold(fb, 3)], 1).transpose(1, 2).reshape(-1, 2 * n)
        else:
            X = torch.cat([fa.flatten(1), fb.flatten(1)], 1)
        Hm += X.T @ X
        N += X.shape[0]
    Hm = Hm.cpu().double() / N
    w, _ = T.weight(li)                                   # (out, n_in), column order (c, ky, kx)
    kk = 9 if conv else 1
    _, sc = net.input_value(li)
    u = (w * sc.repeat_interleave(kk)[None] / L).cpu().double()
    Wexp = torch.cat([u, u], 1)
    s = best_scale(Wexp)
    Q = gptq(Wexp, Hm, s, a.damp)
    k = torch.round(Q / s).long().clamp(-1, 1)
    gates = LUT[k[:, :n] + 1, k[:, n:] + 1].to(dev)
    lev = net.batched(x_cal[:n_l], quant="all", record=True, stop_at=li)[e["name"]]
    Y = teacher.batched(x_cal[:n_l], quant="none", stop_pre=li)
    Z = gate_output(lev, gates, conv, e["in_ch"])
    s_aff, t_aff = fit_scale(Y, Z, shared)
    if shared:
        s_aff = s_aff.abs().clamp(min=1e-8)
    n_o = e["n_out"]
    met = metrics(Y, Z * _bc(s_aff.expand(n_o), Y) + _bc(t_aff.expand(n_o), Y), e["bn"])
    net.set_layer(li, gates, s_aff.expand(n_o) if not shared else s_aff, t_aff.expand(n_o) if not shared else t_aff)
    if not shared:
        h = net.batched(x_cal[:n_l], quant="all", record="h", stop_at=li + 1)["h"]
        net.a[li] = act_range(h)
    print(f"[{e['name']}] {fmt(met)}  ({time.time() - t1:.0f}s)", flush=True)

cfg = net.export_cfg()
prep = prepare_fast(cfg, dev)
pred = torch.cat([run_fast(prep, m0_te[i:i + 500].to(dev))[0].argmax(1).cpu() for i in range(0, 10000, 500)])
ok = (pred == y_te).float()
r = dict(method="gptq on [a; b], ternary, gate codes", test=100 * ok.mean().item(), test_a=100 * ok[:5000].mean().item(),
         test_b=100 * ok[5000:].mean().item(), cpc_hard_q=100 * net.accuracy(x_te, y_te, "all"),
         seconds=round(time.time() - t_start, 1))
print(r)
os.makedirs(a.out, exist_ok=True)
json.dump(dict(args=vars(a), result=r), open(os.path.join(a.out, "gptq_gate.json"), "w"), indent=1)
torch.save({"gates": [g.cpu() for g in net.gates], "A": [None if x is None else x.cpu() for x in net.A],
            "B": [None if x is None else x.cpu() for x in net.B], "a": [x.cpu() for x in net.a], "s_out": net.s_out},
           os.path.join(a.out, "gptq_gate.pt"))
