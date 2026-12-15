"""Deployable INTn VGG16 for cpsnn_vgg_engine_int (FPGA'27 rebuttal E1): GPTQ (or RTN) weights on the level domain,
exported in the completed_cpsnn_vgg16 layout so the existing packer / fixture / testbench flow runs it bit exactly.

Why a new model and not the Table 3 PTQ network (experiments/ptq_vgg16.py): there, weights are quantized per output
channel on the FP grid, but every input channel c carries its own activation scale a_c (level m stands for a_c m / 16),
so sum_c w q_c a_c m_c is not an integer MAC.  Here the per-input scale is folded into the weight first,
W'[j, c] = W[j, c] a_c / 16 (conv0: 1 / std_c / 16, its offset is a per-channel constant), and W' is quantized per output
channel: count_j = sum_i q_ji m_i is an integer, and everything else (scale, bias, BN, ReLU, the next layer's range)
folds into 16 integer thresholds, exactly as for the gate network.  Same terms as the gate conversion otherwise:
same teacher, 17-level activations (L = 16 everywhere), 4,096 unlabeled training images (same permutation), at most
2^18 positions per layer, layers in order on the quantized network's own levels, per-channel affine refit of the
layer output to the teacher's pre-BN output, ranges recalibrated on the quantized network's outputs.

OUT (readout): one scale for the whole layer (an argmax needs a common scale) and a per-class integer bias
round(t_j / s), added by the engine's readout.  fc1 / fc2 are written as 3x3 convolutions on the 1x1 map with only
the centre tap (packed as the 1x1 layers they are), like the gate export.

    python build_int_vgg16.py --wbits 4 --out <dir>       (run with the modeling tree on sys.path, see --modeling)
"""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--wbits", type=int, choices=[3, 4], required=True)
p.add_argument("--method", choices=["gptq", "rtn"], default="gptq")
p.add_argument("--out", required=True)
p.add_argument("--modeling", default=os.path.expanduser("~/Work/vgg_full_2026-11-01/cpsnn/modeling"))
p.add_argument("--data", default=os.path.expanduser("~/Work/vgg_full_2026-11-01/python_scnn/data"))
p.add_argument("--calib_samples", type=int, default=4096)
p.add_argument("--calib_seed", type=int, default=0)
p.add_argument("--max_positions", type=int, default=1 << 18)
p.add_argument("--damp", type=float, default=0.01)
p.add_argument("--n_layers", type=int, default=32, help="images with every layer's levels stored (RTL layer checks)")
p.add_argument("--device", default=None)
p.add_argument("--stream_lengths", default=None, help="16 comma-separated input lengths (levels 0..Ls[li] into layer li); default all 16")
p.add_argument("--no_export", action="store_true", help="accuracy only (other stream lengths: no RTL engine yet)")
a = p.parse_args()
sys.path.insert(0, a.modeling)

import numpy as np
import torch
import torch.nn.functional as F
from models.teacher_vgg import DEFAULT_PATH
from experiments.common import get_device
from stochastic.exact_inference import quantize
from conversion.vgg import VGGTeacher, ConvertedVGG, cifar, calibration_images, act_range, fit_scale, to_level_p

L = 16
Ls = [16] * 16 if a.stream_lengths is None else [int(v) for v in a.stream_lengths.split(",")]
assert len(Ls) == 16
QMAX = {4: 7, 3: 3}[a.wbits]                 # symmetric grid, as the Table 3 baselines
TMAX = (1 << 21) - 1                         # signed 22-bit thresholds / counts
dev = get_device(a.device)
torch.manual_seed(0)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
for sub in ("model", "data", "results"):
    if os.path.exists(os.path.join(a.out, sub)):
        sys.exit(f"{a.out}/{sub} exists: refusing to overwrite")
t_start = time.time()


# ------------------------------------------------------------------------------------------------ grid (ptq_vgg16.py)
def quant(w, s):
    return s * torch.clamp(torch.round(w / s), -QMAX, QMAX)


def best_scale(w, steps=100):
    mx = w.abs().amax(1, keepdim=True).clamp(min=1e-12)
    base = mx / QMAX
    best, err = base.clone(), torch.full_like(base, float("inf"))
    for f in torch.linspace(0.2, 1.0, steps):
        s = base * f
        e = ((w - quant(w, s)) ** 2).sum(1, keepdim=True)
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
            q = quant(w, s)
            Q[:, i1 + i] = q[:, 0]
            e = (w - q) / U1[i, i]
            W1[:, i:] -= e @ U1[i:i + 1, i:]
            E1[:, i] = e[:, 0]
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q


# ------------------------------------------------------------------------------------------------ the integer network
x_te, y_te, pix_te = cifar(a.data, False)
x_cal = calibration_images(a.data, a.calib_samples, a.calib_seed)
T0 = VGGTeacher(DEFAULT_PATH, dev)
ref = ConvertedVGG(T0)                       # unconverted: quant="none" is the FP32 teacher
layers = T0.layers
NL = len(layers)
net = [None] * NL                            # per layer: q (int64, conv (o, c, 3, 3) / fc (o, n)), thr (o, 16), dir (o,), bias (OUT)


def m_input(x):
    return to_level_p((x + 1) / 2, Ls[0])    # = stochastic.exact_inference.quantize((1 + x) / 2, L) (checked below)


@torch.no_grad()
def counts(li, m):
    """Integer counts of layer li on its input levels m (conv: (B, C, H, W) padded by level 0 here; fc: (B, n))."""
    e, q = layers[li], net[li]["qf"]
    # float64 + round: float32 cuDNN convolutions may use Winograd / FFT algorithms that are not exact on integers
    if e["conv"]:
        return F.conv2d(m.double(), q, padding=1).round()
    return (m.flatten(1).double() @ q.t()).round()


@torch.no_grad()
def levels_from_counts(li, c):
    thr, up = net[li]["thr_d"], net[li]["up_d"]
    shp = (1, -1, 1, 1) if c.dim() == 4 else (1, -1)
    m = torch.zeros_like(c)
    for k in range(thr.shape[1]):
        t = thr[:, k].view(shp)
        m += torch.where(up.view(shp), c >= t, c <= t).float()
    if layers[li]["pool"]:
        m = F.max_pool2d(m, 2)
    return m


@torch.no_grad()
def forward_levels(x, stop_at=None, record=False):
    """Levels entering layer stop_at (or the OUT logits = count + bias), on the integer network."""
    m, rec = m_input(x).double(), []
    for li in range(NL):
        if stop_at == li:
            return m
        c = counts(li, m)
        if layers[li]["name"] == "OUT":
            return (c + net[li]["bias_d"], rec) if record else c + net[li]["bias_d"]
        m = levels_from_counts(li, c)
        if record:
            rec.append(m.to(torch.uint8))
    return m


def batched(fn, x, bs=256, **kw):
    return torch.cat([fn(x[i:i + bs].to(dev), **kw) for i in range(0, len(x), bs)])


def n_images(hw):
    return max(1, min(a.calib_samples, a.max_positions // hw))


def thresholds(A, B, rng, Lout):
    """Integer thresholds of level(u) = #{k : (k - .5)/16 < clamp(relu(A u + B) / rng, 0, 1)} on integer counts u."""
    A, B, rng = A.double(), B.double(), rng.double()
    k = torch.arange(1, Lout + 1, dtype=torch.float64)
    theta = rng[:, None] * (k[None, :] - 0.5) / Lout                 # level >= k  <=>  A u + B > theta_k
    x = (theta - B[:, None]) / torch.where(A == 0, torch.ones_like(A), A)[:, None]
    up = A >= 0
    T = torch.where(up[:, None], torch.floor(x) + 1, torch.ceil(x) - 1)
    always = B[:, None] > theta                                  # A == 0: constant level
    T = torch.where((A == 0)[:, None], torch.where(always, -TMAX - 1.0, float(TMAX)), T)
    return T.clamp(-TMAX - 1, TMAX).long(), up


log = []
def say(s):
    print(s, flush=True); log.append(s)


rng_prev = None                              # range a_c of the previous layer's output (this layer's input scale)
for li, e in enumerate(layers):
    t0 = time.time()
    mod = e["mod"]
    W = mod.weight.reshape(mod.weight.shape[0], -1).double().cpu()
    # per-input-level weight: W'[j, (c, ky, kx)] = W * (value per level of channel c)
    per_level = (1 / T0.std.double().cpu() if li == 0 else rng_prev.double().cpu()) / Ls[li]
    k2 = 9 if e["conv"] else 1
    Wl = W * per_level.repeat_interleave(k2)[None, :]
    is_out = e["name"] == "OUT"
    s = best_scale(Wl.reshape(1, -1)).expand(Wl.shape[0], 1).contiguous() if is_out else best_scale(Wl)
    hw = (32 // 2 ** sum(li > i for i in (1, 3, 6, 9, 12))) ** 2 if e["conv"] else 1
    n_l = n_images(hw)
    if a.method == "gptq":
        Hm, N = torch.zeros(e["n_in"], e["n_in"], dtype=torch.float64, device=dev), 0
        for lo in range(0, n_l, 128):
            m = forward_levels(x_cal[lo:min(lo + 128, n_l)].to(dev), stop_at=li).float()
            X = F.unfold(F.pad(m, (1, 1, 1, 1)), 3).transpose(1, 2).reshape(-1, e["n_in"]) if e["conv"] else m.flatten(1)
            Hm += (X.T @ X).double()
            N += X.shape[0]
        Wq = gptq(Wl, (Hm / N).cpu(), s, a.damp)
    else:
        Wq = quant(Wl, s)
    q = torch.round(Wq / s).long()
    assert int(q.abs().max()) <= QMAX
    shp = (e["n_out"], e["in_ch"], 3, 3) if e["conv"] else (e["n_out"], e["n_in"])
    net[li] = {"q": q.reshape(shp), "qf": q.reshape(shp).double().to(dev)}
    # affine refit of the integer count to the teacher's pre-BN output (per channel; OUT: shared scale, per-class bias)
    Z = batched(lambda xb: counts(li, forward_levels(xb, stop_at=li)), x_cal[:n_l]).double()
    Y = ref.batched(x_cal[:n_l], quant="none", stop_pre=li).double()
    if is_out:
        mY, mZ = Y.mean(0), Z.mean(0)
        ss = ((Y - mY) * (Z - mZ)).sum() / ((Z - mZ) ** 2).sum()
        assert ss > 0
        tt = mY - ss * mZ
        bias = torch.round(tt / ss).long()
        net[li].update(bias=bias.cpu(), bias_d=bias.double().to(dev), s_out=float(ss))
        say(f"{e['name']:6s} q in [{int(q.min())}, {int(q.max())}]  shared scale {float(ss):.4g}  bias {bias.tolist()}  "
            f"[{time.time() - t0:.0f}s]")
        break
    ss, tt = fit_scale(Y.float(), Z.float(), False)
    ss, tt = ss.double(), tt.double()
    if e["bn"] is None:
        A, B = ss, tt
    else:
        bn = e["bn"]
        g = (bn.weight / (bn.running_var + bn.eps).sqrt()).double()
        A, B = g * ss, g * (tt - bn.running_mean.double()) + bn.bias.double()
    h = F.relu(A.view(1, -1, *([1] * (Z.dim() - 2))) * Z + B.view(1, -1, *([1] * (Z.dim() - 2)))).float()
    rng = act_range(h, n=Ls[li + 1])
    T, up = thresholds(A.cpu(), B.cpu(), rng.cpu(), Ls[li + 1])
    net[li].update(thr=T, dir=torch.where(up, 1, -1), thr_d=T.double().to(dev), up_d=up.to(dev), A=A.cpu(), B=B.cpu(), rng=rng.cpu())
    # threshold form = the float neuron on these counts (exact up to float ties)
    lv_f = to_level_p((h / rng.view(1, -1, *([1] * (Z.dim() - 2)))).clamp(0, 1), Ls[li + 1]).float()
    lv_t = levels_from_counts(li, Z.to(dev)).float()
    if e["pool"]:
        lv_f = F.max_pool2d(lv_f, 2)
    agree = (lv_f == lv_t).float().mean().item()
    nmse = (((A.view(1, -1, *([1] * (Z.dim() - 2))) * Z + B.view(1, -1, *([1] * (Z.dim() - 2))))
             - (Y if e["bn"] is None else e["bn"](Y.float()).double())) ** 2).mean() / Y.var()
    say(f"{e['name']:6s} q in [{int(q.min())}, {int(q.max())}]  |count| max {int(Z.abs().max())}  nMSE {float(nmse):.4f}  "
        f"threshold form = float form on {100 * agree:.4f}% of calib levels  dir- {int((~up).sum())}  [{time.time() - t0:.0f}s]")
    assert int(Z.abs().max()) < TMAX
    rng_prev = rng

# ------------------------------------------------------------------------------------------------ evaluate
m0 = quantize((1 + x_te) / 2, Ls[0])
assert Ls[0] != 16 or torch.equal(m0, (255 * (2 * torch.arange(L) + 1) < 32 * pix_te.long().unsqueeze(-1)).sum(-1))
assert torch.equal(m_input(x_te[:500]).cpu(), m0[:500])
outs = batched(forward_levels, x_te, bs=500).round().long().cpu()
pred = torch.from_numpy(np.argmax(outs.numpy(), axis=1))         # lowest index on ties, as the engine
ok = (pred == y_te).float()
acc = 100 * ok.mean().item()
say(f"INT{a.wbits} {a.method}: exact integer accuracy {acc:.2f}% (test_a {100 * ok[:5000].mean():.2f}, test_b "
    f"{100 * ok[5000:].mean():.2f})  |OUT| max {int(outs.abs().max())}  [{time.time() - t_start:.0f}s]")
assert int(outs.abs().max()) < (1 << 16), "OUT counts must fit the 17-bit result fields"

if a.no_export:
    os.makedirs(os.path.join(a.out, "results"))
    json.dump({"accuracy_exact": acc, "test_a": 100 * ok[:5000].mean().item(), "test_b": 100 * ok[5000:].mean().item(),
               "wbits": a.wbits, "method": a.method, "stream_lengths": Ls, "log": log,
               "seconds": round(time.time() - t_start, 1)}, open(os.path.join(a.out, "results", "build_report.json"), "w"), indent=1)
    sys.exit(0)
# ------------------------------------------------------------------------------------------------ export
assert Ls == [16] * 16, "the RTL engine runs L = 16 only"
for sub in ("model", "data", "results"):
    os.makedirs(os.path.join(a.out, sub))
P = lambda *s_: os.path.join(a.out, *s_)
rec_layers = []
with torch.no_grad():
    _, rl = forward_levels(x_te[:a.n_layers].to(dev), record=True)
jl = []
for li, e in enumerate(layers):
    q = net[li]["q"]
    if e["name"] in ("fc1", "fc2"):                               # 3x3 on the 1x1 map, centre tap only
        g3 = torch.zeros(e["n_out"], e["n_in"], 3, 3, dtype=torch.long)
        g3[:, :, 1, 1] = q
        rows, typ, n_in, in_ch, k = g3.reshape(e["n_out"], -1), "conv", e["n_in"] * 9, e["n_in"], 3
    else:
        rows, typ, n_in, in_ch, k = q.reshape(e["n_out"], -1), "conv" if e["conv"] else "fc", e["n_in"], e["in_ch"], 3 if e["conv"] else None
    with open(P("model", f"{e['name']}_gates.hex"), "w") as f:
        for r in (rows & 0xF).tolist():
            f.write("".join(f"{v:x}" for v in r) + "\n")
    d = {"name": e["name"], "type": typ, "n_in": n_in, "n_out": e["n_out"], "kernel": k, "in_channels": in_ch,
         "padding_level0": 1 if typ == "conv" else 0, "pool_after": "2x2 level max" if e["pool"] else None,
         "gate_file": f"{e['name']}_gates.hex", "weight_bits": a.wbits,
         "threshold_file": None if e["name"] == "OUT" else f"{e['name']}_thresholds.csv"}
    if e["name"] == "OUT":
        d["bias_file"] = "OUT_bias.csv"
        with open(P("model", "OUT_bias.csv"), "w") as f:
            f.write("class,bias\n" + "".join(f"{j},{int(b)}\n" for j, b in enumerate(net[li]["bias"])))
    else:
        with open(P("model", f"{e['name']}_thresholds.csv"), "w") as f:
            f.write("channel,dir," + ",".join(f"T{k_}" for k_ in range(1, L + 1)) + "\n")
            for j in range(e["n_out"]):
                f.write(f"{j},{int(net[li]['dir'][j])}," + ",".join(map(str, net[li]["thr"][j].tolist())) + "\n")
    jl.append(d)
json.dump({"name": f"INT{a.wbits} VGG16 (level-domain {a.method.upper()} + per-channel affine, thresholds) for cpsnn_vgg_engine_int",
           "stream_length_L": L, "weight_bits": a.wbits, "layers": jl,
           "weights": f"signed INT{a.wbits} two's complement in the low {a.wbits} bits of each 4-bit field, symmetric grid +-{QMAX}",
           "neuron": "m = #{k : c >= T_k} if dir = +1, #{k : c <= T_k} if dir = -1, c = sum_i q_i m_i (signed)",
           "readout": "prediction = argmax_j (c_j + bias_j), lowest index on ties",
           "accuracy_on_10000_test_images": {"exact_integer": acc / 100},
           "calibration": {"images": a.calib_samples, "seed": a.calib_seed, "labels_used": False}},
          open(P("model", "network.json"), "w"), indent=1)
u8 = lambda t: t.cpu().numpy().astype(np.uint8)
np.savez_compressed(P("data", "cifar_test_raw.npz"), pixels=pix_te.numpy(), labels=y_te.numpy().astype(np.uint8))
np.savez_compressed(P("data", "golden_all_L16.npz"), label=y_te.numpy().astype(np.uint8), pred=u8(pred),
                    OUT_signed=outs.numpy().astype(np.int32), OUT_count=(outs.numpy() & 0x1FFFF).astype(np.uint32))
lay = {"m0": u8(m0[:a.n_layers])}
for li, e in enumerate(layers[:-1]):
    lay[f"{e['name']}_pooled"] = u8(rl[li])
np.savez_compressed(P("data", f"golden_layers_first{a.n_layers}_L16.npz"), **lay)
json.dump({"accuracy_exact": acc, "test_a": 100 * ok[:5000].mean().item(), "test_b": 100 * ok[5000:].mean().item(),
           "wbits": a.wbits, "method": a.method, "log": log, "seconds": round(time.time() - t_start, 1)},
          open(P("results", "build_report.json"), "w"), indent=1)
torch.save({k_: [None if n is None else {kk: v for kk, v in n.items() if not kk.endswith("_d") and kk != "qf"} for n in net]
            for k_ in ["net"]}, P("model", "int_net.pt"))
say(f"written {a.out}  [{time.time() - t_start:.0f}s]")
