"""Post-training weight quantization baselines for the VGG16 conversion (reviewer comment M3), on the same terms as the
gate conversion (experiments/convert_fp_vgg16_to_cpc.py):

  same teacher      the FP32 VGG16-BN with black padding (93.73 %), BN kept as a per-channel affine (the gate network folds
                    it into its thresholds, so an affine per channel is free in both);
  same activations  input and every activation on 17 levels with the same per-channel ranges, recalibrated on the
                    quantized network's own outputs after each layer, exactly as the conversion does;
  same calibration  4,096 unlabeled training images (same permutation and seed), at most 2^18 positions per layer;
  same order        layers quantized one after another on the quantized network's own input levels.

Weight grids, per output channel with a scale: int8 / int4 / int3 (symmetric, 2^(b-1)-1 steps each side), ternary
{-s, 0, s}, binary {-s, s}.  Methods:
  rtn         nearest grid point, scale (and ternary threshold) chosen per channel to minimise the weight MSE;
  rtn+affine  then a per-channel y = s z + t refit of the layer output to the teacher's pre-BN output (the conversion's
              channel scale; for a numeric grid this rescales the channel and replaces its bias);
  gptq+affine GPTQ (Frantar et al., 2023: Hessian of the layer input, column-wise quantization with error feedback,
              damping 1 % of the mean diagonal, blocks of 128) on the rtn grid, then the affine refit.
Accuracy on the 10,000 CIFAR-10 test images (float model, 17-level activations), also on test_a / test_b.  Labels unused.

    ../.venv/bin/python experiments/ptq_vgg16.py [--grids int8,int4,int3,ternary,binary] [--methods rtn,rtn+affine,gptq+affine]

ptq_vgg16_L.py (rebuttal, 2026-11-23): a copy of ptq_vgg16.py with --stream_lengths, the same 16 per-layer input lengths
as convert_fp_vgg16_to_cpc.py --stream_lengths (levels 0..Ls[li] for the input of layer li), so the numeric-weight
baselines see exactly the activation quantization of the gate network at that stream length.  Ranges are calibrated with
act_range(h, n=Ls[li+1]), as the conversion does.  Nothing else changes.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time
import torch
import torch.nn.functional as F
from models.teacher_vgg import DEFAULT_PATH
from experiments.common import get_device
from conversion.vgg import VGGTeacher, ConvertedVGG, cifar, calibration_images, act_range, fit_scale

p = argparse.ArgumentParser()
p.add_argument("--grids", default="int8,int4,int3,ternary,binary")
p.add_argument("--methods", default="rtn,rtn+affine,gptq+affine")
p.add_argument("--calib_samples", type=int, default=4096)
p.add_argument("--calib_seed", type=int, default=0)
p.add_argument("--max_positions", type=int, default=1 << 18)
p.add_argument("--damp", type=float, default=0.01)
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--device", default=None)
p.add_argument("--out", default="results/ptq_vgg16")
p.add_argument("--stream_lengths", default=None, help="16 comma-separated input lengths (default: all 16)")
a = p.parse_args()
dev = get_device(a.device)
torch.manual_seed(0)
Ls = None if a.stream_lengths is None else [int(v) for v in a.stream_lengths.split(",")]
assert Ls is None or len(Ls) == 16


# ------------------------------------------------------------------------------------------------ grids
def qmax(grid):
    return {"int8": 127, "int4": 7, "int3": 3}.get(grid)


def quant(w, s, grid):
    """w (out, n), s (out, 1): nearest grid point."""
    if grid == "ternary":
        return s * torch.sign(w) * (w.abs() > s / 2)
    if grid == "binary":
        return s * torch.sign(w)
    q = qmax(grid)
    return s * torch.clamp(torch.round(w / s), -q, q)


def best_scale(w, grid, steps=100):
    """Per-channel scale minimising ||w - quant(w)||^2 over a grid of candidates."""
    mx = w.abs().amax(1, keepdim=True).clamp(min=1e-12)
    base = mx / qmax(grid) if qmax(grid) else mx
    lo = 0.2 if qmax(grid) else 0.02
    best, err = base.clone(), torch.full_like(base, float("inf"))
    for f in torch.linspace(lo, 1.0, steps):
        s = base * f
        e = ((w - quant(w, s, grid)) ** 2).sum(1, keepdim=True)
        better = e < err
        best, err = torch.where(better, s, best), torch.where(better, e, err)
    return best


def gptq(W, Hm, s, grid, damp, block=128):
    """Frantar et al. column-wise quantization with error feedback; W (out, n) float64 on CPU, Hm (n, n)."""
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
            q = quant(w, s, grid)
            Q[:, i1 + i] = q[:, 0]
            e = (w - q) / U1[i, i]
            W1[:, i:] -= e @ U1[i:i + 1, i:]
            E1[:, i] = e[:, 0]
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q


# ------------------------------------------------------------------------------------------------ data
x_te, y_te, _ = cifar(a.data, False)
x_cal = calibration_images(a.data, a.calib_samples, a.calib_seed)
T0 = VGGTeacher(DEFAULT_PATH, dev)
teacher = ConvertedVGG(T0)
if Ls is not None:
    teacher.Ls = list(Ls)
ranges0 = []
for li, e in enumerate(T0.layers[:-1]):                   # the conversion's teacher ranges, same images
    hw = 4 ** (5 - sum(i < li for i in (1, 3, 6, 9, 12))) if e["conv"] else 1
    n_l = max(1, min(a.calib_samples, a.max_positions // hw))
    h = teacher.batched(x_cal[:n_l], quant="none", record="h", stop_at=li + 1)["h"]
    ranges0.append(act_range(h, n=teacher.Ls[li + 1]))
teacher.a = [r.clone() for r in ranges0]


def n_images(hw):
    return max(1, min(a.calib_samples, a.max_positions // hw))


@torch.no_grad()
def layer_inputs(net, li, lo, hi):
    """FP values of layer li's inputs on the quantized network's levels for calibration images lo..hi-1: the (padded)
    input maps and the (N, n_in) patch rows."""
    e = net.T.layers[li]
    lev = net.batched(x_cal[lo:hi], quant="all", record=True, stop_at=li)[e["name"]].float()
    off, sc = net.input_value(li)
    pp = lev / net.Ls[li]
    if e["conv"]:
        pp = F.pad(pp, (1, 1, 1, 1), value=0.0)
        v = off.view(1, -1, 1, 1) + sc.view(1, -1, 1, 1) * pp
        X = F.unfold(v, 3).transpose(1, 2).reshape(-1, e["n_in"])
    else:
        v = off.view(1, -1) + sc.view(1, -1) * pp.flatten(1)
        X = v
    return v, X


@torch.no_grad()
def run(grid, method):
    t0 = time.time()
    Tq = VGGTeacher(DEFAULT_PATH, dev)
    net = ConvertedVGG(Tq)
    net.Ls = list(teacher.Ls)
    net.a = [r.clone() for r in ranges0]
    for li, e in enumerate(Tq.layers):
        mod = e["mod"]
        W = mod.weight.reshape(mod.weight.shape[0], -1).clone()
        s = best_scale(W, grid)
        rec0 = net.batched(x_cal[:1], quant="all", record=True, stop_at=li)[e["name"]]
        hw = rec0[0, 0].numel() if e["conv"] else 1
        n_l = n_images(hw)
        if method.startswith("gptq"):
            Hm, N = torch.zeros(e["n_in"], e["n_in"], device=dev), 0
            for lo in range(0, n_l, 128):
                _, X = layer_inputs(net, li, lo, min(lo + 128, n_l))
                Hm += X.T @ X
                N += X.shape[0]
            Hm = Hm.cpu().double() / N
            Wq = gptq(W.cpu().double(), Hm, s.cpu().double(), grid, a.damp).float().to(dev)
        else:
            Wq = quant(W, s, grid)
        mod.weight.copy_(Wq.reshape(mod.weight.shape))
        if method.endswith("+affine"):
            v, _ = layer_inputs(net, li, 0, n_l)
            Z = F.conv2d(v, mod.weight) if e["conv"] else F.linear(v, mod.weight)
            Y = teacher.batched(x_cal[:n_l], quant="none", stop_pre=li)
            ss, tt = fit_scale(Y, Z, False)
            mod.weight.mul_(ss.view(-1, *([1] * (mod.weight.dim() - 1))))
            mod.bias.copy_(tt)
        if li < len(Tq.layers) - 1:
            h = net.batched(x_cal[:n_images(hw)], quant="all", record="h", stop_at=li + 1)["h"]
            net.a[li] = act_range(h, n=net.Ls[li + 1])
    pred = torch.cat([net.forward(x_te[i:i + 500].to(dev), quant="all").argmax(1).cpu() for i in range(0, 10000, 500)])
    ok = (pred == y_te).float()
    r = dict(grid=grid, method=method, test=100 * ok.mean().item(), test_a=100 * ok[:5000].mean().item(),
             test_b=100 * ok[5000:].mean().item(), seconds=round(time.time() - t0, 1))
    print(f"{grid:8s} {method:12s} test {r['test']:6.2f}  test_a {r['test_a']:6.2f}  test_b {r['test_b']:6.2f}  "
          f"({r['seconds']}s)", flush=True)
    return r


os.makedirs(a.out, exist_ok=True)
ref = teacher.accuracy(x_te, y_te, "all")
print(f"FP32 teacher, input and activations on Ls={teacher.Ls}: {100 * ref:.2f}%", flush=True)
rows = []
for grid in a.grids.split(","):
    for method in a.methods.split(","):
        rows.append(run(grid, method))
        json.dump(dict(args=vars(a), stream_lengths=teacher.Ls, fp32_act_q=100 * ref, rows=rows), open(os.path.join(a.out, "ptq.json"), "w"), indent=1)
