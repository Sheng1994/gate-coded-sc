"""Per-layer stream lengths for the converted VGG16: accuracy ceiling vs cycles, the search stage before conversion.

Ls[li] is the stream length of layer li's input (conv0..conv12, fc1, fc2, OUT): levels 0..Ls[li], a de Bruijn register
of that length, Ls[li] clocks per tile, and Ls[li] thresholds per channel in layer li - 1.  The ceiling of a choice is
the FP32 teacher (black padding) with its input and every activation on the chosen levels, each activation range
calibrated for its length exactly as the conversion does (act_range on 4096 training images, labels never read).
Search images: test_a = the first 5,000 CIFAR-10 test images (the teacher trained on all 50k training images, so a
training split would sit near 100%); test_b, the other 5,000, is kept for reporting the converted networks.

Stage 1  sensitivity: one boundary at L in --lengths, all others 16.
Stage 2  greedy descent from all 16: every step halves the one boundary whose (ceiling loss) / (cycles saved) is
         smallest, cycles from experiments/vgg_stream_length_cost.py on the hardware given by --W/--T/--B; stops at
         --min_len or when the ceiling falls --stop_drop below all 16.  The path is the candidate list for conversion.

    ../.venv/bin/python experiments/scan_vgg_stream_lengths.py [--out results/vgg_stream_lengths]
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time
import torch
from models.teacher_vgg import DEFAULT_PATH
from experiments.common import get_device
from experiments.vgg_stream_length_cost import model as cost, NAMES
from conversion.vgg import VGGTeacher, ConvertedVGG, cifar, calibration_images, act_range

p = argparse.ArgumentParser()
p.add_argument("--lengths", default="2,4,8,16,32")
p.add_argument("--calib_samples", type=int, default=4096)
p.add_argument("--max_positions", type=int, default=1 << 18)
p.add_argument("--n_search", type=int, default=5000)
p.add_argument("--W", type=float, default=4, help="gate words per clock of the hardware the cycles are counted on")
p.add_argument("--T", type=float, default=4, help="thresholds per clock per unit")
p.add_argument("--B", type=int, default=2)
p.add_argument("--min_len", type=int, default=2)
p.add_argument("--stop_drop", type=float, default=3.0, help="stop the descent this many points below all 16")
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--device", default=None)
p.add_argument("--out", default="results/vgg_stream_lengths")
a = p.parse_args()
dev = get_device(a.device)
lengths = [int(v) for v in a.lengths.split(",")]
t0 = time.time()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


T = VGGTeacher(DEFAULT_PATH, dev)
x_te, y_te, _ = cifar(a.data, False)
xs, ys = x_te[:a.n_search], y_te[:a.n_search]
x_cal = calibration_images(a.data, a.calib_samples, 0)
net = ConvertedVGG(T)                                   # nothing converted: the teacher
POOL = (1, 3, 6, 9, 12)

# ranges[li][n]: channel range of layer li's output quantised to n + 1 levels (the input of layer li + 1)
ranges = []
for li, e in enumerate(T.layers[:-1]):
    hw = 4 ** (5 - sum(i < li for i in POOL)) if e["conv"] else 1
    n_l = max(1, min(a.calib_samples, a.max_positions // hw))
    h = net.batched(x_cal[:n_l], quant="none", record="h", stop_at=li + 1)["h"]
    ranges.append({n: act_range(h, n=n) for n in lengths})
log(f"activation ranges calibrated for lengths {lengths} ({time.time() - t0:.0f}s)")


@torch.no_grad()
def ceiling(Ls):
    net.Ls = list(Ls)
    net.a = [ranges[li][Ls[li + 1]] for li in range(len(ranges))]
    return 100 * net.accuracy(xs, ys, "all", bs=1000)


def cyc(Ls):
    return cost(Ls, B=a.B, W=a.W, T=a.T)["cycles"]


base = [16] * 16
acc16, cyc16 = ceiling(base), cyc(base)
log(f"FP32 (continuous) {100 * net.accuracy(xs, ys, 'none', bs=1000):.2f}%   all 16: ceiling {acc16:.2f}%   "
    f"cycles {cyc16:,.0f}/img (W={a.W}, T={a.T}, B={a.B}); v7b hardware {cost(base)['cycles']:,.0f}")

log("\nstage 1: one boundary changed, the others 16 (ceiling % / cycles saved %)")
log("  boundary " + "".join(f"  L={n:<9d}" for n in lengths))
sens = {}
for li, name in enumerate(NAMES):
    row = []
    for n in lengths:
        Ls = base.copy()
        Ls[li] = n
        acc = acc16 if n == 16 else ceiling(Ls)
        sens[(name, n)] = acc
        row.append(f"  {acc:5.2f}/{100 * (1 - cyc(Ls) / cyc16):5.1f} ")
    log(f"  in {name:6s}" + "".join(row))

log("\nstage 2: greedy halving from all 16")
Ls, acc, path = base.copy(), acc16, [dict(Ls=base.copy(), ceiling=acc16, cycles=cyc16)]
while True:
    best = None
    for li in range(16):
        if Ls[li] // 2 < a.min_len:
            continue
        c = Ls.copy()
        c[li] //= 2
        saved = cyc(Ls) - cyc(c)
        if saved <= 0:
            continue
        ac = ceiling(c)
        score = max(acc - ac, 0.0) / saved
        if best is None or score < best[0] or (score == best[0] and saved > best[3]):
            best = (score, c, ac, saved, li)
    if best is None or best[2] < acc16 - a.stop_drop:
        break
    _, Ls, acc, saved, li = best
    path.append(dict(Ls=Ls.copy(), ceiling=acc, cycles=cyc(Ls), changed=NAMES[li]))
    log(f"  {'-'.join(map(str, Ls)):52s} {NAMES[li]:6s} ceiling {acc:5.2f}%  cycles {cyc(Ls):9,.0f} "
        f"({100 * cyc(Ls) / cyc16:5.1f}%)  {142.857e6 / cyc(Ls):6.1f} img/s")

os.makedirs(a.out, exist_ok=True)
json.dump(dict(args=vars(a), all16=dict(ceiling=acc16, cycles=cyc16),
               sensitivity={f"{k[0]}:{k[1]}": v for k, v in sens.items()}, path=path),
          open(os.path.join(a.out, "scan.json"), "w"), indent=1)
open(os.path.join(a.out, "scan.log"), "w").write("\n".join(lines) + "\n")
log(f"total {time.time() - t0:.0f}s")
