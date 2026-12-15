"""Per-layer stream lengths for the converted LeNet-5: fewest clocks per image at the accuracy of 16 everywhere.

Layer li reads its input levels 0..Ls[li] on a shared-source de Bruijn register of length Ls[li] and spends Ls[li]
clocks per tile.  Clock model of lenet_hardware (tiles per image: C1 98, C3 100, C5 32, F6 6, OUT 1; the FC engine
runs C5, F6 and OUT one after another):
    clocks(Ls)     = sum_li tiles[li] * Ls[li]                          16 everywhere: 3,792
    clocks_rtl(Ls) = sum_li tiles[li] * max(Ls[li], Ls[li + 1])         the present serial threshold unit compares one
                                                                        threshold per clock, Ls[li + 1] per tile
Stage 1  every Ls in {2,4,8,16,32}^5 on the FP teacher with each boundary on its levels (the ceiling), on 10k
         validation images from the training set that are never calibration images; prefix-cached.
Stage 2  the Pareto front (fewer clocks, higher ceiling) of the lengths within --ceil_tol of the all-16 ceiling is
         converted for real (convert_fp_lenet_to_cpc.py --method layer_recon --eval_split val, integer closed form),
         fewest clocks first, until one is within --tol of the all-16 conversion; at most --max_convert conversions.
Stage 3  the chosen lengths and 16 everywhere on the MNIST test set, with the clock-by-clock check of all 10k images.

--search_split test_a searches on the first 5k test images instead (the teacher never saw them; the training-set
validation images sit at 100% for the teacher) and reports stage 3 on the other 5k (test_b), plus the full test set
for reference (that one includes the search half).

    .venv/bin/python experiments/scan_lenet_stream_lengths.py
    .venv/bin/python experiments/scan_lenet_stream_lengths.py --search_split test_a --out_dir results/lenet_conversion/stream_lengths_testsplit
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, subprocess, time
import torch
import torch.nn.functional as F
from conversion.lenet import NAMES, ConvertedLeNet, load_fp, mnist, to_level, level_value, accuracy
from stochastic.exact_inference_cnn import LAYERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES = (98, 100, 32, 6, 1)
BASE = (16, 16, 16, 16, 16)

p = argparse.ArgumentParser()
p.add_argument("--fp_ckpt", default="results/lenet5/mnist_float_lenet5_s0.pt")
p.add_argument("--lengths", default="2,4,8,16,32")
p.add_argument("--calib_samples", type=int, default=1024)
p.add_argument("--calib_seed", type=int, default=0)
p.add_argument("--ceil_tol", type=float, default=0.15, help="stage 2 candidates: ceiling >= all-16 ceiling - this (pt)")
p.add_argument("--tol", type=float, default=0.05, help="pass: converted val accuracy >= all-16 conversion - this (pt)")
p.add_argument("--max_convert", type=int, default=20)
p.add_argument("--search_split", choices=["val", "test_a"], default="val")
p.add_argument("--data", default="./data")
p.add_argument("--out_dir", default="results/lenet_conversion/stream_lengths")
a = p.parse_args()
os.makedirs(os.path.join(a.out_dir, "runs"), exist_ok=True)
t0 = time.time()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def clocks(Ls):
    return sum(t * n for t, n in zip(TILES, Ls))


def clocks_rtl(Ls):
    return sum(t * max(Ls[i], Ls[i + 1] if i < 4 else 0) for i, t in enumerate(TILES))


def fmt(Ls):
    return "-".join(map(str, Ls))


# ------------------------------------------------------------------------------------------ stage 1: ceilings
fp = load_fp(a.fp_ckpt)
if a.search_split == "val":
    x_tr, y_tr, _ = mnist(a.data, True)
    idx = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(a.calib_seed))[-10000:]
    x_val, y_val = x_tr[idx], y_tr[idx]
else:
    x_te, y_te, _ = mnist(a.data, False)
    x_val, y_val = x_te[:5000], y_te[:5000]
SPLIT = f"{len(y_val) // 1000}k {'validation images from the training set' if a.search_split == 'val' else 'test images (test_a)'}"
choices = [int(v) for v in a.lengths.split(",")]


@torch.no_grad()
def fp_layer(li, v):
    """The teacher's layer li on (already quantised) input values, as ConvertedLeNet.forward runs it."""
    _, gname, bname, _, pool = LAYERS[li]
    if li == 0:
        v = F.pad(v, (2, 2, 2, 2), value=-1.0)
    y = getattr(fp, gname)(v)
    y = y.flatten(1) if li == 2 else y
    if bname is None:
        return y
    h = torch.tanh(getattr(fp, bname)(y))
    return F.max_pool2d(h, 2) if pool else h


ceil = {}


@torch.no_grad()
def enum(li, v, prefix):
    for n in choices:
        out = fp_layer(li, level_value(to_level(v, n=n), n))
        if li == 4:
            ceil[tuple(prefix + [n])] = int((out.argmax(1) == y_val).sum()) / len(y_val)
        else:
            enum(li + 1, out, prefix + [n])


enum(0, x_val, [])
for Ls in (BASE, tuple(choices[:1] * 5), (32, 8, 4, 16, 2)):     # the cache against the model's own forward
    if Ls in ceil:
        m = ConvertedLeNet(fp)
        m.Ls = list(Ls)
        assert abs(accuracy(m, x_val, y_val, "all") - ceil[Ls]) < 1e-9, Ls
c16 = ceil[BASE]
log(f"stage 1: {len(ceil)} length choices, FP teacher with every boundary on its levels, {SPLIT} "
    f"({time.time() - t0:.0f}s)")
log(f"  FP32 {100 * accuracy(ConvertedLeNet(fp), x_val, y_val, 'none'):.2f}%   16 everywhere {100 * c16:.2f}%   "
    f"clocks {clocks(BASE)}")
log("  one boundary changed, the others 16 (ceiling %):")
log("    " + "boundary".ljust(10) + "".join(f"L={n:<7d}" for n in choices))
for li, nm in enumerate(NAMES):
    row = []
    for n in choices:
        Ls = list(BASE)
        Ls[li] = n
        row.append(f"{100 * ceil[tuple(Ls)]:<9.2f}")
    log(f"    {('in ' + nm).ljust(10)}" + "".join(row))

cand = sorted(((clocks(Ls), -acc, Ls) for Ls, acc in ceil.items()
               if acc >= c16 - a.ceil_tol / 100 and clocks(Ls) < clocks(BASE)))
front, best = [], -1.0
for ck, nacc, Ls in cand:
    if -nacc > best + 1e-12:
        front.append(Ls)
        best = -nacc
log(f"  {len(cand)} length choices cheaper than 16 everywhere within {a.ceil_tol} pt of its ceiling; Pareto front:")
for Ls in front:
    log(f"    {fmt(Ls):16s} clocks {clocks(Ls):5d} ({100 * clocks(Ls) / clocks(BASE):5.1f}%)  ceiling {100 * ceil[Ls]:.2f}%")


# ------------------------------------------------------------------------------------------ stage 2: conversions
def convert(Ls, split, deploy):
    tag = f"L{fmt(Ls)}_{split}"
    js = os.path.join(a.out_dir, "runs", tag + ".json")
    if not os.path.exists(js):
        cmd = [sys.executable, "experiments/convert_fp_lenet_to_cpc.py", "--method", "layer_recon",
               "--stream_lengths", ",".join(map(str, Ls)), "--eval_split", split, "--fp_ckpt", a.fp_ckpt,
               "--calib_samples", str(a.calib_samples), "--calib_seed", str(a.calib_seed), "--data", a.data,
               "--out_dir", os.path.join(a.out_dir, "runs"), "--tag", tag] + ([] if deploy else ["--no_deploy"])
        with open(os.path.join(a.out_dir, "runs", tag + ".stdout"), "w") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    return json.load(open(js))


t1 = time.time()
r16 = convert(BASE, a.search_split, False)
v16 = r16["accuracy"]["exact"]
log(f"\nstage 2: layer_recon conversions, integer closed form on the {SPLIT}; all-16 {100 * v16:.2f}% "
    f"(ceiling {100 * c16:.2f}%), pass >= {100 * v16 - a.tol:.2f}%")
tried, chosen = [], None
for Ls in front[:a.max_convert]:
    r = convert(Ls, a.search_split, False)
    v = r["accuracy"]["exact"]
    ok = v >= v16 - a.tol / 100 - 1e-12
    tried.append({"Ls": list(Ls), "clocks": clocks(Ls), "clocks_rtl": clocks_rtl(Ls), "ceiling_val": ceil[Ls],
                  "exact_val": v, "pass": ok, "nmse_z": [l["nmse_z"] for l in r["layers"]]})
    log(f"  {fmt(Ls):16s} clocks {clocks(Ls):5d}  ceiling {100 * ceil[Ls]:.2f}%  converted {100 * v:.2f}%  "
        f"{'PASS' if ok else 'fail'}  ({time.time() - t1:.0f}s)")
    if ok:
        chosen = Ls
        break

# ------------------------------------------------------------------------------------------ stage 3: test set
final = {}
if chosen is not None:
    splits = ["test"] if a.search_split == "val" else ["test_b", "test"]
    log(f"\nstage 3: {' and '.join(splits)} (MNIST test set; test_b = the 5k images the search never saw; the full "
        f"test set includes the search half), clock-by-clock check of every image")
    for split, Ls in [(s, x) for s in splits for x in (BASE, chosen)]:
        r = convert(Ls, split, True)
        final[f"{split}:{fmt(Ls)}"] = {"accuracy": r["accuracy"], "consistency": r["consistency"],
                                       "clocks": clocks(Ls), "clocks_rtl": clocks_rtl(Ls)}
        acc = r["accuracy"]
        log(f"  {split:6s} {fmt(Ls):16s} clocks {clocks(Ls):5d} (RTL bound {clocks_rtl(Ls)})  FP32 {100 * acc['fp32']:.2f}%"
            f"  ceiling {100 * acc['fp32_act_q']:.2f}%  exact {100 * acc['exact']:.2f}%  deploy {100 * acc['deploy']:.2f}%"
            f"  mismatches {sum(v for k, v in r['consistency'].items() if k != 'values_compared')}"
            f" of {r['consistency']['values_compared']}")
else:
    log("\nno length choice passed within --max_convert conversions")
log(f"\ntotal {time.time() - t0:.0f}s")

json.dump({"args": vars(a), "tiles": TILES, "ceiling_val": {fmt(k): v for k, v in ceil.items()},
           "front": [list(Ls) for Ls in front], "all16_val": v16, "tried": tried,
           "chosen": None if chosen is None else list(chosen), "test": final},
          open(os.path.join(a.out_dir, "scan.json"), "w"), indent=1)
open(os.path.join(a.out_dir, "scan.log"), "w").write("\n".join(lines) + "\n")
print(f"saved {a.out_dir}/scan.json/.log")
