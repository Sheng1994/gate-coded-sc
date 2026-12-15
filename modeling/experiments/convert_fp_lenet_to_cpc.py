"""FP32 LeNet-5 -> hard shared-source gate LeNet-5 (CPC), post-training, no FP weight is ever trained.

    .venv/bin/python experiments/convert_fp_lenet_to_cpc.py --method nearest
    .venv/bin/python experiments/convert_fp_lenet_to_cpc.py --method activation_aware --calib_samples 1024
    .venv/bin/python experiments/convert_fp_lenet_to_cpc.py --method activation_aware --channel_scale
    .venv/bin/python experiments/convert_fp_lenet_to_cpc.py --method layer_recon --progressive_conversion
    .venv/bin/python experiments/convert_fp_lenet_to_cpc.py --method soft_recon --recon_steps 300

Layers are converted in order C1 C3 C5 F6 OUT.  Each layer is calibrated on the converted network's own input levels
(sequential, so upstream conversion error is compensated) against the teacher's pre-BN output; calibration images
come from the training set and their labels are never loaded.  layer_recon starts from activation_aware +
channel_scale, soft_recon from layer_recon.

Reported accuracies (MNIST test set):
    fp32           teacher, continuous activations
    fp32_act_q     teacher with its input and every activation on the 17 levels (activation quantisation alone)
    mapped_soft    soft gate mixture after soft reconstruction (soft_recon only, NOT deployable)
    cpc_hard       hard gates, continuous activations (gate representation alone)
    cpc_hard_q     hard gates + 17-level input and activations (float simulation of the deployed network)
    exact          integer closed form on the exported gates / thresholds
    deploy         literal clock-by-clock hardware, de Bruijn sequence, every count cross-checked against exact
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, json, time
import torch
from models.gate_layer import GATE_NAMES
from experiments.common import get_device
from conversion.lenet import (NAMES, N_OUT, ConvertedLeNet, LayerData, load_fp, mnist, calibration_images, to_level,
                              accuracy, export_cfg, integer_eval, fp_weight, fp_bn, save_converted, soft_copy)
from conversion.fp_hooks import collect_fp
from conversion import weight_mapping as wm
from conversion.layer_reconstruction import local_search, soft_recon, tanh_weight
from conversion.activation_calibration import calibrate_act_scale
from conversion.activation_stats import level_stats, fmt_stats
from conversion import gate_dictionary as gd, lenet_streams as ls

p = argparse.ArgumentParser()
p.add_argument("--fp_ckpt", default="results/lenet5/mnist_float_lenet5_s0.pt")
p.add_argument("--method", choices=["nearest", "activation_aware", "layer_recon", "soft_recon"], default="activation_aware")
p.add_argument("--nearest_scale", choices=["one", "layer", "channel"], default="layer",
               help="nearest: s = 1, one data-free scale per layer, or per channel (OUT always per layer)")
p.add_argument("--channel_scale", action="store_true", help="per-channel output-level scale, alternated with remapping")
p.add_argument("--scale_iters", type=int, default=3)
p.add_argument("--hist", choices=["per_channel", "per_synapse", "per_layer"], default="per_channel")
p.add_argument("--calib_samples", type=int, default=1024)
p.add_argument("--calib_seed", type=int, default=0)
p.add_argument("--calib_input", choices=["cpc", "fp"], default="cpc",
               help="input levels of layer l from the converted network (sequential) or from the quantised teacher")
p.add_argument("--recon_iters", type=int, default=3)
p.add_argument("--candidate_fraction", type=float, default=0.1)
p.add_argument("--recon_sweeps", type=int, default=50, help="max batch-greedy sweeps per recon iteration")
p.add_argument("--recon_weight", choices=["none", "tanh"], default="none")
p.add_argument("--act_calib", action="store_true")
p.add_argument("--recon_steps", type=int, default=300)
p.add_argument("--recon_lr", type=float, default=1e-3)
p.add_argument("--tau_start", type=float, default=1.0)
p.add_argument("--tau_end", type=float, default=0.05)
p.add_argument("--hard_lambda", type=float, default=0.01)
p.add_argument("--soft_batch", type=int, default=128)
p.add_argument("--soft_init_logit", type=float, default=2.7, help="initial logit of the current gate (ln 15: p=0.5 at tau=1)")
p.add_argument("--soft_space", choices=["z", "h"], default="h")
p.add_argument("--progressive_conversion", action="store_true")
p.add_argument("--no_deploy", action="store_true", help="skip the clock-by-clock run (exact is always run)")
p.add_argument("--streams", choices=list(ls.KINDS), default="correlated",
               help="random sources of every layer (conversion/lenet_streams.py); correlated = the deployed hardware")
p.add_argument("--stream_seed", type=int, default=0, help="seed of the per-layer independent streams")
p.add_argument("--deploy_n", type=int, default=10000, help="other streams: images for the clock-by-clock check")
p.add_argument("--stream_lengths", default=None,
               help="shared-source stream length of the input of C1,C3,C5,F6,OUT, e.g. 16,8,8,16,16 (default 16 each)")
p.add_argument("--eval_split", choices=["test", "val", "test_a", "test_b"], default="test",
               help="val: the last 10k training images of the calibration permutation; test: MNIST test; "
                    "test_a / test_b: its first / last 5k images (search on one half, report on the other)")
p.add_argument("--eval_n", type=int, default=10000)
p.add_argument("--device", default=None, help="for soft reconstruction; everything else runs on the CPU")
p.add_argument("--data", default="./data")
p.add_argument("--out_dir", default="results/lenet_conversion/runs")
p.add_argument("--tag", default=None)
a = p.parse_args()
if a.method in ("layer_recon", "soft_recon"):
    a.channel_scale = True
tag = a.tag or (f"{a.method}" + ("_cs" if a.channel_scale and a.method == "activation_aware" else "")
                + ("_ac" if a.act_calib else "") + (f"_s{a.recon_steps}" if a.method == "soft_recon" else "")
                + (f"_{a.nearest_scale}" if a.method == "nearest" else f"_n{a.calib_samples}"))
if a.streams != "correlated" and not a.tag:
    tag += f"_{a.streams}" + ("" if a.streams == "ideal" else f"_s{a.stream_seed}")
Ls = None if a.stream_lengths is None else [int(v) for v in a.stream_lengths.split(",")]
assert Ls is None or (len(Ls) == 5 and a.streams == "correlated" and a.method != "soft_recon"), \
    "--stream_lengths: five lengths, shared-source streams, gradient-free methods"
if Ls is not None and not a.tag:
    tag += "_L" + "-".join(map(str, Ls))
if a.eval_split == "val" and not a.tag:
    tag += "_val"
torch.manual_seed(0)
dev = get_device(a.device)
t_start = time.time()
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


fp = load_fp(a.fp_ckpt)
if a.eval_split in ("test", "test_a", "test_b"):
    x_te, y_te, pix_te = mnist(a.data, False)
    if a.eval_split != "test":
        sl = slice(0, 5000) if a.eval_split == "test_a" else slice(5000, 10000)
        x_te, y_te, pix_te = x_te[sl], y_te[sl], pix_te[sl]
else:                                         # the tail of calibration_images' permutation: never a calibration image
    x_te, y_te, pix_te = mnist(a.data, True)
    assert a.calib_samples <= len(x_te) - 10000, "validation images would overlap the calibration images"
    idx = torch.randperm(len(x_te), generator=torch.Generator().manual_seed(a.calib_seed))[-10000:]
    x_te, y_te, pix_te = x_te[idx], y_te[idx], pix_te[idx]
x_te, y_te, pix_te = x_te[:a.eval_n], y_te[:a.eval_n], pix_te[:a.eval_n]
L0 = 16 if Ls is None else Ls[0]
m0_te = to_level(x_te, n=L0)[:, 0]
assert torch.equal(m0_te, (255 * (2 * torch.arange(L0) + 1) < 2 * L0 * pix_te.long().unsqueeze(-1)).sum(-1)), \
    "input quantiser"
x_cal = calibration_images(a.data, a.calib_samples, a.calib_seed)
teacher = collect_fp(fp, x_cal)
tables, sources = ls.tables_for(a.streams, a.stream_seed) if a.streams != "correlated" else (None, None)
model = ConvertedLeNet(fp) if tables is None else ls.TableLeNet(fp, tables)
if Ls is not None:
    model.Ls = list(Ls)
    log_lines.append(f"stream lengths (input of C1 C3 C5 F6 OUT): {Ls}")
assert tables is None or a.method != "soft_recon", "soft reconstruction uses the shared-source gate modules"
n_used = 0 if a.method == "nearest" else a.calib_samples
log(f"{tag}: method={a.method} calibration images={n_used} (labels not used)  soft device={dev}")
if tables is not None:
    log(f"streams {a.streams}" + ("" if sources is None else f", seed {a.stream_seed}") + ": per layer n11(m), m = 0..16"
        + ("" if sources is None else " (deployed: min(m, 8)); cm(m) = " + str(tables[0]["cm"].long().tolist())))
    for li, tb in enumerate(tables):
        log(f"  {NAMES[li]}: r = {tb['r']}, n11 = {[round(v, 1) for v in tb['n11'].tolist()]}")

acc = {"fp32": accuracy(model, x_te, y_te, "none"), "fp32_act_q": accuracy(model, x_te, y_te, "all")}
log(f"FP32 {100 * acc['fp32']:.2f}%   FP32 with 17-level input/activations {100 * acc['fp32_act_q']:.2f}%")


def boundary_stats(net):
    _, r = net(x_cal, quant="all", record=True)
    st = {"input": level_stats(x_cal, r["C1"], net.Ls[0])}
    for li in range(4):
        st[f"{NAMES[li]}_out"] = level_stats(r[f"h{li}"], r[NAMES[li + 1]], net.Ls[li + 1])
    return st


stats_fp = boundary_stats(model)
log("activation statistics of the teacher (levels at a = 1, calibration images):")
for k, v in stats_fp.items():
    log(fmt_stats(k, v))

progressive = [{"converted": "none (FP32)", "accuracy": acc["fp32"]},
               {"converted": "none, FP32 with 17-level activations", "accuracy": acc["fp32_act_q"]}]
layers, soft_state = [], {}
for li, name in enumerate(NAMES):
    t1 = time.time()
    if tables is not None:
        ls.use(tables[li])                    # this layer's gate table for mapping and reconstruction
    if Ls is not None:
        gd.set_levels(Ls[li])                 # this layer's input levels 0..Ls[li] and its gate table
    shared = li == 4
    src = model
    if a.calib_input == "fp":
        src = ConvertedLeNet(fp)
        src.act_scale = list(model.act_scale)
    D = LayerData(li, src(x_cal, quant="all", record=True, stop_at=li)[name], teacher[name][1])
    M, Y = D.M(), D.Yflat()
    w, b = fp_weight(fp, li, model.in_scale(li))
    bn = fp_bn(fp, li)
    in_ch = [1, 6, 16, None, None][li]
    log(f"\n[{name}] fan-in {w.shape[1]}, {N_OUT[li]} outputs, {M.shape[0]} calibration positions, "
        f"input scale a={model.in_scale(li):g}")
    rec = {"layer": name, "positions": M.shape[0], "in_scale": model.in_scale(li)}
    if a.method == "nearest":
        mom = wm.moments(wm.uniform_probs(w.shape[1]))
        mode = "layer" if shared and a.nearest_scale == "channel" else a.nearest_scale
        s, gates = wm.weight_scale(w, mom, centered=False, mode=mode)
        t = wm.prior_offset(w, b, s, gates, mom)
        if shared:
            s, t = s[:1], t.mean().view(1)
    else:
        P = wm.pooled_probs(wm.level_hist(M), a.hist, in_ch)
        mom = wm.moments(P)
        centered = not shared
        s, gates = wm.weight_scale(w, mom, centered, "channel" if a.channel_scale and not shared else "layer")
        Z = wm.layer_output(M, gates)
        if not a.channel_scale:
            s = s[:1] if shared else s
            t = ((Y.double() - Z.double() * s).mean() if shared else (Y.double() - Z.double() * s).mean(0)).reshape(-1)
        else:
            best = None
            for it in range(a.scale_iters):
                if it:
                    gates = wm.assign(w, s.expand(w.shape[0]), mom, centered)
                    Z = wm.layer_output(M, gates)
                s_new, t = wm.fit_output_scale(Y, Z, shared)
                s = torch.where(s_new.abs() > 1e-8, s_new, s[:s_new.numel()])
                met = wm.layer_metrics(Y, Z.double() * s + t, bn)
                log(f"    scale iter {it + 1}: " + wm.fmt(met, s))
                if best is None or met["nmse_z"] < best[0]:
                    best = (met["nmse_z"], gates, s, t)
            _, gates, s, t = best
        if a.method in ("layer_recon", "soft_recon"):
            wt = tanh_weight(Y, bn) if a.recon_weight == "tanh" else None
            gates, s, t = local_search(M, Y, gates, s, t, shared, a.candidate_fraction, a.recon_iters,
                                       a.recon_sweeps, wt, bn, log)
        if a.method == "soft_recon":
            g0 = gates
            logits, s_soft, t_soft = soft_recon(model.gate(li), D.lev, D.Y, bn, gates, s, t, li, a.recon_steps,
                                                a.recon_lr, a.tau_start, a.tau_end, a.hard_lambda, a.soft_batch,
                                                a.soft_init_logit, a.soft_space, dev, seed=li, log=log)
            soft_state[li] = (logits, s_soft, t_soft)
            gates = logits.argmax(-1).view_as(g0)
            s, t = wm.fit_output_scale(Y, wm.layer_output(M, gates), shared)
            rec["soft_argmax_changes"] = int((gates != g0).sum())
    Z = wm.layer_output(M, gates)
    met = wm.layer_metrics(Y, Z.double() * s + t, bn)
    log(f"  final: " + wm.fmt(met, s))
    model.set_layer(li, s.expand(N_OUT[li]) if not shared else s, t if not shared else t, gates)
    rec.update(met, s_min=float(s.min()), s_max=float(s.max()),
               gate_hist={GATE_NAMES[k]: v for k, v in collections.Counter(gates.flatten().tolist()).most_common()})
    if a.act_calib and li < 4:
        h = model(x_cal, quant="all", record=True, stop_at=li + 1)[f"h{li}"]
        model.act_scale[li], errs = calibrate_act_scale(h, fp, li + 1)
        rec["act_scale"], rec["act_scale_err"] = model.act_scale[li], errs
        log(f"  activation range a={model.act_scale[li]:g}  (next-layer nmse {errs[1.0]:.4f} at a=1 -> "
            f"{errs[model.act_scale[li]]:.4f})")
    if a.progressive_conversion:
        pa = accuracy(model, x_te, y_te, "auto")
        progressive.append({"converted": "+".join(NAMES[:li + 1]), "accuracy": pa, "nmse_z": met["nmse_z"]})
        log(f"  progressive: {'+'.join(NAMES[:li + 1])} converted -> {100 * pa:.2f}%")
    rec["seconds"] = round(time.time() - t1, 1)
    layers.append(rec)

if Ls is not None:
    gd.set_levels(16)
if tables is None:
    acc["cpc_hard"] = accuracy(model, x_te, y_te, "none")
else:
    gd.reset_table()                          # stream tables are defined on the 17 levels only: no cpc_hard
acc["cpc_hard_q"] = accuracy(model, x_te, y_te, "all")
if soft_state:
    acc["mapped_soft"] = accuracy(soft_copy(model, soft_state, a.tau_end), x_te, y_te, "none")
t2 = time.time()
cfg = export_cfg(model)
if Ls is not None:                            # shared-source tables of every layer's length, de Bruijn registers
    tabs, srcs = ls.correlated_tables(Ls)
    ie = ls.integer_eval_table(model, cfg, m0_te, y_te, x_te, tabs, srcs, 0 if a.no_deploy else a.deploy_n)
elif tables is None:
    ie = integer_eval(model, cfg, m0_te, y_te, x_te, deploy=not a.no_deploy)
elif sources is None:                         # ideal: expected counts are not integers, no integer model
    ie = {"exact": None, "deploy": None, "mismatch": {}}
else:
    ie = ls.integer_eval_table(model, cfg, m0_te, y_te, x_te, tables, sources, 0 if a.no_deploy else a.deploy_n)
acc["exact"], acc["deploy"] = ie["exact"], ie["deploy"]
stats_cpc = boundary_stats(model)
log("\nactivation statistics of the converted network (calibration images):")
for k, v in stats_cpc.items():
    log(fmt_stats(k, v))
use = collections.Counter(k for e in cfg["layers"] for k in e["gates"].flatten().tolist())
n_syn = sum(use.values())
pct = lambda v: "-" if v is None else f"{100 * v:.2f}%"
log(f"\n{tag}")
log("  " + "  ".join(f"{k} {pct(acc.get(k))}" for k in
                     ("fp32", "fp32_act_q", "mapped_soft", "cpc_hard", "cpc_hard_q", "exact", "deploy") if k in acc))
log(f"  consistency: {ie['mismatch']}   integer eval {time.time() - t2:.0f}s")
if a.progressive_conversion:
    log("  progressive: " + " | ".join(f"{r['converted']} {100 * r['accuracy']:.2f}%" for r in progressive))
log(f"  gate usage: " + " ".join(f"{GATE_NAMES[k]} {100 * v / n_syn:.1f}%" for k, v in use.most_common()))
log(f"  total {time.time() - t_start:.0f}s")

os.makedirs(a.out_dir, exist_ok=True)
meta = {"tag": tag, "args": vars(a), "stream_lengths": model.Ls, "eval_split": a.eval_split,
        "calibration_images_used": n_used, "labels_used": False,
        "gradient_steps": 5 * a.recon_steps if a.method == "soft_recon" else 0, "accuracy": acc,
        "consistency": ie["mismatch"], "layers": layers, "progressive": progressive if a.progressive_conversion else None,
        "act_scale": model.act_scale, "gate_usage": {GATE_NAMES[k]: v / n_syn for k, v in use.most_common()},
        "activation_stats_fp": stats_fp, "activation_stats_cpc": stats_cpc, "seconds": round(time.time() - t_start, 1)}
if tables is not None:
    meta["streams"] = {"kind": a.streams, "seed": a.stream_seed, "deploy_n": None if sources is None else a.deploy_n,
                       "tables": [{"r": tb["r"], "cm": tb["cm"].tolist(), "n11": tb["n11"].tolist()} for tb in tables],
                       "sources": None if sources is None else [{"A": A.tolist(), "R": R.tolist()} for A, R in sources]}
save_converted(model, os.path.join(a.out_dir, f"{tag}.pt"), meta)
json.dump(meta, open(os.path.join(a.out_dir, f"{tag}.json"), "w"), indent=1)
open(os.path.join(a.out_dir, f"{tag}.log"), "w").write("\n".join(log_lines) + "\n")
print(f"saved {a.out_dir}/{tag}.pt/.json/.log")
