"""FP32 VGG16-BN (CIFAR-10, 93.63%) -> hard shared-source gate VGG16 (CPC), post-training; no FP weight is trained.

    ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method nearest
    ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method activation_aware [--channel_scale]
    ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method layer_recon --progressive_conversion

Same method as experiments/convert_fp_lenet_to_cpc.py (see docs/conversion_design_lenet.md and conversion/vgg.py for
the VGG specifics: ReLU ranges, input normalisation, black padding, two hidden FC gate layers).  Layers are converted in
order on the converted network's own input levels; calibration images come from the CIFAR-10 training set, labels are
never loaded.  Large maps use at most --max_positions output positions (256 images at 32x32).  Every layer also reports
its reconstruction error on --holdout further training images, to show over-fitting.

Accuracies (CIFAR-10 test): fp32_native (teacher as trained), fp32 (black padding: the conversion target), fp32_input_q
(17-level input), fp32_act_q (17-level input and activations with the calibrated ranges), cpc_hard (hard gates,
continuous clipped activations), cpc_hard_q (float simulation of the deployed network), exact (integer thresholds, GPU
ternary-identity runner on every test image), plus cross-checks: the CPU integer closed form (stochastic/
exact_inference_cnn.run_closed) on --n_closed images and the literal clock-by-clock simulator on --n_bit images.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, json, time
import torch
from models.gate_layer import GATE_NAMES
from models.teacher_vgg import DEFAULT_PATH
from experiments.common import get_device
from stochastic.exact_inference import quantize
from stochastic.exact_inference_cnn import run_closed, run_bit
from conversion import weight_mapping as wm
from conversion.gate_dictionary import L, debruijn_sequence
from conversion.vgg import (VGGTeacher, ConvertedVGG, cifar, calibration_images, prepare_fast, run_fast,
                            level_hist_channels, gate_output, fit_scale, metrics, local_search, act_range, fmt, _bc)
from conversion import gate_dictionary as gd, lenet_streams as ls

p = argparse.ArgumentParser()
p.add_argument("--teacher", default=DEFAULT_PATH)
p.add_argument("--method", choices=["nearest", "activation_aware", "layer_recon"], default="layer_recon")
p.add_argument("--channel_scale", action="store_true")
p.add_argument("--scale_iters", type=int, default=3)
p.add_argument("--calib_samples", type=int, default=4096)
p.add_argument("--calib_seed", type=int, default=0)
p.add_argument("--max_positions", type=int, default=1 << 18)
p.add_argument("--holdout", type=int, default=512)
p.add_argument("--recon_iters", type=int, default=3)
p.add_argument("--candidate_fraction", type=float, default=0.1)
p.add_argument("--recon_sweeps", type=int, default=10)
p.add_argument("--act_range", choices=["channel", "layer"], default="channel")
p.add_argument("--progressive_conversion", action="store_true")
p.add_argument("--eval_n", type=int, default=10000)
p.add_argument("--n_closed", type=int, default=100)
p.add_argument("--n_bit", type=int, default=2)
p.add_argument("--streams", choices=["correlated", "db_lfsr", "lfsr_lfsr", "tap0", "tap1", "tap2"], default="correlated",
               help="random sources of every layer (conversion/lenet_streams.py); correlated = the deployed hardware")
p.add_argument("--stream_seed", type=int, default=0, help="seed of the per-layer independent streams")
p.add_argument("--stream_lengths", default=None,
               help="16 comma-separated even lengths: the input stream of conv0..conv12, fc1, fc2, OUT (default 16 each)")
p.add_argument("--gate_set", default=None,
               help="restrict the gates: a name from GATE_SETS or comma-separated gate ids (default all 16)")
p.add_argument("--device", default=None)
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--out_dir", default="results/vgg_conversion/runs")
p.add_argument("--tag", default=None)
a = p.parse_args()
if a.method == "layer_recon":
    a.channel_scale = True
tag = a.tag or (a.method + ("_cs" if a.channel_scale and a.method == "activation_aware" else "")
                + ("_layerrange" if a.act_range == "layer" else "") + f"_n{a.calib_samples}")
if a.streams != "correlated" and not a.tag:
    tag += f"_{a.streams}_s{a.stream_seed}"
Ls = None if a.stream_lengths is None else [int(v) for v in a.stream_lengths.split(",")]
assert Ls is None or (len(Ls) == 16 and a.streams == "correlated"), "--stream_lengths: 16 values, correlated streams"
if Ls is not None and not a.tag:
    tag += "_L" + "-".join(map(str, Ls))
per_layer = Ls is not None and set(Ls) != {L}
# one representative gate per (alpha, beta) class (the constant folds into the thresholds):
# (0,0) FALSE, (1,0) AND, (0,1) X&~Y, (1,1) X, (-1,0) ~X&Y, (-1,1) XOR, (0,-1) NOR, (1,-1) XNOR, (-1,-1) ~X
GATE_SETS = {"c9": [0, 1, 2, 3, 4, 6, 8, 9, 12], "c7": [0, 1, 2, 3, 4, 8, 12], "c5": [0, 1, 2, 4, 8],
             "c5x": [0, 2, 3, 8, 12], "t3": [0, 3, 12], "r3": [0, 2, 8], "b2": [3, 12]}
gate_ids = None if a.gate_set is None else GATE_SETS.get(a.gate_set) or [int(v) for v in a.gate_set.split(",")]
if gate_ids is not None:
    gd.set_gate_set(gate_ids)
    if not a.tag:
        tag += f"_G{a.gate_set}"
dev = get_device(a.device)
torch.manual_seed(0)
t_start = time.time()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


T = VGGTeacher(a.teacher, dev)
x_te, y_te, pix_te = (t[:a.eval_n] for t in cifar(a.data, False))
L0 = L if Ls is None else Ls[0]
m0_te = quantize((1 + x_te) / 2, L0)
assert torch.equal(m0_te, (255 * (2 * torch.arange(L0) + 1) < 2 * L0 * pix_te.long().unsqueeze(-1)).sum(-1)), "input quantiser"
x_cal = calibration_images(a.data, a.calib_samples, a.calib_seed)
x_ho = calibration_images(a.data, a.holdout, a.calib_seed, skip=a.calib_samples)
teacher = ConvertedVGG(T)                       # nothing converted: the FP32 teacher (black padding)
net = ConvertedVGG(T)
if Ls is not None:
    teacher.Ls, net.Ls = list(Ls), list(Ls)
n_used = 0 if a.method == "nearest" else a.calib_samples
tables, sources = ls.tables_for(a.streams, a.stream_seed, len(T.layers)) if a.streams != "correlated" else (None, None)
log(f"{tag}: method={a.method} calibration images={n_used} (labels not used), device={dev}")


def n_images(hw, n):
    return max(1, min(n, a.max_positions // hw))


acc = {"fp32_native": (torch.cat([T.net(x_te[i:i + 500].to(dev)).argmax(1).cpu() for i in range(0, len(x_te), 500)])
                       == y_te).float().mean().item(),
       "fp32": teacher.accuracy(x_te, y_te, "none"), "fp32_input_q": teacher.accuracy(x_te, y_te, "input")}
hw_out = []
for li, e in enumerate(T.layers[:-1]):                      # calibrated ranges of the teacher's activations
    n_l = n_images(4 ** (5 - sum(i < li for i in (1, 3, 6, 9, 12)) ) if e["conv"] else 1, a.calib_samples)
    h = teacher.batched(x_cal[:n_l], quant="none", record="h", stop_at=li + 1)["h"]
    hw_out.append(h[0, 0].numel() if h.dim() == 4 else 1)
    n_next = teacher.Ls[li + 1]
    r = act_range(h, n=n_next)
    teacher.a[li] = r if a.act_range == "channel" else act_range(h.transpose(0, 1).reshape(1, -1, 1, 1)
                                                                 if h.dim() == 4 else h.reshape(-1, 1), n=n_next).expand_as(r).clone()
net.a = [t.clone() for t in teacher.a]
acc["fp32_act_q"] = teacher.accuracy(x_te, y_te, "all")
log("FP32 native {fp32_native:.4f} | black padding {fp32:.4f} | 17-level input {fp32_input_q:.4f} | "
    "17-level input+activations {fp32_act_q:.4f}".format(**acc))

progressive = [{"converted": "none (FP32, black padding)", "accuracy": acc["fp32"]},
               {"converted": "none, 17-level input and activations", "accuracy": acc["fp32_act_q"]}]
layers = []
if tables is not None:
    log(f"streams {a.streams}, seed {a.stream_seed}: per layer r and n11(m), m = 0..16 (deployed: min(m, 8))")
    for tb, e in zip(tables, T.layers):
        log(f"  {e['name']}: r = {tb['r']}, cm(16) = {int(tb['cm'][-1])}, n11 = {[int(v) for v in tb['n11'].tolist()]}")
for li, e in enumerate(T.layers):
    t1 = time.time()
    if tables is not None:
        ls.use(tables[li])                        # this layer's gate table for mapping and reconstruction
    if Ls is not None:
        gd.set_levels(Ls[li])                     # this layer's input levels 0..Ls[li] and its gate table
    shared, conv = e["name"] == "OUT", e["conv"]
    lev_full = None
    rec0 = net.batched(x_cal[:1], quant="all", record=True, stop_at=li)[e["name"]]
    hw = rec0[0, 0].numel() if conv else 1
    n_l = n_images(hw, a.calib_samples)
    lev = net.batched(x_cal[:n_l], quant="all", record=True, stop_at=li)[e["name"]]
    Y = teacher.batched(x_cal[:n_l], quant="none", stop_pre=li)
    w, b = T.weight(li)
    kk = 9 if conv else 1
    vt = net.value_table(li).repeat_interleave(kk, 0)                                    # (n_in, 17)
    log(f"\n[{e['name']}] fan-in {e['n_in']}, {e['n_out']} outputs, {n_l} images x {hw} positions")
    rec = {"layer": e["name"], "images": n_l, "positions": n_l * hw}
    if a.method == "nearest":
        mom = wm.moments(torch.full((e["n_in"], gd.L + 1), 1.0 / (gd.L + 1), device=dev), vt)
        s, gates = wm.weight_scale(w, mom, centered=False, mode="layer")
        t = b + (w * mom["Ex"][None]).sum(1) - s * mom["Ep"][torch.arange(e["n_in"], device=dev)[None], gates].sum(1)
        s, t = (s[:1], t.mean().view(1)) if shared else (s, t)
        Z = gate_output(lev, gates, conv, e["in_ch"])
    else:
        Hc = level_hist_channels(lev, conv)
        P = (Hc / Hc.sum(1, keepdim=True)).repeat_interleave(kk, 0)
        mom = wm.moments(P, vt)
        centered = not shared
        s, gates = wm.weight_scale(w, mom, centered, "channel" if a.channel_scale and not shared else "layer")
        Z = gate_output(lev, gates, conv, e["in_ch"])
        d = (0, 2, 3) if conv else (0,)
        if not a.channel_scale:
            s = s[:1] if shared else s
            t = (Y - Z * _bc(s.expand(e["n_out"]), Y)).mean() .view(1) if shared else (Y - Z * _bc(s, Y)).mean(d)
        else:
            best = None
            for it in range(a.scale_iters):
                if it:
                    gates = wm.assign(w, s.expand(e["n_out"]), mom, centered)
                    Z = gate_output(lev, gates, conv, e["in_ch"])
                s_new, t = fit_scale(Y, Z, shared)
                s = torch.where(s_new.abs() > 1e-8, s_new, s[:s_new.numel()])
                met = metrics(Y, Z * _bc(s.expand(e["n_out"]), Y) + _bc(t.expand(e["n_out"]), Y), e["bn"])
                log(f"    scale iter {it + 1}: " + fmt(met, s))
                if best is None or met["nmse_z"] < best[0]:
                    best = (met["nmse_z"], gates, s, t, Z)
            _, gates, s, t, Z = best
        if a.method == "layer_recon":
            gates, s, t = local_search(lev, Y, gates, s, t, conv, e["in_ch"], shared, a.candidate_fraction,
                                       a.recon_iters, a.recon_sweeps, e["bn"], log)
            Z = gate_output(lev, gates, conv, e["in_ch"])
    n_o = e["n_out"]
    met = metrics(Y, Z * _bc(s.expand(n_o), Y) + _bc(t.expand(n_o), Y), e["bn"])
    net.set_layer(li, gates, s.expand(n_o) if not shared else s, t.expand(n_o) if not shared else t)
    n_h = n_images(hw, a.holdout)
    lev_h = net.batched(x_ho[:n_h], quant="all", record=True, stop_at=li)[e["name"]]
    Y_h = teacher.batched(x_ho[:n_h], quant="none", stop_pre=li)
    met_h = metrics(Y_h, gate_output(lev_h, gates, conv, e["in_ch"]) * _bc(s.expand(n_o), Y_h) + _bc(t.expand(n_o), Y_h), e["bn"])
    log(f"  final: calib {fmt(met, s)} | holdout nmse_z={met_h['nmse_z']:.4f}")
    rec.update({k: v for k, v in met.items()}, holdout_nmse_z=met_h["nmse_z"], s_min=float(s.min()), s_max=float(s.max()),
               gate_hist={GATE_NAMES[k]: v for k, v in collections.Counter(gates.flatten().tolist()).most_common()})
    if not shared:
        if a.method == "nearest":
            bn = e["bn"]
            net.a[li] = (bn.bias + 3 * bn.weight.abs()).clamp(min=1e-3) if bn is not None else torch.ones(n_o, device=dev)
        else:
            n_l2 = n_images(hw, a.calib_samples)
            h = net.batched(x_cal[:n_l2], quant="all", record="h", stop_at=li + 1)["h"]
            n_next = net.Ls[li + 1]
            r = act_range(h, n=n_next)
            net.a[li] = r if a.act_range == "channel" else act_range(
                h.transpose(0, 1).reshape(1, -1, 1, 1) if h.dim() == 4 else h.reshape(-1, 1), n=n_next).expand_as(r).clone()
        rec["act_range_mean"] = float(net.a[li].mean())
    if a.progressive_conversion:
        pa = net.accuracy(x_te, y_te, "auto")
        progressive.append({"converted": f"conv0..{e['name']}" if li else "conv0", "accuracy": pa, "nmse_z": met["nmse_z"]})
        log(f"  progressive: layers 0..{li} converted -> {100 * pa:.2f}%")
    rec["seconds"] = round(time.time() - t1, 1)
    log(f"  [{rec['seconds']}s]")
    layers.append(rec)

if Ls is not None:
    gd.set_levels(L)
if tables is None:
    acc["cpc_hard"] = net.accuracy(x_te, y_te, "none")
else:
    gd.reset_table()                              # stream tables are defined on the 17 levels only: no cpc_hard
acc["cpc_hard_q"] = net.accuracy(x_te, y_te, "all")
t2 = time.time()
cfg = net.export_cfg()
prep = prepare_fast(cfg, dev, tables)
names = [e["name"] for e in T.layers]
mm = {"hardq_vs_exact_levels": 0, "hardq_vs_exact_out_counts": 0, "hardq_vs_exact_predictions": 0}
pred_e = []
with torch.no_grad():
    for i in range(0, len(x_te), 500):
        cnt, lv = run_fast(prep, m0_te[i:i + 500].to(dev), record=True)
        pred_e.append(cnt.argmax(1).cpu())
        logits, rh = net.forward(x_te[i:i + 500].to(dev), quant="all", record=True)
        for li in range(len(lv)):
            mm["hardq_vs_exact_levels"] += int((rh[names[li + 1]] != lv[li]).sum())
        c = ((rh["OUT_u"] + T.layers[-1]["n_in"]) * net.Ls[-1] / 2).round().long()
        mm["hardq_vs_exact_out_counts"] += int((c != cnt).sum())
        mm["hardq_vs_exact_predictions"] += int((logits.argmax(1).cpu() != pred_e[-1]).sum())
pred_e = torch.cat(pred_e)
acc["exact"] = (pred_e == y_te).float().mean().item()
h2 = len(y_te) // 2                               # the length search uses test_a; test_b is never seen by it
acc["exact_test_a"] = (pred_e[:h2] == y_te[:h2]).float().mean().item()
acc["exact_test_b"] = (pred_e[h2:] == y_te[h2:]).float().mean().item()
# cross-checks of the GPU runner: the CPU integer closed form, and the literal clock-by-clock hardware model
# (both assume 16 clocks everywhere; with per-layer lengths only the float-vs-integer check above runs)
if not per_layer:
    rc, pc = run_closed(cfg, m0_te[:a.n_closed]) if tables is None else ls.run_table(cfg, m0_te[:a.n_closed], tables)
    cnt_f, lv_f = run_fast(prep, m0_te[:a.n_closed].to(dev), record=True)
    mm["fast_vs_closed_values"] = int((cnt_f.cpu() != rc["OUT"]["count"]).sum()) + sum(
        int((lv_f[li].cpu().long() != rc[n]["pooled" if "pooled" in rc[n] else "level"]).sum()) for li, n in enumerate(names[:-1]))
    mm["closed_images"] = a.n_closed
    if a.n_bit:
        if tables is None:
            seq = debruijn_sequence()
            rb, pb = run_bit(cfg, m0_te[:a.n_bit], [seq.view(L, 1).expand(L, a.n_bit).contiguous() for _ in names], bchunk=1)
        else:                                         # literal clocks with each layer's own two streams
            rb, pb = ls.run_bit_two(cfg, m0_te[:a.n_bit], sources, bchunk=1)
        mm["bit_vs_closed_values"] = sum(int((rb[n][k] != rc[n][k][:a.n_bit]).sum()) for n in names for k in rb[n] if k in rc[n])
        mm["bit_images"] = a.n_bit
    acc["deploy_subset"] = (pc == y_te[:a.n_closed]).float().mean().item()
log(f"\n{tag}")
log("  " + "  ".join(f"{k} {100 * v:.2f}%" for k, v in acc.items()))
log(f"  consistency: {mm}   [integer checks {time.time() - t2:.0f}s]")
if a.progressive_conversion:
    log("  progressive: " + " | ".join(f"{r['converted']} {100 * r['accuracy']:.2f}" for r in progressive))
use = collections.Counter(k for e in cfg["layers"] for k in e["gates"].flatten().tolist())
assert gate_ids is None or set(use) <= set(gate_ids), f"gates outside the set: {set(use) - set(gate_ids)}"
n_syn = sum(use.values())
log(f"  {n_syn} gate configurations; usage " + " ".join(f"{GATE_NAMES[k]} {100 * v / n_syn:.1f}%" for k, v in use.most_common()))
log(f"  total {time.time() - t_start:.0f}s")
os.makedirs(a.out_dir, exist_ok=True)
meta = {"tag": tag, "args": vars(a), "stream_lengths": net.Ls, "gate_set": gate_ids, "calibration_images_used": n_used, "labels_used": False, "gradient_steps": 0,
        "accuracy": acc, "consistency": mm, "layers": layers,
        "progressive": progressive if a.progressive_conversion else None,
        "gate_usage": {GATE_NAMES[k]: v / n_syn for k, v in use.most_common()}, "seconds": round(time.time() - t_start, 1)}
if tables is not None:
    meta["streams"] = {"kind": a.streams, "seed": a.stream_seed,
                       "tables": [{"r": tb["r"], "cm": tb["cm"].tolist(), "n11": tb["n11"].tolist()} for tb in tables],
                       "sources": [{"A": A.tolist(), "R": R.tolist()} for A, R in sources]}
torch.save({"gates": [g.cpu() for g in net.gates], "A": [None if x is None else x.cpu() for x in net.A],
            "B": [None if x is None else x.cpu() for x in net.B], "a": [x.cpu() for x in net.a], "s_out": net.s_out,
            "affine": net.affine, "meta": meta}, os.path.join(a.out_dir, f"{tag}.pt"))
json.dump(meta, open(os.path.join(a.out_dir, f"{tag}.json"), "w"), indent=1)
open(os.path.join(a.out_dir, f"{tag}.log"), "w").write("\n".join(lines) + "\n")
print(f"saved {a.out_dir}/{tag}.pt/.json/.log")
