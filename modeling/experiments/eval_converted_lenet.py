"""Evaluate a converted CPC LeNet-5 checkpoint, and optionally export it in the hardware model format.

    .venv/bin/python experiments/eval_converted_lenet.py --ckpt results/lenet_conversion/runs/E_layer_recon.pt
    .venv/bin/python experiments/eval_converted_lenet.py --ckpt ... --export_dir results/lenet_conversion/export_E --deploy ref

--deploy bit   literal clock-by-clock simulator (stochastic/exact_inference_cnn.run_bit), de Bruijn sequence
--deploy ref   additionally runs the exported files through completed_cpsnn_lenet5/reference/cpsnn_lenet5_ref.py, the
               numpy bit-level model the board goldens come from, from raw pixels (needs --export_dir; ~2 min for 10k)
--export_dir   writes model/{C1,C3,C5,F6,OUT}_gates.hex, *_thresholds.csv, network.json, debruijn_sequence.csv in the
               completed_cpsnn_lenet5 layout, which lenet_hardware/tools/pack_model.py loads (runtime-loaded gates, so
               the existing bitstream can run it).  Refuses to overwrite.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json
import numpy as np
import torch
from models.gate_layer import GATE_NAMES, function_label
from models.correlation_synapse import GATE_TT
from stochastic.gate_streams import maximal_taps
from conversion.lenet import (ConvertedLeNet, load_fp, load_converted, mnist, to_level, accuracy, export_cfg,
                              integer_eval)
from stochastic.exact_inference_cnn import run_closed
from conversion.gate_dictionary import L, debruijn_sequence, ROOT

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--fp_ckpt", default="results/lenet5/mnist_float_lenet5_s0.pt")
p.add_argument("--n", type=int, default=10000)
p.add_argument("--deploy", choices=["none", "bit", "ref"], default="bit")
p.add_argument("--export_dir", default=None)
p.add_argument("--data", default="./data")
a = p.parse_args()

fp = load_fp(a.fp_ckpt)
model, meta = load_converted(a.ckpt, fp)
x, y, pix = (t[:a.n] for t in mnist(a.data, False))
m0 = to_level(x)[:, 0]
acc = {"fp32": accuracy(ConvertedLeNet(fp), x, y, "none"), "cpc_hard": accuracy(model, x, y, "none"),
       "cpc_hard_q": accuracy(model, x, y, "all")}
cfg = export_cfg(model)
ie = integer_eval(model, cfg, m0, y, x, deploy=a.deploy != "none")
acc.update(exact=ie["exact"], deploy=ie["deploy"])
print(f"{meta['tag']}: " + "  ".join(f"{k} {100 * v:.2f}%" for k, v in acc.items() if v is not None))
print(f"consistency: {ie['mismatch']}")

if a.export_dir:
    md = os.path.join(a.export_dir, "model")
    if os.path.exists(md):
        sys.exit(f"{md} already exists: refusing to overwrite")
    os.makedirs(md)
    seq = debruijn_sequence()
    for e in cfg["layers"]:
        with open(os.path.join(md, f"{e['name']}_gates.hex"), "w") as f:
            for row in e["gates"].tolist():
                f.write("".join(f"{v:x}" for v in row) + "\n")
        if "thr" in e:
            with open(os.path.join(md, f"{e['name']}_thresholds.csv"), "w") as f:
                f.write("channel,dir," + ",".join(f"T{k}" for k in range(1, L + 1)) + "\n")
                for j in range(e["n_out"]):
                    f.write(f"{j},{int(e['dir'][j])}," + ",".join(map(str, e["thr"][j].tolist())) + "\n")
    with open(os.path.join(md, "debruijn_sequence.csv"), "w") as f:
        f.write("clock,state,state_bin,R\n")
        for t in range(L):
            f.write(f"{t},{int(seq[t])},{int(seq[t]):04b},{int(seq[t] < L // 2)}\n")
    net = {"name": f"CPSNN gate LeNet-5 converted post-training from an FP32 LeNet-5 ({meta['tag']})",
           "stream_length_L": L,
           "layers": [{"name": e["name"], "type": "conv" if e["conv"] else "fc", "n_in": e["n_in"], "n_out": e["n_out"],
                       "kernel": e["k"] if e["conv"] else None, "in_channels": e["in_ch"], "padding_level0": e["pad"],
                       "pool_after": "2x2 OR" if e["pool"] else None,
                       "neuron": "thresholds" if "thr" in e else "readout argmax", "gate_file": f"{e['name']}_gates.hex",
                       "threshold_file": f"{e['name']}_thresholds.csv" if "thr" in e else None} for e in cfg["layers"]],
           "sequence": {"type": "de Bruijn: 4-bit Fibonacci LFSR with NOR zero-state insertion, period 16", "n_bits": 4,
                        "taps": list(maximal_taps(4)[0]), "start_state": 1, "states": seq.tolist()},
           "gates": {str(i): {"name": nm, "truth_table_f00_f01_f10_f11": list(GATE_TT[nm]),
                              "function_of_x_with_shared_source": function_label("shr", nm, 0.5)}
                     for i, nm in enumerate(GATE_NAMES)},
           "accuracy_on_test_images": acc, "conversion": {k: meta[k] for k in ("tag", "args", "calibration_images_used",
                                                                                "labels_used", "act_scale")}}
    json.dump(net, open(os.path.join(md, "network.json"), "w"), indent=1)
    print(f"exported {md}")

if a.deploy == "ref":
    assert a.export_dir, "--deploy ref reads the exported files"
    sys.path.insert(0, os.path.join(ROOT, "completed_cpsnn_lenet5", "reference"))
    import cpsnn_lenet5_ref as ref
    net = ref.load_model(os.path.join(a.export_dir, "model"))
    preds, bad = [], 0
    for i in range(0, len(pix), 500):
        out = ref.infer(net, pix[i:i + 500].numpy())
        rc, _ = run_closed(cfg, m0[i:i + 500])
        for nm in rc:
            for k in ("count", "level"):
                if k in rc[nm]:
                    bad += int((torch.from_numpy(out[f"{nm}_{k}"].astype(np.int64)) != rc[nm][k]).sum())
        preds.append(out["pred"])
    acc_ref = float((np.concatenate(preds) == y.numpy()).mean())
    print(f"numpy reference from raw pixels and the exported files: {100 * acc_ref:.2f}%   "
          f"count/level mismatches vs exact: {bad}")
