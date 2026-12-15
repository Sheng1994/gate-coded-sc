"""Export a converted VGG16 (experiments/convert_fp_vgg16_to_cpc.py) in the completed_cpsnn_vgg16 layout that
vgg_hardware consumes (tools/pack_model.py, sim/gen_fixture.py, tools/deploy_model.sh), without changing the hardware.

    ../.venv/bin/python experiments/build_converted_vgg16.py --ckpt results/vgg_conversion/runs/E_layer_recon.pt \
        --out completed_cpsnn_vgg16_converted

fc1 and fc2 (512 -> 512 with threshold neurons) have no descriptor of their own in vgg_hardware: its only 1x1 layer
is the readout.  Each is written as a 3x3 convolution with padding 1 on the 1x1 map that follows conv12's pool.  The
centre tap carries the FC gate; the 8 other taps always read the padding (level 0) and get gate 0 (FALSE), which adds
0 to the count in every clock, so the counts and the thresholds are exactly the FC layer's.  Checked on every test
image (all counts and levels of both forms), against the existing VGG golden generator (stochastic/
exact_inference_vgg.run_closed) and against the literal clock-by-clock model.  Refuses to overwrite an earlier build.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, copy, json, shutil, time
import numpy as np
import torch
from models.gate_layer import GATE_NAMES, function_label
from models.correlation_synapse import GATE_TT
from models.teacher_vgg import DEFAULT_PATH
from stochastic.gate_streams import maximal_taps
from stochastic.exact_inference import quantize
from stochastic.exact_inference_cnn import run_bit
from stochastic import exact_inference_vgg
from experiments.common import get_device
from conversion.gate_dictionary import L, debruijn_sequence
from conversion.vgg import VGGTeacher, ConvertedVGG, cifar, prepare_fast, run_fast

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--teacher", default=DEFAULT_PATH)
p.add_argument("--out", default="completed_cpsnn_vgg16_converted")
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--n_layers", type=int, default=32, help="images with every layer's levels stored (RTL layer checks)")
p.add_argument("--n_closed", type=int, default=500, help="images re-run through exact_inference_vgg.run_closed")
p.add_argument("--n_bit", type=int, default=2, help="images re-run clock by clock")
a = p.parse_args()
OUT = a.out
for sub in ("model", "data", "results"):
    if os.path.exists(os.path.join(OUT, sub)):
        sys.exit(f"{OUT}/{sub} already exists: refusing to overwrite an earlier build")
t0 = time.time()
dev = get_device()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
T = VGGTeacher(a.teacher, "cpu")
net = ConvertedVGG(T)
for li in range(net.n):
    net.set_layer(li, ck["gates"][li], *ck["affine"][li])
net.a = [x.clone() for x in ck["a"]]
cfg = net.export_cfg()

hw = copy.deepcopy(cfg)                                     # fc1, fc2 -> 3x3 conv on the 1x1 map, centre tap only
for e in hw["layers"]:
    if e["name"] in ("fc1", "fc2"):
        g3 = torch.zeros(e["n_out"], e["n_in"], 3, 3, dtype=torch.long)
        g3[:, :, 1, 1] = e["gates"]
        e.update(gates=g3.reshape(e["n_out"], -1), n_in=e["n_in"] * 9, conv=True, k=3, pad=1, pool=0)

x, lab, pix = cifar(a.data, False)
m0 = quantize((1 + x) / 2, L)
assert torch.equal(m0, (255 * (2 * torch.arange(L) + 1) < 32 * pix.long().unsqueeze(-1)).sum(-1))
pf, ph = prepare_fast(cfg, dev), prepare_fast(hw, dev)
preds, outs, mism = [], [], 0
for i in range(0, len(m0), 500):
    c1, l1 = run_fast(pf, m0[i:i + 500].to(dev), record=True)
    c2, l2 = run_fast(ph, m0[i:i + 500].to(dev), record=True)
    mism += int((c1 != c2).sum()) + sum(int((u.view(-1) != v.view(-1)).sum()) for u, v in zip(l1, l2))
    preds.append(c2.argmax(1).cpu()); outs.append(c2.cpu())
pred, out = torch.cat(preds), torch.cat(outs)
assert mism == 0, f"FC form and 3x3-on-1x1 form differ in {mism} values"
acc = (pred == lab).float().mean().item()

# the existing VGG golden generator on the hardware form, and the literal clock-by-clock model
bad = 0
for i in range(0, a.n_closed, 100):
    rec, pr = exact_inference_vgg.run_closed(hw, m0[i:i + 100], keep=())
    bad += int((rec["OUT"]["count"] != out[i:i + 100]).sum()) + int((pr != pred[i:i + 100]).sum())
rec_l, _ = exact_inference_vgg.run_closed(hw, m0[:a.n_layers], keep=("pooled",))
_, lv = run_fast(ph, m0[:a.n_layers].to(dev), record=True)
names = [e["name"] for e in hw["layers"]]
bad += sum(int((rec_l[n]["pooled"] != lv[li].cpu().long()).sum()) for li, n in enumerate(names[:-1]))
assert bad == 0, f"exact_inference_vgg.run_closed disagrees in {bad} values"
seq = debruijn_sequence()
if a.n_bit:
    rb, _ = run_bit(hw, m0[:a.n_bit], [seq.view(L, 1).expand(L, a.n_bit).contiguous() for _ in names], bchunk=1)
    assert torch.equal(rb["OUT"]["count"], out[:a.n_bit]), "clock-by-clock model disagrees"
print(f"exact accuracy {acc:.4f}; FC form = hardware form on all {len(m0)} images; run_closed equal on {a.n_closed}, "
      f"layer levels on {a.n_layers}; clock by clock equal on {a.n_bit}  [{time.time() - t0:.0f}s]")

for sub in ("model", "data", "results"):
    os.makedirs(os.path.join(OUT, sub))
P = lambda *s: os.path.join(OUT, *s)
usage = collections.Counter()
shapes = {}
for li, e in enumerate(hw["layers"]):
    usage.update(GATE_NAMES[k] for k in e["gates"].flatten().tolist())
    with open(P("model", f"{e['name']}_gates.hex"), "w") as f:
        for row in e["gates"].tolist():
            f.write("".join(f"{v:x}" for v in row) + "\n")
    if "thr" in e:
        with open(P("model", f"{e['name']}_thresholds.csv"), "w") as f:
            f.write("channel,dir," + ",".join(f"T{k}" for k in range(1, L + 1)) + "\n")
            for j in range(e["n_out"]):
                f.write(f"{j},{int(e['dir'][j])}," + ",".join(map(str, e["thr"][j].tolist())) + "\n")
        shapes[e["name"]] = list(rec_l[e["name"]]["pooled"].shape[1:])
with open(P("model", "debruijn_sequence.csv"), "w") as f:
    f.write("clock,state,state_bin,R\n")
    for t in range(L):
        f.write(f"{t},{int(seq[t])},{int(seq[t]):04b},{int(seq[t] < L // 2)}\n")
shutil.copy(a.ckpt, P("model", "checkpoint.pt"))
n_cfg = sum(e["gates"].numel() for e in hw["layers"])
net_json = {
    "name": "CPSNN gate VGG16 (13 conv + fc1 + fc2 + readout), converted post-training from the FP32 CIFAR-10 VGG16-BN",
    "stream_length_L": L,
    "layers": [{"name": e["name"], "type": "conv" if e["conv"] else "fc", "n_in": e["n_in"], "n_out": e["n_out"],
                "kernel": e["k"], "in_channels": e["in_ch"], "padding_level0": e["pad"],
                "pool_after": "2x2 OR" if e["pool"] else None, "neuron": "thresholds" if "thr" in e else "readout argmax",
                "gate_file": f"{e['name']}_gates.hex", "threshold_file": f"{e['name']}_thresholds.csv" if "thr" in e else None,
                "output_shape_after_pool": shapes.get(e["name"]),
                "note": "FC 512->512 written as 3x3 conv on the 1x1 map: centre tap = FC gate, other taps FALSE"
                if e["name"] in ("fc1", "fc2") else None} for e in hw["layers"]],
    "sequence": {"type": "de Bruijn: 4-bit Fibonacci LFSR with NOR zero-state insertion, period 16", "n_bits": 4,
                 "taps": list(maximal_taps(4)[0]), "start_state": 1, "states": seq.tolist()},
    "source": "R(t) = [s(t) < 8]  (= NOT state[3]), shared by every synapse of the layer",
    "input_quantizer": "per colour channel: m0 = #{k in 0..15 : 255*(2k+1) < 32*pixel}, pixel = raw uint8",
    "neuron": "m = #{k : c >= T_k} if dir = +1, #{k : c <= T_k} if dir = -1, per output channel",
    "pooling": "2x2 max-pool = 4-input OR of the B2S bits (exact on levels)",
    "padding": "every conv input padded by 1 with level 0",
    "readout": "prediction = argmax of the OUT counts, lowest index on ties",
    "gates": {str(i): {"name": nm, "truth_table_f00_f01_f10_f11": list(GATE_TT[nm]),
                       "function_of_x_with_shared_source": function_label("shr", nm, 0.5),
                       "fraction_of_gate_configurations": usage[nm] / n_cfg} for i, nm in enumerate(GATE_NAMES)},
    "gate_configurations": n_cfg,
    "accuracy_on_10000_test_images": {"exact_integer": acc},
    "converted_from": {"checkpoint": a.ckpt, "teacher": a.teacher, "conversion": ck["meta"]["tag"],
                       "calibration_images": ck["meta"]["calibration_images_used"], "labels_used": False},
}
json.dump(net_json, open(P("model", "network.json"), "w"), indent=1)
u8 = lambda t: t.numpy().astype(np.uint8)
np.savez_compressed(P("data", "cifar_test_raw.npz"), pixels=pix.numpy(), labels=lab.numpy().astype(np.uint8))
np.savez_compressed(P("data", "golden_all_L16.npz"), label=lab.numpy().astype(np.uint8), seq=u8(seq),
                    r_bits=u8((seq < L // 2).long()), pred=u8(pred), OUT_count=out.numpy().astype(np.uint32))
layers = {"m0": u8(m0[:a.n_layers])}
for n, d in rec_l.items():
    if "pooled" in d:
        layers[f"{n}_pooled"] = u8(d["pooled"])
np.savez_compressed(P("data", f"golden_layers_first{a.n_layers}_L16.npz"), **layers)
json.dump({"accuracy_exact": acc, "fc_form_vs_hardware_form_mismatches": 0, "run_closed_images": a.n_closed,
           "layer_level_images": a.n_layers, "bit_level_images": a.n_bit, "gate_configurations": n_cfg,
           "gate_usage": {k: v / n_cfg for k, v in usage.most_common()}, "seconds": round(time.time() - t0, 1)},
          open(P("results", "build_report.json"), "w"), indent=1)
print(f"written {OUT}  [{time.time() - t0:.0f}s]")
