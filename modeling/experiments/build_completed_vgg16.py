"""Build completed_cpsnn_vgg16/: the shared-source gate VGG16 for CIFAR-10 on the 4-bit de Bruijn sequence
(L = 16), exported for hardware, with goldens.  Refuses to overwrite an earlier build.

    .venv/bin/python experiments/build_completed_vgg16.py --ckpt results/vgg16/<tag>.pt [--out completed_cpsnn_vgg16]

Goldens: prediction and the 10 OUT counts for all 10,000 test images (integer closed form, identical to
the bit-level model as proven on LeNet-5 and re-checked here on the first images), plus every layer's
pooled/output levels for the first --n_layers images (what the RTL testbench checks layer by layer).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, json, shutil, time
import numpy as np
import torch
from torchvision import datasets
from models.gate_vgg import GateVGG
from models.gate_layer import GATE_NAMES, function_label
from models.correlation_synapse import GATE_TT
from stochastic.gate_streams import maximal_taps
from stochastic.exact_inference import quantize, lfsr_states
from stochastic.exact_inference_vgg import export_vgg, run_closed
from stochastic.exact_inference_cnn import cols, pool2, _neuron
from stochastic.exact_inference import LUT, neuron_levels
from experiments.common import cifar_loaders, recalibrate_bn, get_device

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--out", default="completed_cpsnn_vgg16")
p.add_argument("--data", default="../../python_scnn/data")
p.add_argument("--n_layers", type=int, default=32, help="images with every layer's levels stored")
p.add_argument("--n_bit", type=int, default=4, help="images re-run clock by clock on bits as a check")
p.add_argument("--bn_batches", type=int, default=40, help="training batches (256 images) to re-estimate BN statistics under the hard gates before folding thresholds; 0 keeps the checkpoint's statistics")
a = p.parse_args()
OUT, L, NB, START = a.out, 16, 4, 1
for sub in ("model", "data", "results"):
    if os.path.exists(os.path.join(OUT, sub)):
        sys.exit(f"{OUT}/{sub} already exists: refusing to overwrite an earlier build")
t_start = time.time()

model = GateVGG()
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model.eval(); model.set_hard(True)
bn_images = 0
if a.bn_batches:
    dev = get_device()
    tr_plain, _ = cifar_loaders(a.data, 256, augment=False)
    model.to(dev)
    bn_images = recalibrate_bn(model, tr_plain, dev, a.bn_batches)
    model.cpu().eval()
    print(f"BN statistics re-estimated under the hard gates on {bn_images} training images")
cfg = export_vgg(model, L)
taps = list(maximal_taps(NB)[0])
seq = lfsr_states(L, torch.tensor([START]), 0, debruijn=True)[:, 0]
assert sorted(seq.tolist()) == list(range(L))
r_bits = (seq < L // 2).to(torch.uint8)

raw = datasets.CIFAR10(a.data, train=False, download=False)
pix = torch.from_numpy(raw.data).permute(0, 3, 1, 2).contiguous()                    # (10000, 3, 32, 32) uint8
lab = torch.tensor(raw.targets)
_, te = cifar_loaders(a.data, 500)
X = torch.cat([x for x, _ in te])
m0 = quantize((1 + X) / 2, L)
assert torch.equal(m0, (255 * (2 * torch.arange(L) + 1) < 32 * pix.long().unsqueeze(-1)).sum(-1))
with torch.no_grad():
    acc_float = (torch.cat([model(X[i:i + 250]) for i in range(0, 10000, 250)]).argmax(1) == lab).float().mean().item()

# closed form, all 10k: prediction + OUT counts; first n_layers images: every layer's levels
preds, outs = [], []
for b0 in range(0, 10000, 100):
    rec, pr = run_closed(cfg, m0[b0:b0 + 100], keep=())
    preds.append(pr); outs.append(rec["OUT"]["count"])
    print(f"\r closed form {b0 + 100}/10000", end="", flush=True)
print()
pred_c, out_c = torch.cat(preds), torch.cat(outs)
acc_bit = (pred_c == lab).float().mean().item()
rec_l, _ = run_closed(cfg, m0[:a.n_layers], keep=("pooled",))

# literal bit-level re-check on a few images (every synapse reading its truth table, clock by clock)
def run_bit(m0b):
    src = m0b
    for e in cfg["layers"]:
        acc = None
        base = (e["gates"] * 4).view(1, e["n_out"], e["n_in"], 1)
        for t in range(L):
            b = (seq[t] < src).to(torch.uint8)
            if e["conv"]:
                bits, Ho, Wo = cols(b, e["k"], e["pad"])
            else:
                bits = b.flatten(1).unsqueeze(-1)
            R = int(seq[t] < L // 2)
            z = LUT[base + 2 * bits.long().unsqueeze(1) + R]
            apc = z.sum(2, dtype=torch.long)
            acc = apc if acc is None else acc + apc
        if e["conv"]:
            lev = _neuron(acc, e).reshape(-1, e["n_out"], Ho, Wo)
            src = pool2(lev) if e["pool"] else lev
        else:
            return acc[..., 0]
out_b = run_bit(m0[:a.n_bit])
assert torch.equal(out_b, out_c[:a.n_bit]), "bit-level simulation disagrees with the closed form"
print(f"float analytic {acc_float:.4f}   closed form / bit level de Bruijn L={L} {acc_bit:.4f}   ({a.n_bit} images re-run on bits: equal)")

for sub in ("model", "data", "results"):
    os.makedirs(os.path.join(OUT, sub))
P = lambda *x: os.path.join(OUT, *x)
usage = collections.Counter()
shapes = {"input": [3, 32, 32]}
for e in cfg["layers"]:
    usage.update(GATE_NAMES[k] for k in e["gates"].flatten().tolist())
    with open(P("model", f"{e['name']}_gates.hex"), "w") as f:
        for row in e["gates"].tolist():
            f.write("".join(f"{v:x}" for v in row) + "\n")
    if "thr" in e:
        with open(P("model", f"{e['name']}_thresholds.csv"), "w") as f:
            f.write("channel,dir," + ",".join(f"T{k}" for k in range(1, L + 1)) + "\n")
            for j in range(e["n_out"]):
                f.write(f"{j},{int(e['dir'][j])}," + ",".join(map(str, e["thr"][j].tolist())) + "\n")
    if e["conv"]:
        shapes[e["name"]] = list(rec_l[e["name"]]["pooled"].shape[1:])
with open(P("model", "debruijn_sequence.csv"), "w") as f:
    f.write("clock,state,state_bin,R\n")
    for t in range(L):
        f.write(f"{t},{int(seq[t])},{int(seq[t]):04b},{int(r_bits[t])}\n")
shutil.copy(a.ckpt, P("model", "checkpoint.pt"))
n_cfg = sum(e["gates"].numel() for e in cfg["layers"])
net = {
    "name": "CPSNN weight-free shared-source gate VGG16 for CIFAR-10",
    "stream_length_L": L,
    "layers": [{"name": e["name"], "type": "conv" if e["conv"] else "fc", "n_in": e["n_in"], "n_out": e["n_out"],
                "kernel": e["k"], "in_channels": e["in_ch"], "padding_level0": e["pad"],
                "pool_after": "2x2 OR" if e["pool"] else None,
                "neuron": "thresholds" if "thr" in e else "readout argmax",
                "gate_file": f"{e['name']}_gates.hex", "threshold_file": f"{e['name']}_thresholds.csv" if "thr" in e else None,
                "output_shape_after_pool": shapes.get(e["name"])}
               for e in cfg["layers"]],
    "sequence": {"type": "de Bruijn: 4-bit Fibonacci LFSR with NOR zero-state insertion, period 16",
                 "n_bits": NB, "taps": taps, "start_state": START, "states": seq.tolist()},
    "source": "R(t) = [s(t) < 8]  (= NOT state[3]), shared by every synapse of the layer",
    "input_quantizer": "per colour channel: m0 = #{k in 0..15 : 255*(2k+1) < 32*pixel}, pixel = raw uint8",
    "B2S": "X(t) = [s(t) < m]",
    "conv_synapse": "z_(j, n, p)(t) = TT[gate_(j, n)][2*X_(n at position p)(t) + R(t)];  n = (c, ky, kx)",
    "APC": "exact count over the 3x3 patch x in_channels and the 16 clocks",
    "neuron": "m = #{k : c >= T_k} if dir = +1, #{k : c <= T_k} if dir = -1, per output channel",
    "pooling": "2x2 max-pool = 4-input OR of the B2S bits (exact on levels)",
    "padding": "every conv input padded by 1 with level 0",
    "readout": "prediction = argmax of the OUT counts, lowest index on ties",
    "gates": {str(i): {"name": nm, "truth_table_f00_f01_f10_f11": list(GATE_TT[nm]),
                       "function_of_x_with_shared_source": function_label("shr", nm, 0.5),
                       "fraction_of_gate_configurations": usage[nm] / n_cfg} for i, nm in enumerate(GATE_NAMES)},
    "gate_configurations": n_cfg,
    "accuracy_on_10000_test_images": {"closed_form_de_bruijn_L16": acc_bit, "float_analytic_hard_gates": acc_float},
    "bn_statistics": f"re-estimated under the hard gates on {bn_images} training images" if bn_images else "as in the checkpoint",
    "trained_from": {"checkpoint": a.ckpt},
}
json.dump(net, open(P("model", "network.json"), "w"), indent=1)

u8 = lambda t: t.numpy().astype(np.uint8)
np.savez_compressed(P("data", "cifar_test_raw.npz"), pixels=pix.numpy(), labels=lab.numpy().astype(np.uint8))
gold = {"label": lab.numpy().astype(np.uint8), "seq": u8(seq), "r_bits": r_bits.numpy(),
        "pred": u8(pred_c), "OUT_count": out_c.numpy().astype(np.uint32)}
np.savez_compressed(P("data", "golden_all_L16.npz"), **gold)
layers = {"m0": u8(m0[:a.n_layers])}
for name, d in rec_l.items():
    if "pooled" in d:
        layers[f"{name}_pooled"] = u8(d["pooled"])
np.savez_compressed(P("data", f"golden_layers_first{a.n_layers}_L16.npz"), **layers)
sizes = {f: os.path.getsize(P("data", f)) for f in sorted(os.listdir(P("data")))}
json.dump({"accuracy_closed_form": acc_bit, "accuracy_float_analytic": acc_float, "bit_level_images_checked": a.n_bit,
           "gate_usage": {k: v / n_cfg for k, v in usage.most_common()}, "data_file_bytes": sizes,
           "seconds": round(time.time() - t_start, 1)}, open(P("results", "build_report.json"), "w"), indent=1)
print("written:", sizes, f"[{time.time() - t_start:.0f}s]")
