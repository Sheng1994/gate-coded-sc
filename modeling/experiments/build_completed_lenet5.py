"""Build completed_cpsnn_lenet5/: the finished weight-free shared-source gate LeNet-5 for MNIST on a 4-bit
de Bruijn sequence (L = 16 clocks per layer), with bit-level data.  Refuses to overwrite an earlier build.

    .venv/bin/python experiments/build_completed_lenet5.py [--ckpt ...]
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, json, shutil, time
import numpy as np
import torch
from torchvision import datasets
from models.gate_conv import GateLeNet5
from models.gate_layer import GATE_NAMES, function_label
from models.correlation_synapse import GATE_TT
from stochastic.gate_streams import maximal_taps
from stochastic.exact_inference import quantize, lfsr_states
from stochastic.exact_inference_cnn import export_lenet5, run_closed, run_bit
from experiments.common import mnist_loaders

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="results/lenet5/mnist_Gshr_lenet5_s0_hft3_is0.3_lr0.02.pt")
p.add_argument("--float_ref", default="results/lenet5/mnist_float_lenet5_s0.json")
p.add_argument("--out", default="completed_cpsnn_lenet5")
a = p.parse_args()
OUT, L, NB, START, N_CLOCK, N_TRACE = a.out, 16, 4, 1, 100, 10
for sub in ("model", "data", "results"):
    if os.path.exists(os.path.join(OUT, sub)):
        sys.exit(f"{OUT}/{sub} already exists: refusing to overwrite an earlier build")
t_start = time.time()

model = GateLeNet5()
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model.eval(); model.set_hard(True)
cfg = export_lenet5(model, L)
taps = list(maximal_taps(NB)[0])
seq = lfsr_states(L, torch.tensor([START]), 0, debruijn=True)[:, 0]
assert sorted(seq.tolist()) == list(range(L))
r_bits = (seq < L // 2).to(torch.uint8)

raw = datasets.MNIST("./data", train=False, download=False)
pix, lab = raw.data, raw.targets                                                     # (10000, 28, 28) uint8
_, te = mnist_loaders("./data", 1000)
X = torch.cat([x for x, _ in te])
assert torch.equal(torch.cat([y for _, y in te]), lab)
m0 = quantize((1 + X[:, 0]) / 2, L)
assert torch.equal(m0, (255 * (2 * torch.arange(L) + 1) < 32 * pix.long().unsqueeze(-1)).sum(-1))
with torch.no_grad():
    acc_float = (torch.cat([model(X[i:i + 1000]) for i in range(0, 10000, 1000)]).argmax(1) == lab).float().mean().item()

# integer closed form, full period (all 10k) and plain LFSR (reference number)
rec_c, pred_c = run_closed(cfg, m0)
g = torch.Generator().manual_seed(0)
_, pred_lfsr = run_closed(cfg, m0, [torch.randint(1, L, (10000,), generator=g) for _ in cfg["layers"]])

# literal bit-level simulation with the de Bruijn sequence, every image; must equal the closed form
seqs = lambda n: [seq.view(-1, 1).expand(L, n).contiguous() for _ in cfg["layers"]]
rec_b, pred_b = {}, []
for b0 in range(0, 10000, 400):
    r, pr = run_bit(cfg, m0[b0:b0 + 400], seqs(min(400, 10000 - b0)))
    for name, d in r.items():
        rec_b.setdefault(name, collections.defaultdict(list))
        for k, v in d.items():
            rec_b[name][k].append(v)
    pred_b.append(pr)
rec_b = {n: {k: torch.cat(v) for k, v in d.items()} for n, d in rec_b.items()}
pred_b = torch.cat(pred_b)
mism = sum(int((rec_b[n][k] != rec_c[n][k]).sum()) for n in rec_c for k in rec_c[n] if k in rec_b[n])
mism += int((pred_b != pred_c).sum())
assert mism == 0, f"bit-level simulation disagrees with the closed form in {mism} values"
acc_bit = (pred_b == lab).float().mean().item()
print(f"float analytic {acc_float:.4f}   bit-level de Bruijn L={L} {acc_bit:.4f}   plain LFSR {((pred_lfsr == lab).float().mean()):.4f}")

rc, _ = run_bit(cfg, m0[:N_CLOCK], seqs(N_CLOCK), record_clock=True)
rs, _ = run_bit(cfg, m0[:N_TRACE], seqs(N_TRACE), record_synapse=True)

# ---- model/
for sub in ("model", "data", "results"):
    os.makedirs(os.path.join(OUT, sub))
P = lambda *x: os.path.join(OUT, *x)
usage = collections.Counter()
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
with open(P("model", "debruijn_sequence.csv"), "w") as f:
    f.write("clock,state,state_bin,R\n")
    for t in range(L):
        f.write(f"{t},{int(seq[t])},{int(seq[t]):04b},{int(r_bits[t])}\n")
shutil.copy(a.ckpt, P("model", "checkpoint.pt"))
n_cfg = sum(e["gates"].numel() for e in cfg["layers"])
float_ref = json.load(open(a.float_ref))["epochs"][-1]["val_acc_soft"] if os.path.exists(a.float_ref) else None
net = {
    "name": "CPSNN weight-free shared-source gate LeNet-5 for MNIST",
    "stream_length_L": L,
    "layers": [{"name": e["name"], "type": "conv" if e["conv"] else "fc", "n_in": e["n_in"], "n_out": e["n_out"],
                "kernel": e["k"] if e["conv"] else None, "in_channels": e["in_ch"],
                "padding_level0": e["pad"], "pool_after": "2x2 OR" if e["pool"] else None,
                "neuron": "thresholds" if "thr" in e else "readout argmax",
                "gate_file": f"{e['name']}_gates.hex", "threshold_file": f"{e['name']}_thresholds.csv" if "thr" in e else None}
               for e in cfg["layers"]],
    "shapes": {"input": [1, 28, 28], "C1": [6, 28, 28], "pool1": [6, 14, 14], "C3": [16, 10, 10], "pool2": [16, 5, 5],
               "C5": [120], "F6": [84], "OUT": [10]},
    "sequence": {"type": "de Bruijn: 4-bit Fibonacci LFSR with NOR zero-state insertion, period 16",
                 "n_bits": NB, "taps": taps, "start_state": START, "states": seq.tolist(),
                 "update": "fb = XOR over taps of state[tap-1], then XOR NOR(state[n-2:0]);  state <= {state[n-2:0], fb}"},
    "source": "R(t) = [s(t) < 8]  (= NOT state[3]), shared by every synapse of the layer",
    "input_quantizer": "m0 = #{k in 0..15 : 255*(2k+1) < 32*pixel},  pixel = raw uint8, m0 in 0..16",
    "B2S": "X(t) = [s(t) < m]",
    "conv_synapse": "z_(j, n, p)(t) = TT[gate_(j, n)][2*X_(n at position p)(t) + R(t)];  n = (c, ky, kx), p = (y, x) row-major",
    "fc_synapse": "z_(j, i)(t) = TT[gate_(j, i)][2*X_i(t) + R(t)]",
    "APC": "exact count over the patch or fan-in and the 16 clocks",
    "neuron": "m = #{k : c >= T_k} if dir = +1, #{k : c <= T_k} if dir = -1, per output channel",
    "pooling": "2x2 max-pool = 4-input OR of the B2S bits (exact: OR of [s < m_k] = [s < max m_k])",
    "padding": "C1 input padded by 2 with level 0 (all-zero streams)",
    "readout": "prediction = argmax of the OUT counts, lowest index on ties",
    "gates": {str(i): {"name": nm, "truth_table_f00_f01_f10_f11": list(GATE_TT[nm]),
                       "function_of_x_with_shared_source": function_label("shr", nm, 0.5),
                       "fraction_of_gate_configurations": usage[nm] / n_cfg} for i, nm in enumerate(GATE_NAMES)},
    "gate_configurations": n_cfg,
    "accuracy_on_10000_test_images": {"bit_level_de_bruijn_L16": acc_bit, "float_analytic_hard_gates": acc_float,
                                       "plain_4bit_lfsr_L16": (pred_lfsr == lab).float().mean().item(),
                                       "real_weight_lenet5_reference": float_ref},
    "trained_from": {"checkpoint": a.ckpt,
                     "command": ".venv/bin/python experiments/train_gate_lenet5.py --epochs 15 --hard_ft 3"},
}
json.dump(net, open(P("model", "network.json"), "w"), indent=1)

# ---- data/
pk = lambda t: np.packbits(t.numpy().astype(np.uint8), axis=-1, bitorder="big")
u16 = lambda t: t.numpy().astype(np.uint16)
u8 = lambda t: t.numpy().astype(np.uint8)
np.savez_compressed(P("data", "mnist_test_raw.npz"), pixels=pix.numpy(), labels=lab.numpy().astype(np.uint8))
xb = (seq.view(1, L, 1, 1) < m0.unsqueeze(1)).permute(0, 2, 3, 1)                      # (N, 28, 28, L)
gold = {"label": lab.numpy().astype(np.uint8), "seq": u8(seq), "r_bits": r_bits.numpy(), "m0": u8(m0),
        "x_bits": pk(xb), "pred": u8(pred_b)}
for n, d in rec_b.items():
    gold[f"{n}_count"] = u16(d["count"])
    for k in ("level", "pooled"):
        if k in d:
            gold[f"{n}_{k}"] = u8(d[k])
np.savez_compressed(P("data", "golden_all_L16.npz"), **gold)
clk = {}
for n, d in rc.items():
    ib = d["in_bits"]                                                                   # (N, L, *in shape)
    clk[f"{n}_in_bits"] = pk(ib.permute(0, *range(2, ib.dim()), 1))                     # clock axis last, packed
    clk[f"{n}_apc"] = u16(d["apc"])                                                     # (N, L, *out shape)
np.savez_compressed(P("data", "golden_per_clock_first100_L16.npz"), **clk)
syn = {}
for n, d in rs.items():
    z = d["synapse_bits"]                                                               # (N, L, out, n, P)
    syn[f"{n}_z"] = pk(z.permute(0, 1, 2, 4, 3))                                        # (N, L, out, P, ceil(n/8))
np.savez_compressed(P("data", "synapse_trace_first10_L16.npz"), **syn)
sizes = {f: os.path.getsize(P("data", f)) for f in sorted(os.listdir(P("data")))}
json.dump({"accuracy_bit_level": acc_bit, "accuracy_float_analytic": acc_float, "closed_form_mismatches": 0,
           "gate_usage": {k: v / n_cfg for k, v in usage.most_common()}, "data_file_bytes": sizes,
           "seconds": round(time.time() - t_start, 1)}, open(P("results", "build_report.json"), "w"), indent=1)
print("written:", sizes, f"[{time.time() - t_start:.0f}s]")
