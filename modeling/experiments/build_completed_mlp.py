"""Build completed_cpsnn_mlp/: the finished MNIST 784-256-10 shared-source gate network running on a 4-bit
de Bruijn sequence (L = 16 clocks), with all bit-level data.  Refuses to overwrite an earlier build.

    .venv/bin/python experiments/build_completed_mlp.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collections, json, shutil, time
import numpy as np
import torch
from torchvision import datasets
from models.gate_layer import GateMLP, GATE_NAMES, function_label
from models.correlation_synapse import GATE_TT
from stochastic.gate_streams import maximal_taps
from stochastic.exact_inference import export_config, quantize, neuron_levels, closed_form_layer, lfsr_states, LUT
from experiments.common import mnist_loaders

CKPT = "results/gates/mnist_Gshr_h256_s0_hft3_is0.3_lr0.02.pt"
OUT = "completed_cpsnn_mlp"
L, NB, START, N_TRACE = 16, 4, 1, 10
for sub in ("model", "data", "results"):
    if os.path.exists(os.path.join(OUT, sub)):
        sys.exit(f"{OUT}/{sub} already exists: refusing to overwrite an earlier build")
t_start = time.time()

# ---- network and sequence
model = GateMLP(source="shr")
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval(); model.set_hard(True)
cfg = export_config(model, L)
g0, g1 = cfg["layers"][0]["gates"], cfg["layers"][1]["gates"]
thr, direction = cfg["layers"][0]["thr"], cfg["layers"][0]["dir"]
taps = list(maximal_taps(NB)[0])
seq = lfsr_states(L, torch.tensor([START]), 0, debruijn=True)[:, 0]
assert sorted(seq.tolist()) == list(range(L)), "de Bruijn sequence must visit every state once"
r_bits = (seq < L // 2).to(torch.uint8)

# ---- test set: raw pixels and the normalised tensors the model was trained on
raw = datasets.MNIST("./data", train=False, download=False)
pix, lab = raw.data.view(-1, 784), raw.targets
_, te = mnist_loaders("./data", 1000)
X = torch.cat([x for x, _ in te]).flatten(1)
assert torch.equal(torch.cat([y for _, y in te]), lab)
m0 = quantize((1 + X) / 2, L)
m0_int = (255 * (2 * torch.arange(L) + 1) < 32 * pix.long().unsqueeze(-1)).sum(-1)
assert torch.equal(m0, m0_int), "integer pixel quantiser must equal the float one"
with torch.no_grad():
    acc_float = (torch.cat([model(X[i:i + 1000]) for i in range(0, 10000, 1000)]).argmax(1) == lab).float().mean().item()


def layer_trace(m, gates, keep_z):
    """Literal bit-level layer: every clock, every synapse reads its own 4-bit gate's LUT on the actual bits."""
    B, n_in = m.shape
    apc = torch.zeros(B, L, gates.shape[0], dtype=torch.int32)
    xb = torch.zeros(B, n_in, L, dtype=torch.uint8)
    zs = []
    base = (gates * 4).unsqueeze(0)
    for t in range(L):
        Xt = seq[t] < m
        z = LUT[base + 2 * Xt.long().unsqueeze(1) + int(r_bits[t])]
        apc[:, t] = z.sum(-1, dtype=torch.int32)
        xb[:, :, t] = Xt
        if keep_z:
            zs.append(z.clone())
    return apc, xb, (torch.stack(zs, 1) if keep_z else None)


store = collections.defaultdict(list)
trace = {}
chunks = [(0, N_TRACE)] + [(b, min(b + 50, 10000)) for b in range(N_TRACE, 10000, 50)]
for b0, b1 in chunks:
    mb = m0[b0:b1]
    keep = b0 < N_TRACE
    apc0, xb, z0 = layer_trace(mb, g0, keep)
    c0 = apc0.sum(1).long()
    m1 = neuron_levels(c0, thr, direction)
    apc1, hb, z1 = layer_trace(m1, g1, keep)
    c1 = apc1.sum(1).long()
    assert torch.equal(c0, closed_form_layer(mb, g0, L)) and torch.equal(c1, closed_form_layer(m1, g1, L)), \
        "bit-level counts disagree with the integer closed form"
    if keep:
        trace = {"z0": z0, "z1": z1, "m0": mb, "m1": m1}
    for k, v in dict(apc0=apc0, xb=xb, c0=c0, m1=m1, hb=hb, apc1=apc1, c1=c1, pred=c1.argmax(1)).items():
        store[k].append(v)
S = {k: torch.cat(v) for k, v in store.items()}
acc_bit = (S["pred"] == lab).float().mean().item()
print(f"float analytic {acc_float:.4f}   bit-level de Bruijn L={L} {acc_bit:.4f}   (all counts equal the closed form)")

# ---- write model/
os.makedirs(os.path.join(OUT, "model")); os.makedirs(os.path.join(OUT, "data")); os.makedirs(os.path.join(OUT, "results"))
P = lambda *a: os.path.join(OUT, *a)
for li, g in enumerate([g0, g1]):
    with open(P("model", f"layer{li}_gates.hex"), "w") as f:
        for row in g.tolist():
            f.write("".join(f"{v:x}" for v in row) + "\n")
with open(P("model", "layer0_thresholds.csv"), "w") as f:
    f.write("neuron,dir," + ",".join(f"T{k}" for k in range(1, L + 1)) + "\n")
    for j in range(thr.shape[0]):
        f.write(f"{j},{int(direction[j])}," + ",".join(map(str, thr[j].tolist())) + "\n")
with open(P("model", "debruijn_sequence.csv"), "w") as f:
    f.write("clock,state,state_bin,R\n")
    for t in range(L):
        f.write(f"{t},{int(seq[t])},{int(seq[t]):04b},{int(r_bits[t])}\n")
shutil.copy(CKPT, P("model", "checkpoint.pt"))
usage = collections.Counter()
for g in (g0, g1):
    usage.update(GATE_NAMES[k] for k in g.flatten().tolist())
n_syn = g0.numel() + g1.numel()
net = {
    "name": "CPSNN weight-free shared-source gate MLP for MNIST",
    "architecture": [784, 256, 10],
    "stream_length_L": L,
    "sequence": {"type": "de Bruijn: 4-bit Fibonacci LFSR with NOR zero-state insertion, period 16",
                 "n_bits": NB, "taps": taps, "start_state": START, "states": seq.tolist(),
                 "update": "fb = XOR over taps of state[tap-1], then XOR NOR(state[n-2:0]);  state <= {state[n-2:0], fb}",
                 "note": "any full-period sequence (e.g. a 4-bit counter) gives identical counts; this one is the requested de Bruijn"},
    "source": "R(t) = [s(t) < 8]  (probability 1/2, from the same state as the activations)",
    "input_quantizer": "m0 = #{k in 0..15 : 255*(2k+1) < 32*pixel},  pixel = raw uint8 MNIST value, m0 in 0..16",
    "B2S": "X_i(t) = [s(t) < m_i]",
    "synapse": "z_ij(t) = TT[gate_ij][2*X_i(t) + R(t)]",
    "APC": "exact counter; c_j = sum over t = 0..15 and over the fan-in of z_ij(t)",
    "hidden_neuron": "m_j = #{k : c_j >= T_jk} if dir = +1, #{k : c_j <= T_jk} if dir = -1  (layer0_thresholds.csv)",
    "readout": "prediction = argmax_j c_j of the output layer, lowest index on ties",
    "gates": {str(i): {"name": nm, "truth_table_f00_f01_f10_f11": list(GATE_TT[nm]),
                       "function_of_x_with_shared_source": function_label("shr", nm, 0.5),
                       "fraction_of_synapses": usage[nm] / n_syn} for i, nm in enumerate(GATE_NAMES)},
    "accuracy_on_10000_test_images": {"bit_level_de_bruijn_L16": acc_bit, "float_analytic_hard_gates": acc_float},
    "trained_from": {"checkpoint": CKPT,
                     "command": ".venv/bin/python experiments/train_gates.py --source shr --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02"},
}
json.dump(net, open(P("model", "network.json"), "w"), indent=1)

# ---- write data/
pk = lambda a: np.packbits(a.numpy().astype(np.uint8), axis=-1, bitorder="big")
np.savez_compressed(P("data", "mnist_test_raw.npz"), pixels=pix.numpy(), labels=lab.numpy().astype(np.uint8))
np.savez_compressed(P("data", "golden_bitlevel_L16.npz"),
                    label=lab.numpy().astype(np.uint8), seq=seq.numpy().astype(np.uint8), r_bits=r_bits.numpy(),
                    m0=m0.numpy().astype(np.uint8), x_bits=pk(S["xb"]),
                    apc0=S["apc0"].numpy().astype(np.uint16), c0=S["c0"].numpy().astype(np.uint16),
                    m1=S["m1"].numpy().astype(np.uint8), h_bits=pk(S["hb"]),
                    apc1=S["apc1"].numpy().astype(np.uint16), c1=S["c1"].numpy().astype(np.uint16),
                    pred=S["pred"].numpy().astype(np.uint8))
np.savez_compressed(P("data", "synapse_trace_first10_L16.npz"),
                    z0=pk(trace["z0"]), z1=pk(trace["z1"]),
                    m0=trace["m0"].numpy().astype(np.uint8), m1=trace["m1"].numpy().astype(np.uint8))
sizes = {f: os.path.getsize(P("data", f)) for f in sorted(os.listdir(P("data")))}
json.dump({"accuracy_bit_level": acc_bit, "accuracy_float_analytic": acc_float, "closed_form_mismatches": 0,
           "gate_usage": dict(usage.most_common()), "data_file_bytes": sizes, "seconds": round(time.time() - t_start, 1)},
          open(P("results", "build_report.json"), "w"), indent=1)
print("written:", sizes, f"[{time.time() - t_start:.0f}s]")
