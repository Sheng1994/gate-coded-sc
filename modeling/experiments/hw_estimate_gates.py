"""First-order hardware count for a fully parallel 784->256->10 layer stack, comparing
  (1) Frasser-style two-RNG SC with stored weights (one XNOR + one weight B2S comparator per synapse),
  (2) the weight-free gate design, using the ACTUAL gate distribution of a trained checkpoint.

Deliberately first-order: counts of comparators, 2-input gates, inverters, wires, constants, weight bits, RNGs.
It does NOT estimate LUTs, routing, timing or energy; the APC is identical in both designs and is reported
only as its input count.  Gate simplification rules used:
  TRUE / FALSE    -> constant into the APC (no gate, folds into the APC offset)
  X / Y           -> plain wire;   ~X / ~Y -> inverter
  everything else -> one 2-input gate

    .venv/bin/python experiments/hw_estimate_gates.py --ckpt results/gates/mnist_Gshr_h256_s0_is0.3_lr0.02.pt --source shr
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, torch
from models.gate_layer import GateMLP, GATE_NAMES

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--source", default="shr")
p.add_argument("--hidden", type=int, nargs="+", default=[256]); p.add_argument("--wbits", type=int, default=8)
a = p.parse_args()

m = GateMLP(hidden=tuple(a.hidden), source=a.source)
m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
KIND = {"TRUE": "const", "FALSE": "const", "X": "wire", "Y": "wire", "~X": "inv", "~Y": "inv"}
tot = collections.Counter(); n_syn = 0; n_layers = 0; n_neurons_in = 0
for layer in m.gate_layers():
    g, s = layer.hard_choice()
    n_syn += g.numel(); n_layers += 1; n_neurons_in += layer.in_features
    for k in g.flatten().tolist():
        tot[KIND.get(GATE_NAMES[k], "gate")] += 1
print(f"checkpoint: {a.ckpt}\nsynapses: {n_syn}")
print(f"\n{'item':46s} {'Frasser 2-RNG SC':>18s} {'weight-free gates':>18s}")
rows = [
    ("activation B2S comparators (one per input)", n_neurons_in, n_neurons_in),
    ("RNGs (LFSRs)", 2 * n_layers, n_layers + (n_layers if a.source in ("ind", "mix") else 0)),
    ("weight B2S comparators", n_syn, 0),
    ("stored weight bits", n_syn * a.wbits, 0),
    ("per-synapse 2-input gates", n_syn, tot["gate"]),
    ("per-synapse inverters", 0, tot["inv"]),
    ("per-synapse plain wires", 0, tot["wire"]),
    ("constants folded into APC offset", 0, tot["const"]),
    ("source comparator (R = [U < 0.5])", 0, n_layers),
    ("APC inputs (same in both)", n_syn, n_syn - tot["const"]),
]
for name, f, gnet in rows:
    print(f"{name:46s} {f:18,d} {gnet:18,d}")
print(f"\nfraction of synapses needing a real gate: {tot['gate']/n_syn:.3f}   "
      f"(wires {tot['wire']/n_syn:.3f}, inverters {tot['inv']/n_syn:.3f}, constants {tot['const']/n_syn:.3f})")
print("Note: a hardwired gate needs no configuration storage; a reconfigurable one needs 4 bits (a LUT2).")
