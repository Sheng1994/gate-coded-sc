"""Re-run the standalone reference model from the raw test images and check every value stored in ../data/
bit for bit.  numpy only.

    python verify.py            # all 10000 test images (about a minute or two)
    python verify.py --n 500
"""
import argparse
import os
import time
import numpy as np
from cpsnn_mlp_ref import load_model, infer, HERE

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=10000)
p.add_argument("--batch", type=int, default=100)
a = p.parse_args()
D = os.path.join(HERE, "..", "data")
net = load_model()
raw = np.load(os.path.join(D, "mnist_test_raw.npz"))
gold = np.load(os.path.join(D, "golden_bitlevel_L16.npz"))
trace = np.load(os.path.join(D, "synapse_trace_first10_L16.npz"))
L = net["L"]
unpack = lambda arr, count: np.unpackbits(arr, axis=-1, count=count, bitorder="big")
assert np.array_equal(gold["seq"], net["seq"]) and np.array_equal(gold["r_bits"], (net["seq"] < L // 2).astype(np.uint8))

fields = ["m0", "x_bits", "apc0", "c0", "m1", "h_bits", "apc1", "c1", "pred"]
bad = dict.fromkeys(fields, 0)
checked = dict.fromkeys(fields, 0)
preds = []
t0 = time.time()
for b0 in range(0, a.n, a.batch):
    b1 = min(b0 + a.batch, a.n)
    out = infer(net, raw["pixels"][b0:b1])
    ref = {k: gold[k][b0:b1] for k in fields}
    ref["x_bits"] = unpack(ref["x_bits"], L)
    ref["h_bits"] = unpack(ref["h_bits"], L)
    for k in fields:
        bad[k] += int((out[k].astype(np.int64) != ref[k].astype(np.int64)).sum())
        checked[k] += ref[k].size
    preds.append(out["pred"])
pred = np.concatenate(preds)
acc = float((pred == raw["labels"][:a.n]).mean())

out = infer(net, raw["pixels"][:10], keep_bits=True)
z0 = unpack(trace["z0"], out["z0"].shape[-1])
z1 = unpack(trace["z1"], out["z1"].shape[-1])
bad["synapse_bits_layer0"] = int((out["z0"] != z0).sum()); checked["synapse_bits_layer0"] = z0.size
bad["synapse_bits_layer1"] = int((out["z1"] != z1).sum()); checked["synapse_bits_layer1"] = z1.size

print(f"images checked: {a.n}   accuracy of the reference model: {acc:.4f}   "
      f"(network.json says {net['cfg']['accuracy_on_10000_test_images']['bit_level_de_bruijn_L16']:.4f} on 10000)")
print(f"{'field':22s} {'values checked':>15s} {'mismatches':>11s}")
for k in checked:
    print(f"{k:22s} {checked[k]:15,d} {bad[k]:11d}")
total = sum(bad.values())
print(f"TOTAL MISMATCHES: {total}   [{time.time() - t0:.0f}s]")
raise SystemExit(0 if total == 0 else 1)
