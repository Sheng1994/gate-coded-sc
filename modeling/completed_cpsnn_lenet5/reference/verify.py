"""Re-run the standalone reference model from the raw test images and check every value stored in ../data/
bit for bit.  numpy only.

    python verify.py              # all 10000 images (a few minutes)
    python verify.py --n 1000
"""
import argparse
import os
import time
import numpy as np
from cpsnn_lenet5_ref import load_model, infer, HERE

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=10000)
p.add_argument("--batch", type=int, default=50)
a = p.parse_args()
D = os.path.join(HERE, "..", "data")
net = load_model()
L = net["L"]
raw = np.load(os.path.join(D, "mnist_test_raw.npz"))
gold = np.load(os.path.join(D, "golden_all_L16.npz"))
clk = np.load(os.path.join(D, "golden_per_clock_first100_L16.npz"))
syn = np.load(os.path.join(D, "synapse_trace_first10_L16.npz"))
unpack = lambda arr, count: np.unpackbits(arr, axis=-1, count=count, bitorder="big")
assert np.array_equal(gold["seq"], net["seq"])

bad, checked, t0 = {}, {}, time.time()
def cmp(key, got, ref):
    bad[key] = bad.get(key, 0) + int((np.asarray(got).astype(np.int64) != np.asarray(ref).astype(np.int64)).sum())
    checked[key] = checked.get(key, 0) + np.asarray(ref).size

fields = [k for k in gold.files if k not in ("label", "seq", "r_bits", "x_bits")]
preds = []
for b0 in range(0, a.n, a.batch):
    b1 = min(b0 + a.batch, a.n)
    out = infer(net, raw["pixels"][b0:b1])
    for k in fields:
        cmp(k, out[k], gold[k][b0:b1])
    xb = (net["seq"][None, None, None, :] < out["m0"][..., None]).astype(np.uint8)
    cmp("x_bits", xb, unpack(gold["x_bits"][b0:b1], L))
    preds.append(out["pred"])
acc = float((np.concatenate(preds) == raw["labels"][:a.n]).mean())

out = infer(net, raw["pixels"][:100], record_clock=True)
for e in net["layers"]:
    n = e["name"]
    ib = out[f"{n}_in_bits"]                                                        # (100, L, *shape)
    cmp(f"{n}_in_bits (first 100, per clock)", np.moveaxis(ib, 1, -1), unpack(clk[f"{n}_in_bits"], L))
    cmp(f"{n}_apc (first 100, per clock)", out[f"{n}_apc"], clk[f"{n}_apc"])
out = infer(net, raw["pixels"][:10], record_synapse=True)
for e in net["layers"]:
    n = e["name"]
    z = np.moveaxis(out[f"{n}_z"], 3, 4)                                            # (10, L, out, P, n)
    cmp(f"{n} synapse bits (first 10)", z, unpack(syn[f"{n}_z"], z.shape[-1]))

stated = net["cfg"]["accuracy_on_10000_test_images"]["bit_level_de_bruijn_L16"]
print(f"images checked: {a.n}   accuracy of the reference model: {acc:.4f}   (network.json: {stated:.4f} on 10000)")
print(f"{'field':38s} {'values checked':>15s} {'mismatches':>11s}")
for k in checked:
    print(f"{k:38s} {checked[k]:15,d} {bad[k]:11d}")
total = sum(bad.values())
print(f"TOTAL MISMATCHES: {total}   [{time.time() - t0:.0f}s]")
raise SystemExit(0 if total == 0 else 1)
