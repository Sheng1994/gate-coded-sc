"""Write the simulation fixture: model memory images, N images and their goldens as
$readmemh files, plus fixture.vh naming them.  Paths are relative to lenet_hardware/.

    python3 sim/gen_fixture.py --n 20 --out sim/fixtures/lenet
    python3 sim/gen_fixture.py --n 10000 --board build/board     # also the board bundle
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import numpy as np
from pack_model import load_model, load_golden, image_words, write_hex, write_board_bundle

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=20)
p.add_argument("--out", default="sim/fixtures/lenet")
p.add_argument("--board", default=None, help="also write the board bundle here")
a = p.parse_args()

regions = load_model()
gold = load_golden(a.n)
os.makedirs(a.out, exist_ok=True)
for name, words in regions.items():
    write_hex(os.path.join(a.out, f"{name.lower()}.hex"), words, 8)
write_hex(os.path.join(a.out, "images.hex"), image_words(gold["pixels"]), 8)
write_hex(os.path.join(a.out, "golden_m0.hex"), gold["m0"], 2)
write_hex(os.path.join(a.out, "golden_c1count.hex"), gold["c1count"], 4)
for k, w in (("pool1", 2), ("pool2", 2), ("c5", 2), ("f6", 2), ("out", 4), ("pred", 1)):
    write_hex(os.path.join(a.out, f"golden_{k}.hex"), gold[k], w)
with open(os.path.join(a.out, "fixture.vh"), "w") as f:
    f.write(f"`define FIX_N {a.n}\n`define FIX_DIR \"{a.out}\"\n")
print(f"fixture: {a.n} images -> {a.out}; golden accuracy {np.mean(gold['pred'] == gold['labels']):.4f}")
if a.board:
    write_board_bundle(a.board, regions, gold)
    print(f"board bundle -> {a.board}")
