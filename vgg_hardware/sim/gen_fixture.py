"""Simulation fixture for tb_vgg_top: the packet stream, descriptors, N images, per-layer golden output
words and final goldens, as $readmemh files, plus fixture.vh.  Also writes the board bundle with --board.

    ../.venv/bin/python sim/gen_fixture.py --model ../modeling/completed_cpsnn_vgg16 --n 4 --out sim/fixtures/vgg
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import numpy as np
from pack_model import load_model, plan, packets, images_words, layer_output_words, load_golden, write_hex, REG

p = argparse.ArgumentParser()
p.add_argument("--model", default=None)
p.add_argument("--n", type=int, default=4)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--out", default="sim/fixtures/vgg")
p.add_argument("--board", default=None)
p.add_argument("--engine", choices=["stream", "level"], default="stream", help="gate-word layout (level: cpsnn_vgg_engine_ld)")
p.add_argument("--board_n", type=int, default=1000, help="images in the board bundle (console upload is 115200 baud)")
a = p.parse_args()
kw = dict(model_dir=a.model) if a.model else {}
cfg, layers = load_model(**kw)
plans, total_words = plan(cfg, layers, a.batch)
pk = packets(layers, plans, a.engine)
gold = load_golden(n=a.n, **kw)
os.makedirs(a.out, exist_ok=True)
write_hex(os.path.join(a.out, "packets.hex"), pk, 16)
desc = np.array([w for pl in plans for w in pl["desc"]], dtype=np.uint32)
write_hex(os.path.join(a.out, "desc.hex"), desc, 8)
write_hex(os.path.join(a.out, "images.hex"), images_words(gold["pixels"]), 8)
write_hex(os.path.join(a.out, "golden_pred.hex"), gold["pred"], 1)
write_hex(os.path.join(a.out, "golden_out.hex"), gold["out"], 8)
# per-layer output words (pooled where the layer pools), first n images, in engine write layout
lay = gold["layers"]
n_lay = min(a.n, len(lay["m0"]))
exp = []
for pl in plans:
    if pl["readout"]:
        continue
    lv = lay[f"{pl['name']}_pooled"][:n_lay]
    exp.append(layer_output_words(lv, pl))                                  # (n_lay, out_words)
with open(os.path.join(a.out, "golden_layers.hex"), "w") as f:
    for li, w in enumerate(exp):
        for b in range(n_lay):
            for v in w[b]:
                f.write(f"{int(v):020x}\n")
with open(os.path.join(a.out, "fixture.vh"), "w") as f:
    f.write(f"`define FIX_N {a.n}\n`define FIX_NLAY {n_lay}\n`define FIX_BATCH {a.batch}\n`define FIX_DIR \"{a.out}\"\n")
    f.write(f"`define FIX_PKT_WORDS {len(pk)}\n`define FIX_N_LAYERS {len(plans)}\n")
    f.write(f"`define FIX_ENGINE {1 if a.engine == 'level' else 0}\n")
    offs, o = [], 0
    for w in exp:
        offs.append(o); o += w.shape[1]
    lw = [w.shape[1] for w in exp] + [0] * (16 - len(exp))
    lo = offs + [0] * (16 - len(offs))
    f.write("`define FIX_LAYER_WORDS '{" + ",".join(map(str, lw)) + "}\n")
    f.write("`define FIX_LAYER_OFFS '{" + ",".join(map(str, lo)) + "}\n")
    f.write(f"`define FIX_LAYER_TOTAL {o}\n")
print(f"fixture: {a.n} images, batch {a.batch}, packets {len(pk) * 8 / 1e6:.2f} MB, activation words {total_words}, "
      f"layers checked {n_lay} images -> {a.out}")
for pl in plans:
    print(f"  {pl['name']:6s} G={pl['G']:2d} hw={pl['hw']:2d} n_ib={pl['n_ib']:2d} n_ob={pl['n_ob']:2d} in={pl['in_base']:5d}+{pl['in_stride']:4d}"
          f" out={pl['out_base']:5d}+{pl['out_stride']:4d} pkt={pl['pkt']} pool={int(pl['pool'])} readout={int(pl['readout'])}")
if a.board:
    os.makedirs(a.board, exist_ok=True)
    pk.astype("<u8").tofile(os.path.join(a.board, "gates.bin"))
    desc.astype("<u4").tofile(os.path.join(a.board, "desc.bin"))
    gb = load_golden(n=a.board_n, **kw)
    gb["pixels"].astype(np.uint8).tofile(os.path.join(a.board, "images.bin"))
    gb["labels"].astype(np.uint8).tofile(os.path.join(a.board, "labels.bin"))
    g = np.concatenate([gb["pred"].astype(np.uint32)[:, None], gb["out"].astype(np.uint32)], axis=1)
    g.astype("<u4").tofile(os.path.join(a.board, "golden.bin"))
    print(f"board bundle ({a.board_n} images) -> {a.board}")
