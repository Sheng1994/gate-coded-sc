"""Fixture (and board bundle) for cpsnn_vgg_engine_int: the project's sim/gen_fixture.py with the INT packet format.

Packets are the level engine's (16 4-bit fields per row per word, tools/pack_model.py engine="level"); the 4-bit
field holds the signed weight (INT3: low 3 bits).  Threshold beats {dir << 31 | T & (2^22 - 1)}, T signed; for the
readout layer, entry 0 of row j is class j's signed bias.  Everything else (plan, descriptors, images, layer
goldens) is pack_model's.
    python gen_fixture_int.py --hw <hw dir> --model <int model dir> --wbits 4 --n 20 --out <fixture dir> [--board <dir>]
"""
import argparse, os, sys
p = argparse.ArgumentParser()
p.add_argument("--hw", required=True)
p.add_argument("--model", required=True)
p.add_argument("--wbits", type=int, choices=[3, 4], required=True)
p.add_argument("--n", type=int, default=4)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--out", required=True)
p.add_argument("--board", default=None)
p.add_argument("--board_n", type=int, default=1000)
a = p.parse_args()
sys.path.insert(0, os.path.join(a.hw, "tools"))
import numpy as np
import pack_model as pm
from pack_model import load_model, plan, images_words, layer_output_words, load_golden, write_hex

M22 = (1 << 22) - 1


def packets_int(layers, plans, model_dir):
    pk_level = pm.packets(layers, plans, "level")                 # gate words right; thresholds replaced below
    out, pos = [], 0
    for e, pl in zip(layers, plans):
        H = pm.P // 2
        n_g = pl["n_ib"] * 16 * H                                 # gate beats per half
        thr = np.zeros((pm.P, 16), dtype=np.int64)
        dirn = np.zeros(pm.P, dtype=np.int64)
        for ob in range(pl["n_ob"]):
            thr[:] = 0; dirn[:] = 0
            if "thr" in e:
                for r in range(pm.P):
                    j = ob * pm.P + r
                    if j < pl["cout"]:
                        thr[r], dirn[r] = e["thr"][j], e["dir"][j]
            else:                                                 # readout: bias in entry 0
                b = np.loadtxt(os.path.join(model_dir, "model", e["bias_file"]), delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
                for cls, bias in b:
                    if ob * pm.P <= cls < (ob + 1) * pm.P:
                        thr[cls - ob * pm.P, 0] = bias
            beats = ((thr & M22).astype(np.uint64) | (np.uint64(1 << 31) * (dirn < 0).astype(np.uint64))[:, None])
            for h in range(2):
                g = pk_level[pos:pos + n_g]
                out += [g, beats[h * H:(h + 1) * H].reshape(-1)]
                pos += n_g + H * 16
    assert pos == len(pk_level)
    return np.concatenate(out)


cfg, layers = load_model(a.model)
plans, total_words = plan(cfg, layers, a.batch)
pk = packets_int(layers, plans, a.model)
gold = load_golden(model_dir=a.model, n=a.n)
os.makedirs(a.out, exist_ok=True)
write_hex(os.path.join(a.out, "packets.hex"), pk, 16)
desc = np.array([w for pl in plans for w in pl["desc"]], dtype=np.uint32)
write_hex(os.path.join(a.out, "desc.hex"), desc, 8)
write_hex(os.path.join(a.out, "images.hex"), images_words(gold["pixels"]), 8)
write_hex(os.path.join(a.out, "golden_pred.hex"), gold["pred"], 1)
write_hex(os.path.join(a.out, "golden_out.hex"), gold["out"], 8)
lay = gold["layers"]
n_lay = min(a.n, len(lay["m0"]))
lv4 = lambda v: v if v.ndim == 4 else v.reshape(*v.shape, 1, 1)            # fc1 / fc2: the 1x1 map
exp = [layer_output_words(lv4(lay[f"{pl['name']}_pooled"][:n_lay]), pl) for pl in plans if not pl["readout"]]
with open(os.path.join(a.out, "golden_layers.hex"), "w") as f:
    for w in exp:
        for b in range(n_lay):
            for v in w[b]:
                f.write(f"{int(v):020x}\n")
with open(os.path.join(a.out, "fixture.vh"), "w") as f:
    f.write(f"`define FIX_N {a.n}\n`define FIX_NLAY {n_lay}\n`define FIX_BATCH {a.batch}\n`define FIX_DIR \"{a.out}\"\n")
    f.write(f"`define FIX_PKT_WORDS {len(pk)}\n`define FIX_N_LAYERS {len(plans)}\n")
    f.write(f"`define FIX_ENGINE 2\n`define FIX_WB {a.wbits}\n")
    offs, o = [], 0
    for w in exp:
        offs.append(o); o += w.shape[1]
    f.write("`define FIX_LAYER_WORDS '{" + ",".join(map(str, [w.shape[1] for w in exp] + [0] * (16 - len(exp)))) + "}\n")
    f.write("`define FIX_LAYER_OFFS '{" + ",".join(map(str, offs + [0] * (16 - len(offs)))) + "}\n")
    f.write(f"`define FIX_LAYER_TOTAL {o}\n")
print(f"fixture INT{a.wbits}: {a.n} images, batch {a.batch}, packets {len(pk) * 8 / 1e6:.2f} MB, activation words {total_words}, "
      f"layers checked {n_lay} images -> {a.out}")
if a.board:
    os.makedirs(a.board, exist_ok=True)
    pk.astype("<u8").tofile(os.path.join(a.board, "gates.bin"))
    desc.astype("<u4").tofile(os.path.join(a.board, "desc.bin"))
    gb = load_golden(model_dir=a.model, n=a.board_n)
    gb["pixels"].astype(np.uint8).tofile(os.path.join(a.board, "images.bin"))
    gb["labels"].astype(np.uint8).tofile(os.path.join(a.board, "labels.bin"))
    g = np.concatenate([gb["pred"].astype(np.uint32)[:, None], gb["out"].astype(np.uint32)], axis=1)
    g.astype("<u4").tofile(os.path.join(a.board, "golden.bin"))
    print(f"board bundle ({a.board_n} images) -> {a.board}")
