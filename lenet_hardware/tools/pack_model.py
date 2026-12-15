"""Pack the completed gate LeNet-5 (modeling/completed_cpsnn_lenet5/model) into the
accelerator's memory images, and the MNIST test set plus its goldens into the
formats the testbench ($readmemh) and the board driver (binary) consume.

Layouts mirror rtl/cpsnn_lenet_regs.vh and the engines' comments:
  C1 gates    32 words, truth-table bit planes for the LUTRAM gate store: word p*8 + j*2 + c (p < 3, c < 2)
            bit 2i + s = bit 3 - j of gate[ch = 2p + s][lane 15c + i], lane = ky*5 + kx < 25
  C1 thr      96 words, (ch*16 + k): dir_down << 15 | T
  C3 gates   512 words, truth-table bit planes for the LUTRAM gate store: word {p, j, c} (c < 10)
            bit 2i + s = bit 3 - j of gate[ch = 2p + s][lane 15c + i], lane = c_in*25 + ky*5 + kx
  C3 thr     256 words, (j*16 + k)
  FC thr    4608 words, ((blk*32 + r)*16 + k), r < 24, blk = C5 nb (0..4) or 5 + F6 nb (5..8)
  FC gates 12800 words, word*32 + w (w < 24); tile (nb, ib) of 24 neurons at words base + (nb*n_ib + ib)*16
            .. +15, C5 base 0 / 5 nb x 4 ib, F6 320 / 4 x 1, OUT 384 / 1 x 1.  768-bit word k of a tile = entry
            j = k >> 2 of row pairs 3(k & 3) + h, h = 0..2: bit 256h + 128s + q = bit 3 - j of
            gate[neuron nb*24 + 2(3(k & 3) + h) + s][input ib*128 + q]; host word w = bits 32w .. 32w+31
  image      196 words, word w = pixels 4w..4w+3, pixel 4w in bits 7:0
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "modeling", "completed_cpsnn_lenet5"))

REG = dict(C1_GATES=0x1000, C1_THR=0x1200, C3_GATES=0x1400, C3_THR=0x1C00, FC_THR=0x2000,
           IMG=0x8000, FC_GATES=0x10000)
FC_ROWS = 24   # neurons per FC tile (12 row pairs)
FC_LAYERS = [  # name, n_in, n_out, n_ib, n_nb, gate word base, threshold block base
    ("C5", 400, 120, 4, 5, 0, 0), ("F6", 120, 84, 1, 4, 320, 5), ("OUT", 84, 10, 1, 1, 384, None)]


def read_hex(path):
    return np.array([[int(c, 16) for c in s.strip()] for s in open(path) if s.strip()], dtype=np.uint8)


def read_thr(path):
    t = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    return t[:, 1], t[:, 2:]


def nibbles_to_words(nib, n_words):
    w = np.zeros(n_words, dtype=np.uint32)
    for i, g in enumerate(nib):
        w[i // 8] |= np.uint32(int(g)) << np.uint32(4 * (i % 8))
    return w


def c1_plane_words(g1):
    """C1 gates (6 channels x 25 lanes) as truth-table bit planes: word p*8 + j*2 + c, bit 2i + s = bit 3 - j of
    g1[2p + s, 15c + i] for 15c + i < 25 (rtl/cpsnn_c1_engine.v)."""
    w = np.zeros(32, dtype=np.uint32)
    for p in range(3):
        for j in range(4):
            for c in range(2):
                v = 0
                for i in range(15):
                    if 15 * c + i >= 25:
                        break
                    for s in range(2):
                        v |= ((int(g1[2 * p + s, 15 * c + i]) >> (3 - j)) & 1) << (2 * i + s)
                w[p * 8 + j * 2 + c] = v
    return w


def c3_plane_words(g3):
    """C3 gates (16 channels x 150 lanes) as truth-table bit planes: word p*64 + j*16 + c (c < 10), bit 2i + s =
    bit 3 - j of g3[2p + s, 15c + i] (rtl/cpsnn_c3_engine.v)."""
    w = np.zeros(512, dtype=np.uint32)
    for p in range(8):
        for j in range(4):
            for c in range(10):
                v = 0
                for i in range(15):
                    for s in range(2):
                        v |= ((int(g3[2 * p + s, 15 * c + i]) >> (3 - j)) & 1) << (2 * i + s)
                w[p * 64 + j * 16 + c] = v
    return w


def fc_plane_words(tile):
    """One FC tile (24 neurons x 128 lanes of gate numbers) as its 16 x 32 host words: 768-bit word k is entry
    j = k >> 2 of row pairs 3(k & 3) + h (h = 0..2), bit 256h + 128s + q = bit 3 - j of tile[2(3(k & 3) + h) + s, q];
    host word w < 24 of word k sits at k*32 + w, 24..31 are padding (rtl/cpsnn_fc_engine.v)."""
    out = np.zeros(16 * 32, dtype=np.uint32)
    for k in range(16):
        j = k >> 2
        bits = np.zeros(768, dtype=np.uint64)
        for h in range(3):
            for s in range(2):
                r = 2 * (3 * (k & 3) + h) + s
                bits[256 * h + 128 * s: 256 * h + 128 * s + 128] = (tile[r] >> (3 - j)) & 1
        for w in range(24):
            out[k * 32 + w] = int(sum(int(bits[32 * w + b]) << b for b in range(32)))
    return out


def thr_words(dirs, thr, n_rows):
    w = np.zeros(n_rows * 16, dtype=np.uint32)
    for j in range(len(dirs)):
        for k in range(16):
            w[j * 16 + k] = (0x8000 if dirs[j] < 0 else 0) | int(thr[j, k])
    return w


def load_model(model_dir=MODEL):
    cfg = json.load(open(os.path.join(model_dir, "model", "network.json")))
    g = {e["name"]: read_hex(os.path.join(model_dir, "model", e["gate_file"])) for e in cfg["layers"]}
    t = {e["name"]: read_thr(os.path.join(model_dir, "model", e["threshold_file"]))
         for e in cfg["layers"] if e["threshold_file"]}
    regions = {}
    regions["C1_GATES"] = c1_plane_words(g["C1"].reshape(6, 25))
    regions["C1_THR"] = thr_words(*t["C1"], 6)
    regions["C3_GATES"] = c3_plane_words(g["C3"].reshape(16, 150))
    regions["C3_THR"] = thr_words(*t["C3"], 16)
    fct = np.zeros(9 * 32 * 16, dtype=np.uint32)
    for name, n_in, n_out, n_ib, n_nb, gbase, tbase in FC_LAYERS:
        if tbase is None:
            continue
        dirs, thr = t[name]
        for j in range(n_out):
            blk, r = tbase + j // FC_ROWS, j % FC_ROWS
            for k in range(16):
                fct[(blk * 32 + r) * 16 + k] = (0x8000 if dirs[j] < 0 else 0) | int(thr[j, k])
    regions["FC_THR"] = fct
    fcg = np.zeros(400 * 32, dtype=np.uint32)
    for name, n_in, n_out, n_ib, n_nb, gbase, tbase in FC_LAYERS:
        gm = g[name]
        for nb in range(n_nb):
            for ib in range(n_ib):
                tile = np.zeros((FC_ROWS, 128), dtype=np.uint64)  # padded neurons / inputs stay 0 (FALSE)
                for r in range(FC_ROWS):
                    j = nb * FC_ROWS + r
                    if j >= n_out:
                        continue
                    for q in range(128):
                        i = ib * 128 + q
                        if i < n_in:
                            tile[r, q] = int(gm[j, i])
                base = gbase + (nb * n_ib + ib) * 16
                fcg[base * 32:(base + 16) * 32] = fc_plane_words(tile)
    regions["FC_GATES"] = fcg
    return regions


def pool2(a):
    B, C, H, W = a.shape
    return a.reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def load_golden(n, model_dir=MODEL):
    G = np.load(os.path.join(model_dir, "data", "golden_all_L16.npz"))
    raw = np.load(os.path.join(model_dir, "data", "mnist_test_raw.npz"))
    return dict(
        pixels=raw["pixels"][:n].reshape(n, 784), labels=raw["labels"][:n], m0=G["m0"][:n].reshape(n, -1), c1count=G["C1_count"][:n].reshape(n, -1),
        pool1=pool2(G["C1_level"][:n]).reshape(n, -1), pool2=pool2(G["C3_level"][:n]).reshape(n, -1),
        c5=G["C5_level"][:n], f6=G["F6_level"][:n], out=G["OUT_count"][:n], pred=G["pred"][:n])


def image_words(pixels):
    p = pixels.astype(np.uint32).reshape(-1, 196, 4)
    return p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)


def write_hex(path, values, width):
    with open(path, "w") as f:
        for v in np.asarray(values).reshape(-1):
            f.write(f"{int(v):0{width}x}\n")


def write_board_bundle(out_dir, regions, gold):
    """model.bin: records (addr u32, n u32, words); images.bin raw pixels; labels.bin;
    golden.bin per image: pred u16 then 10 x u16 counts."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "model.bin"), "wb") as f:
        for name, words in regions.items():
            f.write(np.array([REG[name], len(words)], dtype="<u4").tobytes())
            f.write(words.astype("<u4").tobytes())
    gold["pixels"].astype(np.uint8).tofile(os.path.join(out_dir, "images.bin"))
    gold["labels"].astype(np.uint8).tofile(os.path.join(out_dir, "labels.bin"))
    gb = np.concatenate([gold["pred"].astype(np.uint16)[:, None], gold["out"].astype(np.uint16)], axis=1)
    gb.astype("<u2").tofile(os.path.join(out_dir, "golden.bin"))
