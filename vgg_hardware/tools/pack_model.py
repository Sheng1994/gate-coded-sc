"""Pack the completed gate VGG16 (modeling/completed_cpsnn_vgg16*/model) into the accelerator's formats.

Packet stream (DDR): for each layer, for each P-channel output block ob (P = 32 rows of the engine array), two
halves of equal size, read through two AXI ports at once (half 0: beats / rows 0 .. P/2-1, half 1: P/2 .. P-1):
    n_ib x 16 words x P/2 beats  gates as truth-table bit planes: word w of input block ib is entry j = w & 3
                                 (= 2X + R) of rows (P/4)(w >> 2) + s, s < P/4: bit 256 s + q = bit 3 - j of the
                                 gate number of lane q -> patch index n' = ib*256 + q, n' = (ky*3 + kx) * C16 + c
                                 for a 3x3 layer, n' = c for a 1x1 one (C16 = channels rounded up to 16); padded
                                 channels / lanes / rows are gate 0 (FALSE).  A word is P beats of 64 bits,
                                 beat m = bits 64m .. 64m+63; half h carries beats h*P/2 .. h*P/2 + P/2-1 of every word
    P/2 x 16 x 64 bits           thresholds of the half's channels: beat r*16 + k = {dir << 31 | T}
A 3x3 layer on the 1x1 map whose off-centre taps are all FALSE (fc1 / fc2 of the converted VGG16) is packed as the
1x1 layer it is: same counts, 1/9 of the gates.
Descriptors (8 words per layer), the activation memory map, images and goldens: see docs/ARCHITECTURE.md.
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "modeling", "completed_cpsnn_vgg16"))
REG = dict(DESC=0x1000, IMG=0x8000)
P, Q = 32, 256                                          # rows (output channels) x lanes of the engine array


def read_hex(path):
    return np.array([[int(c, 16) for c in s.strip()] for s in open(path) if s.strip()], dtype=np.uint8)


def read_thr(path):
    t = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    return t[:, 1], t[:, 2:]


def load_model(model_dir=MODEL):
    cfg = json.load(open(os.path.join(model_dir, "model", "network.json")))
    layers = []
    for e in cfg["layers"]:
        d = dict(e, gates=read_hex(os.path.join(model_dir, "model", e["gate_file"])))
        if e["threshold_file"]:
            d["dir"], d["thr"] = read_thr(os.path.join(model_dir, "model", e["threshold_file"]))
        layers.append(d)
    return cfg, layers


def centre_only(e):
    """A 3x3 layer whose off-centre gates are all FALSE (0): on the 1x1 map it is exactly its centre tap."""
    g = e["gates"].reshape(e["n_out"], e["in_channels"], 3, 3).copy()
    g[:, :, 1, 1] = 0
    return not g.any()


def plan(cfg, layers, batch):
    """Per-layer geometry, descriptors and the activation memory map for one batch."""
    words = lambda c, hw: (-(-c // 16)) * hw * hw
    slot = batch * 1024                                 # input slot: 32x32 words of 3 channels
    in0 = 0
    # three ping-pong regions sized for the largest, second and third largest layer outputs of a batch;
    # a layer writes the smallest region that fits and is not the one it reads
    caps = [batch * words(64, 32), batch * words(128, 16), batch * words(64, 16)]
    regions = [2 * slot, 2 * slot + caps[0], 2 * slot + caps[0] + caps[1]]
    total = regions[2] + caps[2]
    hw, src, plans = 32, ("slot", in0), []
    for e in layers:
        conv = e["type"] == "conv"
        cin, cout = (e["in_channels"], e["n_out"]) if conv else (e["n_in"], e["n_out"])
        one = not conv or (hw == 1 and centre_only(e))      # 1x1 patch: word g = channel group g
        readout = not e["threshold_file"]                    # argmax of the counts, no thresholds, no writes
        G = -(-cin // 16)
        n_in16 = G * 16 * (1 if one else 9)
        n_ib = -(-n_in16 // Q)
        n_ob = -(-cout // P)
        pool = bool(e["pool_after"])
        h_out = hw // 2 if pool else hw
        assert readout or cout % P == 0, f"{e['name']}: an output block writes all P / 16 channel groups"
        if src[0] == "slot":
            in_base, in_stride, slot_stride = in0, 1024, slot
        else:
            in_base, in_stride, slot_stride = regions[src[1]], words(cin, hw), 0
        out_words = words(cout, h_out)
        if readout:
            out_base, out_stride, out_region = 0, 0, None
        else:
            cands = [r for r in range(3) if caps[r] >= batch * out_words and not (src[0] == "region" and src[1] == r)]
            assert cands, e["name"]
            out_region = min(cands, key=lambda r: caps[r])
            out_base, out_stride = regions[out_region], out_words
        log2 = lambda v: int(np.log2(v))
        pkt = n_ib * 16 * P * 8 + P * 16 * 8
        w0 = log2(G) | log2(hw) << 3 | log2(hw) << 6 | int(pool) << 9 | int(one) << 10 | int(readout) << 11
        w1 = n_ob | n_ib << 8 | log2(h_out) << 16 | log2(h_out) << 24
        desc = [w0, w1, in_base, in_stride | slot_stride << 16, out_base, out_stride, pkt, 0]
        plans.append(dict(name=e["name"], conv=conv, one=one, cin=cin, cout=cout, G=G, hw=hw, h_out=h_out, n_ib=n_ib, n_ob=n_ob,
                          pool=pool, readout=readout, pkt=pkt, desc=desc, in_base=in_base, in_stride=in_stride,
                          slot_stride=slot_stride, out_base=out_base, out_stride=out_stride))
        src = ("region", out_region) if not readout else src
        hw = h_out
    return plans, total


def packets(layers, plans, engine="stream"):
    """The packet stream as an array of 64-bit words.  engine="level": gate word w of a tile holds, per row (beat), the
    4-bit codes of lanes 16w .. 16w+15 at bits 4k (cpsnn_vgg_engine_ld) instead of truth-table bit planes."""
    out = []
    for e, pl in zip(layers, plans):
        g = e["gates"]                                   # (cout, n_in) columns (c, ky, kx) for conv, c for fc
        cout, G = pl["cout"], pl["G"]
        cin = pl["cin"]
        if pl["conv"] and not pl["one"]:
            g3 = g.reshape(cout, cin, 3, 3)
            gp = np.zeros((cout, 9, G * 16), dtype=np.uint8)
            gp[:, :, :cin] = g3.transpose(0, 2, 3, 1).reshape(cout, 9, cin)
            gp = gp.reshape(cout, 9 * G * 16)
        else:
            gp = np.zeros((cout, G * 16), dtype=np.uint8)
            gp[:, :cin] = g.reshape(cout, cin, 3, 3)[:, :, 1, 1] if pl["conv"] else g
        n_lanes = pl["n_ib"] * Q
        gpad = np.zeros((pl["n_ob"] * P, n_lanes), dtype=np.uint8)
        gpad[:cout, :gp.shape[1]] = gp
        weights = np.uint64(1) << np.arange(64, dtype=np.uint64)
        H = P // 2
        for ob in range(pl["n_ob"]):
            rows = gpad[ob * P:(ob + 1) * P]            # (P, n_lanes)
            halves = ([], [])
            for ib in range(pl["n_ib"]):
                blk = rows[:, ib * Q:(ib + 1) * Q]      # (P, 256) gate numbers
                if engine == "level":
                    codes = blk.reshape(P, 16, 16).transpose(1, 0, 2).astype(np.uint64)   # (word, row, lane in word)
                    beats = (codes << (np.uint64(4) * np.arange(16, dtype=np.uint64))).sum(-1, dtype=np.uint64)
                else:
                    planes = np.stack([(blk >> (3 - j)) & 1 for j in range(4)])     # (j, row, lane)
                    # word w = 4k + j holds rows (P/4)k .. (P/4)k + P/4-1 of entry j, bit 256 s + q
                    words = planes.reshape(4, 4, P // 4, Q).transpose(1, 0, 2, 3).reshape(16, P, 64).astype(np.uint64)
                    beats = (words * weights).sum(-1, dtype=np.uint64)             # (16 words, P beats)
                halves[0].append(beats[:, :H].reshape(-1))
                halves[1].append(beats[:, H:].reshape(-1))
            thr = np.zeros((P, 16), dtype=np.uint64)
            if "thr" in e:
                for r in range(P):
                    j = ob * P + r
                    if j < cout:
                        thr[r] = e["thr"][j].astype(np.uint64) | (np.uint64(1 << 31) if e["dir"][j] < 0 else np.uint64(0))
            halves[0].append(thr[:H].reshape(-1))
            halves[1].append(thr[H:].reshape(-1))
            out += halves[0] + halves[1]
    return np.concatenate(out)


def images_words(pixels):
    """(N, 3, 32, 32) uint8 -> (N, 1024) words {8'b0, b, g, r} in row-major position order."""
    p = pixels.astype(np.uint32)
    return (p[:, 0] | p[:, 1] << 8 | p[:, 2] << 16).reshape(len(pixels), -1)


def quantize(pixels):
    k = np.arange(16)
    return (255 * (2 * k + 1) < 32 * pixels.astype(np.int64)[..., None]).sum(-1)


def layer_output_words(levels, plans_i):
    """(N, C, H, W) levels of a layer's (pooled) output -> dict word_offset -> 80-bit int per image,
    in the layout the engine writes (16-channel words, channel c at 5*(c%16), word (c//16 * H + y) * W + x)."""
    N, C, H, W = levels.shape
    G = -(-C // 16)
    lv = np.zeros((N, G * 16, H, W), dtype=np.uint64)
    lv[:, :C] = levels
    lv = lv.reshape(N, G, 16, H * W)
    sh = np.arange(12, dtype=np.uint64) * 5
    lo = (lv[:, :, :12] << sh[None, None, :, None]).sum(2, dtype=np.uint64)    # channels 0..11, 60 bits
    hi = (lv[:, :, 12:] << sh[None, None, :4, None]).sum(2, dtype=np.uint64)   # channels 12..15
    words = np.empty((N, G, H * W), dtype=object)
    for n in range(N):
        for g in range(G):
            words[n, g] = [int(h) << 60 | int(l) for h, l in zip(hi[n, g], lo[n, g])]
    return words.reshape(N, -1)                                            # offset = g*H*W + p, python ints


def load_golden(model_dir=MODEL, n=None):
    G = np.load(os.path.join(model_dir, "data", "golden_all_L16.npz"))
    raw = np.load(os.path.join(model_dir, "data", "cifar_test_raw.npz"))
    n = n or len(raw["labels"])
    lay = None
    for f in os.listdir(os.path.join(model_dir, "data")):
        if f.startswith("golden_layers_"):
            lay = np.load(os.path.join(model_dir, "data", f))
    return dict(pixels=raw["pixels"][:n], labels=raw["labels"][:n], pred=G["pred"][:n], out=G["OUT_count"][:n], layers=lay)


def write_hex(path, values, width):
    with open(path, "w") as f:
        for v in np.asarray(values).reshape(-1):
            f.write(f"{int(v):0{width}x}\n")
