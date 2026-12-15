"""Standalone bit-level reference model of the completed CPSNN LeNet-5.  Needs numpy only; reads ../model/.

    from cpsnn_lenet5_ref import load_model, infer
    net = load_model()
    out = infer(net, pixels)          # pixels: (B, 28, 28) raw MNIST uint8;  out["pred"]: (B,) digits

Every layer runs 16 clocks on actual bits: B2S comparators X = [s(t) < m], shared source R = [s(t) < 8],
2x2 pooling as a 4-input OR of bits, each synapse reading its own gate's truth table, an exact APC, and a
per-channel threshold neuron.
"""
import json
import os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "model")


def debruijn_states(n, taps, start):
    mask, s, out = (1 << n) - 1, start, []
    for _ in range(1 << n):
        out.append(s)
        fb = 0
        for tp in taps:
            fb ^= (s >> (tp - 1)) & 1
        if (s & (mask >> 1)) == 0:
            fb ^= 1
        s = ((s << 1) | fb) & mask
    return np.array(out, dtype=np.int64)


def _read_hex(path):
    return np.array([[int(ch, 16) for ch in line.strip()] for line in open(path) if line.strip()], dtype=np.uint8)


def load_model(model_dir=MODEL_DIR):
    cfg = json.load(open(os.path.join(model_dir, "network.json")))
    L, sq = cfg["stream_length_L"], cfg["sequence"]
    seq = debruijn_states(sq["n_bits"], sq["taps"], sq["start_state"])
    assert sorted(seq.tolist()) == list(range(L)) and seq.tolist() == sq["states"]
    tt = np.array([cfg["gates"][str(i)]["truth_table_f00_f01_f10_f11"] for i in range(16)], dtype=np.uint8)
    layers = []
    for e in cfg["layers"]:
        d = dict(e, gates=_read_hex(os.path.join(model_dir, e["gate_file"])))
        if e["threshold_file"]:
            t = np.loadtxt(os.path.join(model_dir, e["threshold_file"]), delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
            d["dir"], d["thr"] = t[:, 1], t[:, 2:]
        layers.append(d)
    return {"L": L, "seq": seq, "tt": tt, "layers": layers, "cfg": cfg}


def quantize_pixels(pixels, L):
    k = np.arange(L)
    return (255 * (2 * k + 1) < 32 * pixels.astype(np.int64)[..., None]).sum(-1)


def cols(a, k, pad):
    """(B, C, H, W) -> (B, C*k*k, Ho*Wo); zero padding; column order (c, ky, kx); positions row-major."""
    if pad:
        a = np.pad(a, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    w = sliding_window_view(a, (k, k), axis=(2, 3))                                 # (B, C, Ho, Wo, k, k)
    B, C, Ho, Wo = w.shape[:4]
    return np.ascontiguousarray(w.transpose(0, 1, 4, 5, 2, 3)).reshape(B, C * k * k, Ho * Wo), Ho, Wo


def pool2(a):
    B, C, H, W = a.shape
    return a.reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def neuron(c, thr, direction):
    """c (B, C) or (B, C, P) -> levels."""
    if c.ndim == 2:
        up, down, d = (c[:, :, None] >= thr[None]).sum(-1), (c[:, :, None] <= thr[None]).sum(-1), direction[None]
    else:
        up = (c[..., None] >= thr[None, :, None, :]).sum(-1)
        down = (c[..., None] <= thr[None, :, None, :]).sum(-1)
        d = direction[None, :, None]
    return np.where(d > 0, up, down)


def infer(net, pixels, record_clock=False, record_synapse=False):
    L, seq, tt = net["L"], net["seq"], net["tt"]
    out = {"m0": quantize_pixels(pixels, L)}
    src, src_pool = out["m0"][:, None], False
    for e in net["layers"]:
        name, conv, g = e["name"], e["type"] == "conv", e["gates"]
        acc, in_bits, apcs, syn = 0, [], [], []
        for t in range(L):
            b = (seq[t] < src).astype(np.uint8)                                     # B2S comparators
            if src_pool:
                b = pool2(b)                                                        # 4-input OR on bits
            if conv:
                bits, Ho, Wo = cols(b, e["kernel"], e["padding_level0"])
            else:
                bits = b.reshape(b.shape[0], -1)[..., None]
            R = int(seq[t] < L // 2)                                                # the shared source bit
            z = np.where(bits[:, None] == 1, tt[g, 2 + R][None, :, :, None], tt[g, R][None, :, :, None])
            apc = z.sum(2)                                                          # exact APC, (B, out, P)
            acc = acc + apc
            if record_clock:
                in_bits.append(b); apcs.append(apc)
            if record_synapse:
                syn.append(z)
        if conv:
            count = acc.reshape(acc.shape[0], e["n_out"], Ho, Wo)
            level = neuron(acc, e["thr"], e["dir"]).reshape(count.shape)
            out[f"{name}_count"], out[f"{name}_level"] = count, level
            src, src_pool = level, e["pool_after"] is not None
            if src_pool:
                out[f"{name}_pooled"] = pool2(level)
        else:
            out[f"{name}_count"] = acc[..., 0]
            if e["neuron"] == "thresholds":
                src = out[f"{name}_level"] = neuron(acc[..., 0], e["thr"], e["dir"])
            src_pool = False
        if record_clock:
            out[f"{name}_in_bits"] = np.stack(in_bits, 1)
            out[f"{name}_apc"] = np.stack(apcs, 1).reshape(acc.shape[0], L, *out[f"{name}_count"].shape[1:])
        if record_synapse:
            out[f"{name}_z"] = np.stack(syn, 1)                                     # (B, L, out, n, P)
    out["pred"] = out["OUT_count"].argmax(1)
    return out
