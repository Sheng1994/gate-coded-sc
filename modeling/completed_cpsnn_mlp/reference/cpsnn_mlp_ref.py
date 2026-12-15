"""Standalone bit-level reference model of the completed CPSNN MLP.  Needs numpy only; reads ../model/.

    from cpsnn_mlp_ref import load_model, infer
    net = load_model()
    out = infer(net, pixels)          # pixels: (B, 784) raw MNIST uint8;  out["pred"]: (B,) digits

Every step is the hardware step, evaluated on actual bits:
  s(t)     4-bit de Bruijn state, t = 0..15
  m0       B2S level of each pixel, 0..16
  X_i(t)   [s(t) < m_i]                         activation bit
  R(t)     [s(t) < 8]                           shared source bit
  z_ij(t)  truth table of gate_ij at (X_i(t), R(t))
  c_j      sum over the 16 clocks and the fan-in (exact APC)
  m_j      number of thresholds passed           hidden neuron
  pred     argmax of the output counts
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "model")


def debruijn_states(n, taps, start):
    """n-bit Fibonacci LFSR with the NOR term that inserts the all-zero state: period exactly 2^n."""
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
    assert sorted(seq.tolist()) == list(range(L)), "sequence does not visit every state once"
    assert seq.tolist() == sq["states"], "regenerated sequence differs from network.json"
    tt = np.array([cfg["gates"][str(i)]["truth_table_f00_f01_f10_f11"] for i in range(16)], dtype=np.uint8)
    t = np.loadtxt(os.path.join(model_dir, "layer0_thresholds.csv"), delimiter=",", skiprows=1, dtype=np.int64)
    return {"L": L, "seq": seq, "tt": tt, "cfg": cfg,
            "gates": [_read_hex(os.path.join(model_dir, f"layer{i}_gates.hex")) for i in (0, 1)],
            "dir": t[:, 1], "thr": t[:, 2:]}


def quantize_pixels(pixels, L):
    """m0 = #{k : (k + 0.5)/L < pixel/255}, done in integers."""
    k = np.arange(L)
    return (255 * (2 * k + 1) < 32 * pixels.astype(np.int64)[..., None]).sum(-1)


def gate_layer(m, gates, tt, seq, L, keep_bits=False):
    """m (B, in) levels -> per-clock APC (B, L, out), activation bits (B, in, L), synapse bits (B, L, out, in)."""
    B, n_in = m.shape
    n_out = gates.shape[0]
    apc = np.zeros((B, L, n_out), np.int64)
    xb = np.zeros((B, n_in, L), np.uint8)
    zb = np.zeros((B, L, n_out, n_in), np.uint8) if keep_bits else None
    for t in range(L):
        X = seq[t] < m                                   # B2S comparators
        R = int(seq[t] < L // 2)                         # the shared source bit
        z = np.where(X[:, None, :], tt[gates, 2 + R][None], tt[gates, R][None])   # each synapse's own LUT entry
        apc[:, t] = z.sum(-1)
        xb[:, :, t] = X
        if keep_bits:
            zb[:, t] = z
    return apc, xb, zb


def hidden_neuron(c, thr, direction):
    passed_up = (c[:, :, None] >= thr[None]).sum(-1)
    passed_down = (c[:, :, None] <= thr[None]).sum(-1)
    return np.where(direction[None] > 0, passed_up, passed_down)


def infer(net, pixels, keep_bits=False):
    L, seq, tt = net["L"], net["seq"], net["tt"]
    m0 = quantize_pixels(pixels, L)
    apc0, x_bits, z0 = gate_layer(m0, net["gates"][0], tt, seq, L, keep_bits)
    c0 = apc0.sum(1)
    m1 = hidden_neuron(c0, net["thr"], net["dir"])
    apc1, h_bits, z1 = gate_layer(m1, net["gates"][1], tt, seq, L, keep_bits)
    c1 = apc1.sum(1)
    return {"m0": m0, "x_bits": x_bits, "apc0": apc0, "c0": c0, "m1": m1, "h_bits": h_bits,
            "apc1": apc1, "c1": c1, "pred": c1.argmax(1), "z0": z0, "z1": z1}
