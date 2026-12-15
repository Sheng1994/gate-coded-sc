"""Bit-flip fault injection on a deployed CPSNN gate network (LeNet-5 / MNIST or VGG16 / CIFAR-10) and two binary baselines.

    ../.venv/bin/python experiments/fault_injection.py --model lenet                  # results/fault_injection/lenet/
    ../.venv/bin/python experiments/fault_injection.py --model vgg --n 2000           # results/fault_injection/vgg/
    ../.venv/bin/python experiments/fault_injection.py --model vgg --check_only       # clean path == golden counts

Three designs, each hit at one fault site at a time with an independent per-bit flip probability p:

  sc      the deployed gate network (completed_cpsnn_lenet5 / completed_cpsnn_vgg16_converted): 16-clock streams in the
          datapath, 5-bit level words (0..16) in activation memory, 4-bit gate numbers in parameter memory.
  tern    the same function computed in binary: every synapse adds the 6-bit two's-complement term
          alpha*a + beta*b (a = min(m,8), b = max(m-8,0), alpha/beta in {-1,0,+1}); constants live in the thresholds.
          Same predictions and memories as sc; only the datapath differs, so sc vs tern isolates stream vs binary.
  int8    the FP32 teacher (LeNet-5 tanh 99.13% / VGG16-BN ReLU 93.63%) with BN folded, per-channel int8 weights,
          raw uint8 pixels and 8-bit activation codes (LeNet: int8 tanh*127; VGG: uint8 ReLU with a per-layer scale
          from 512 label-free test images outside the evaluated ones): the conventional accelerator.

Sites (transient sites are redrawn per image; param is one fault map per trial, shared by all images):

  stream       sc   every synapse output bit entering the APC (16 per synapse per output).  Exact in distribution:
                    c' = c - Bin(c, p) + Bin(N - c, p), N = 16 * active synapses of that output.
  stream_comp  sc   stream faults with the thresholds (and readout) moved to T' = (1-2p) T + p N, i.e. a known flip
                    rate folded into the neuron; simulated as the inverse map on the count (equal up to rounding).
  pp           tern every bit of every 6-bit partial product.  Exact: per output and bit k, Bin(#terms with bit k = 0, p)
                    flips add 2^k (-32 for the sign bit), Bin(#terms with bit k = 1, p) flips subtract it.
  b2s          sc   every bit of an operand stream as read for one window position (16 per read), shared by all output
                    channels that read it.  Exact: the (X, R) clock classes of sizes a, b, 8-a, 8-b lose / gain Bin(., p)
                    clocks, giving R-matched counts (a', b') whose gate count is linear in them; a' | a and b' | b are
                    drawn from their exact 9x9 transition tables.
  read         tern every bit of the 5-bit level word as read for one window position (paired with b2s).
  act          sc   SEU in activation memory: every stored 5-bit level word (input levels and each layer's pooled
                    output) flips bits; words above 16 saturate (B2S [s < m] is all ones).  Same memories as tern.
               int8 the same memories as 8-bit words (raw pixels, activation codes).
  param_<code>[+zero|+mean]  sc  gate memory protected by <code> (parity, h74, secded; see gate_memory_faults) and /
                    or a known-p threshold offset (+zero: inputs assumed at level 0; +mean: calibrated mean levels
                    from test images 5000-5511).  e.g. param_secded, param_raw+mean.
  param        sc   static: 4-bit gate numbers (fc1 / fc2 of VGG: centre taps only, as vgg_hardware v7 stores them).
               int8 static: 8-bit weight codes.  Thresholds / biases are not hit in either design.

A site's sweep stops once its accuracy is at chance (below 1.2 / n_classes).

Constant gates (FALSE, TRUE, Y, not Y; alpha = beta = 0) are treated as folded into the thresholds: they carry no stream
and no partial product in either design.  Counts are integers below 2^24 held in float32, so the arithmetic is exact;
the clean path is checked against the golden counts before any sweep.
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "completed_cpsnn_lenet5", "reference"))
import cpsnn_lenet5_ref as ref  # noqa: E402  (its load_model / quantize_pixels read any network.json of this format)

L = 16
PP_BITS = 6
MODELS = {
    "lenet": dict(dir="completed_cpsnn_lenet5", raw="mnist_test_raw.npz", fp="results/lenet5/mnist_float_lenet5_s0.pt"),
    "vgg": dict(dir="completed_cpsnn_vgg16_converted", raw="cifar_test_raw.npz",
                fp="~/.cache/torch/hub/checkpoints/cifar10_vgg16_bn-6ee7ea24.pt"),
}


# ---------------------------------------------------------------------------------------------------- fault primitives
class Faults:
    """Samplers for one flip probability p on one device; every draw uses the generator it is given."""

    def __init__(self, p, device):
        self.p, self.device = p, device
        self.stream_tab = self.cdf(self.stream_transition(8))                       # a' | a  (and b' | b), 9 x 9
        self.word5_tab = self.cdf(self.word_transition(5, L))                       # m' | m, 17 x 17

    def stream_transition(self, n):
        """P[a, a'] for a' = a - Bin(a, p) + Bin(n - a, p)."""
        from math import comb
        pmf = lambda k, j: comb(k, j) * self.p ** j * (1 - self.p) ** (k - j)
        P = np.zeros((n + 1, n + 1))
        for a in range(n + 1):
            for i in range(a + 1):
                for j in range(n - a + 1):
                    P[a, a - i + j] += pmf(a, i) * pmf(n - a, j)
        return P

    def word_transition(self, nbits, top):
        """P[m, m'] for an nbits word m in 0..top with every bit flipped w.p. p, saturated at top."""
        P = np.zeros((top + 1, top + 1))
        for m in range(top + 1):
            for mask in range(1 << nbits):
                k = bin(mask).count("1")
                P[m, min(m ^ mask, top)] += self.p ** k * (1 - self.p) ** (nbits - k)
        return P

    def cdf(self, P):
        return torch.tensor(np.cumsum(P, 1)[:, :-1], dtype=torch.float32, device=self.device)   # last column is 1

    def draw(self, x, tab, gen):
        """x: integer-valued float tensor indexing the rows of tab; returns a draw of the next state."""
        u = torch.rand(x.shape, generator=gen, device=self.device)
        idx, out = x.long(), torch.zeros_like(x)
        for j in range(tab.shape[1]):
            out += (u >= tab[:, j][idx]).float()
        return out

    def binom(self, n, gen):
        return torch.binomial(n, torch.full_like(n, self.p), generator=gen)

    def flip(self, x, nbits, gen):
        """x: int64 tensor of nbits-wide unsigned words."""
        r = torch.rand(x.shape + (nbits,), generator=gen, device=x.device) < self.p
        return x ^ (r.long() << torch.arange(nbits, device=x.device)).sum(-1)

    def flip_int8(self, q, gen):
        u = self.flip(q.long() & 0xFF, 8, gen)
        return torch.where(u >= 128, u - 256, u)


# ---------------------------------------------------------------------------------------------------- gate memory codes
def _secded_columns():
    """(72,64) extended Hamming: data columns = the 64 smallest 7-bit values of weight >= 2, then the 7 check bits
    (unit vectors), then the overall parity bit (column 0; it only enters the overall parity)."""
    data = [v for v in range(1, 128) if bin(v).count("1") >= 2][:64]
    return data + [1 << i for i in range(7)] + [0]


def gate_memory_faults(g, scheme, fl, gen):
    """g: flat int64 gate numbers (4 bits each, bit k of the number = one truth-table entry).  Every stored bit,
    data and check, flips w.p. p; the decoder then runs.  Returns the gate numbers the datapath sees.

      raw     no protection, 4 bits per gate.
      parity  one even-parity bit per gate (5 bits, +25%); an odd number of flips is detected and the gate is replaced
              by FALSE (the most common gate); an even number passes undetected.
      h74     Hamming(7,4) per gate (+75%): single errors corrected, double errors miscorrected.
      secded  (72,64) extended Hamming per 16 gates (+12.5%): single errors corrected, double errors detected and left
              as read, three or more handled by the same syndrome decoder (possible miscorrection)."""
    dev, p = g.device, fl.p
    rnd = lambda *shape: torch.rand(shape, generator=gen, device=dev) < p
    wts = 1 << torch.arange(4, device=dev)
    if scheme == "raw":
        return g ^ (rnd(g.numel(), 4).long() * wts).sum(1)
    if scheme == "parity":
        e = rnd(g.numel(), 5).long()
        hit = g ^ (e[:, :4] * wts).sum(1)
        return torch.where(e.sum(1) % 2 == 1, torch.zeros_like(g), hit)
    if scheme == "h74":
        e = rnd(g.numel(), 7).long()                                                # positions 1..7
        syn = (e * torch.arange(1, 8, device=dev)).remainder(8)                     # xor of the set positions
        s = torch.zeros_like(g)
        for i in range(7):
            s ^= syn[:, i]
        e = e ^ F.one_hot(s, 8)[:, 1:]                                             # the decoder flips position s
        data = e[:, [2, 4, 5, 6]]                                                  # data at positions 3, 5, 6, 7
        return g ^ (data * wts).sum(1)
    if scheme == "secded":
        n = g.numel()
        W = -(-n // 16)
        cols = torch.tensor(_secded_columns(), device=dev)
        pos = torch.full((128,), -1, dtype=torch.long, device=dev)
        pos[cols[:71]] = torch.arange(71, device=dev)
        e = rnd(W, 72).long()
        s = torch.zeros(W, dtype=torch.long, device=dev)
        for i in range(71):
            s ^= e[:, i] * cols[i]
        odd = e.sum(1) % 2 == 1
        fix = torch.where(odd & (s == 0), torch.full_like(s, 71), torch.where(odd, pos[s], torch.full_like(s, -1)))
        e = torch.where(fix[:, None] >= 0, e ^ F.one_hot(fix.clamp(min=0), 72), e)
        data = e[:, :64].reshape(W * 16, 4)[:n]
        return g ^ (data * wts).sum(1)
    raise ValueError(scheme)


def residual_rates(scheme, fl, n=1 << 20):
    """(q, erase): probability that a gate's truth-table entry is still flipped after decoding, and that the gate is
    erased (parity only).  The codes are linear, so the residual error pattern does not depend on the data; q is
    measured once on n all-FALSE gates."""
    if scheme == "raw":
        return fl.p, 0.0
    if scheme == "parity":
        return 0.0, (1 - (1 - 2 * fl.p) ** 5) / 2                                  # even flips (p^2) ignored
    gen = torch.Generator(device=fl.device).manual_seed(12345)
    out = gate_memory_faults(torch.zeros(n, dtype=torch.long, device=fl.device), scheme, fl, gen)
    return float(((out[:, None] >> torch.arange(4, device=fl.device)) & 1).float().mean()), 0.0


# ---------------------------------------------------------------------------------------------------- gate network
class GateNet:
    def __init__(self, model_dir, device):
        self.net = ref.load_model(model_dir)
        self.device = device
        tt = torch.tensor(self.net["tt"], dtype=torch.long)
        self.alpha, self.beta = tt[:, 3] - tt[:, 1], tt[:, 2] - tt[:, 0]
        self.const = 8 * (tt[:, 1] + tt[:, 0])
        m = torch.arange(L + 1)
        self.a_of, self.b_of = m.clamp(max=8), (m - 8).clamp(min=0)
        self.layers = self.net["layers"]
        self.gates = [torch.tensor(e["gates"], dtype=torch.long) for e in self.layers]
        dv = lambda v: torch.tensor(v, device=device)
        self.thr = [dv(e["thr"]).float() if "thr" in e else None for e in self.layers]
        self.dir = [dv(e["dir"]) if "dir" in e else None for e in self.layers]
        self.n_bits = sum(g.numel() for g in self.gates) * 4
        self.tables = self.make_tables(self.gates)

    def make_tables(self, gates):
        """Per layer: alpha / beta matrices, constants, active-synapse counts, and for the partial-product site one
        0/1 mask per (alpha, beta) pair with the bit patterns f[k](m) of its term alpha*a(m) + beta*b(m)."""
        out, d = [], self.device
        for g in gates:
            A, Bm, C = self.alpha[g], self.beta[g], self.const[g]
            active = (A != 0) | (Bm != 0)
            pp = []
            for al in (-1, 0, 1):
                for be in (-1, 0, 1):
                    if al == 0 and be == 0:
                        continue
                    mask = (A == al) & (Bm == be)
                    if not mask.any():
                        continue
                    term = (al * self.a_of + be * self.b_of) & (2 ** PP_BITS - 1)
                    bits = [(k, ((term >> k) & 1).float().to(d)) for k in range(PP_BITS)]
                    pp.append((mask.float().to(d), [(k, f) for k, f in bits if f.any()]))
            out.append(dict(A=A.float().to(d), B=Bm.float().to(d), C0=C.sum(1).float().to(d),
                            Cin=(C * ~active).sum(1).float().to(d), n_act=active.sum(1).float().to(d), pp=pp))
        return out

    def stored(self, li):
        """Mask of the synapses held in gate memory.  A 3x3 layer whose off-centre taps are all FALSE (fc1 / fc2 on the
        1x1 map) is stored as its centre taps only (vgg_hardware v7 'one_by_one')."""
        e, g = self.layers[li], self.gates[li]
        keep = torch.ones_like(g, dtype=torch.bool)
        if e["type"] == "conv" and e["kernel"] == 3:
            centre = torch.zeros(g.shape[1], dtype=torch.bool)
            centre[4::9] = True
            if (g[:, ~centre] == 0).all():
                keep = centre.expand_as(g).clone()
        return keep

    def faulty_tables(self, fl, gen, scheme="raw", offset=None):
        """Static faults in gate memory: every bit of the stored words flips w.p. p, then the protection scheme's
        decoder runs (see gate_memory_faults).  offset: None, 'zero' or 'mean' -- shift every output's constant by the
        expected count change p * sum_j E[delta_j] of its stored synapses, computed from the fault-free gate numbers
        (a known-p threshold offset; 'zero' assumes every input level 0, 'mean' uses calibrated mean levels)."""
        out = []
        for li, g in enumerate(self.gates):
            keep = self.stored(li)
            flat = g[keep].to(self.device)
            hit = g.clone()
            hit[keep] = gate_memory_faults(flat, scheme, fl, gen).cpu()
            out.append(hit)
        tables = self.make_tables(out)
        if offset:
            q, erase = residual_rates(scheme, fl)
            for li, g in enumerate(self.gates):
                keep = self.stored(li)[..., None]
                tt = torch.tensor(self.net["tt"], dtype=torch.float32)[g] * keep                # f00 f01 f10 f11
                Ea, Eb = (torch.zeros(g.shape[1]),) * 2 if offset == "zero" else self.mean_ab[li]
                cls = torch.stack([8 - Eb, 8 - Ea, Eb, Ea], -1)                             # clocks per (X, R) class
                flip = ((1 - 2 * tt) * keep * cls).sum(-1)                                  # E[delta | one entry flips]
                d = q * flip - erase * (tt * cls).sum(-1)                                   # erased gate -> FALSE
                tables[li]["C0"] = tables[li]["C0"] - d.sum(1).to(self.device)
        return tables

    def calibrate_means(self, m0):
        """Per layer and synapse index j: mean a = min(m,8) and b = max(m-8,0) of its input over images and positions."""
        sums = [None] * len(self.layers)
        x = (m0[:, None] if m0.dim() == 3 else m0).float().to(self.device)
        for li, e in enumerate(self.layers):
            if e["type"] == "conv":
                cols = F.unfold(x, e["kernel"], padding=e["padding_level0"])
                Ho = x.shape[2] + 2 * e["padding_level0"] - e["kernel"] + 1
            else:
                cols = x.reshape(x.shape[0], -1, 1)
            a, b = cols.clamp(max=8), (cols - 8).clamp(min=0)
            sums[li] = (a.mean((0, 2)).cpu(), b.mean((0, 2)).cpu())
            t = self.tables[li]
            c = t["C0"][None, :, None] + t["A"] @ a + t["B"] @ b
            if e["neuron"] != "thresholds":
                break
            c = c.view(x.shape[0], -1, Ho, Ho) if e["type"] == "conv" else c.squeeze(-1)
            x = self.neuron(c, li).float()
            if e.get("pool_after"):
                x = F.max_pool2d(x, 2)
        self.mean_ab = sums

    def neuron(self, c, li):
        thr, d = self.thr[li], self.dir[li]
        shape = (1, -1) + (1,) * (c.dim() - 2)
        up = (c[..., None] >= thr.view(*shape, L)).sum(-1)
        down = (c[..., None] <= thr.view(*shape, L)).sum(-1)
        return torch.where(d.view(shape) > 0, up, down)

    def forward(self, m0, site=None, fl=None, gen=None, tables=None):
        """m0: (B, H, W) or (B, C, H, W) input levels.  Returns the OUT counts (B, n_classes)."""
        tables = tables or self.tables
        x = (m0[:, None] if m0.dim() == 3 else m0).float().to(self.device)
        for li, e in enumerate(self.layers):
            t = tables[li]
            if site == "act":
                x = fl.draw(x, fl.word5_tab, gen)
            B = x.shape[0]
            if e["type"] == "conv":
                k, pad = e["kernel"], e["padding_level0"]
                cols = F.unfold(x, k, padding=pad)                                    # (B, n_in, P)
                real = F.unfold(torch.ones(1, *x.shape[1:], device=x.device), k, padding=pad) > 0
                Ho = x.shape[2] + 2 * pad - k + 1
            else:
                cols = x.reshape(B, -1, 1)
                real = torch.ones(1, cols.shape[1], 1, dtype=torch.bool, device=x.device)
            if site == "read":
                cols = torch.where(real, fl.draw(cols, fl.word5_tab, gen), cols)
            a, b = cols.clamp(max=8), (cols - 8).clamp(min=0)
            if site == "b2s":
                a = torch.where(real, fl.draw(a, fl.stream_tab, gen), a)
                b = torch.where(real, fl.draw(b, fl.stream_tab, gen), b)
            c = t["C0"][None, :, None] + t["A"] @ a + t["B"] @ b                    # (B, n_out, P)
            if site in ("stream", "stream_comp"):
                cin, N = t["Cin"][None, :, None], L * t["n_act"][None, :, None]
                ca = c - cin
                ca = ca - fl.binom(ca, gen) + fl.binom(N - ca, gen)
                if site == "stream_comp":                                           # undo E[c'] = (1-2p) c + p N
                    ca = (ca - fl.p * N) / (1 - 2 * fl.p)
                c = ca + cin
            elif site == "pp":
                idx = cols.long()
                n1 = torch.zeros((PP_BITS,) + c.shape, device=c.device)
                for mask, bits in t["pp"]:
                    for k, f in bits:
                        n1[k] += mask @ f[idx]
                n0 = t["n_act"][None, None, :, None] - n1
                for k in range(PP_BITS):
                    w = -(2.0 ** k) if k == PP_BITS - 1 else 2.0 ** k
                    c = c + w * (fl.binom(n0[k], gen) - fl.binom(n1[k], gen))
            if e["type"] == "conv":
                c = c.view(B, -1, Ho, Ho)
            if e["neuron"] != "thresholds":
                return c.flatten(1)
            x = self.neuron(c if e["type"] == "conv" else c.squeeze(-1), li).float()
            if e.get("pool_after"):
                x = F.max_pool2d(x, 2)


# ---------------------------------------------------------------------------------------------------- int8 baselines
def quant_layer(w, b, bn=None):
    if bn is not None:
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = w * s.view(-1, *([1] * (w.dim() - 1)))
        b = (b - bn.running_mean) * s + bn.bias
    scale = w.abs().flatten(1).amax(1) / 127
    q = torch.round(w / scale.view(-1, *([1] * (w.dim() - 1)))).clamp(-127, 127).long()
    return dict(q=q, scale=scale, b=b, conv=w.dim() == 4)


class Int8Net:
    def weights(self, l):
        return l["q"].float() * l["scale"].view(-1, *([1] * (l["q"].dim() - 1)))

    def faulty_weights(self, fl, gen):
        return [dict(l, q=fl.flip_int8(l["q"], gen)) for l in self.layers]

    @property
    def n_bits(self):
        return sum(l["q"].numel() for l in self.layers) * 8


class Int8LeNet(Int8Net):
    """tanh activations stored as int8 codes round(127 h); raw uint8 pixels."""

    def __init__(self, ckpt, device):
        from conversion.lenet import load_fp
        fp = load_fp(ckpt)
        self.device = device
        self.layers = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in quant_layer(m.weight.detach(), m.bias.detach(), bn).items()}
                       for m, bn in ((fp.c1, fp.bn1), (fp.c3, fp.bn3), (fp.c5, fp.bn5), (fp.f6, fp.bn6), (fp.fo, None))]

    def forward(self, pixels, site=None, fl=None, gen=None, layers=None):
        layers = layers or self.layers
        px = pixels.long().to(self.device)
        if site == "act":
            px = fl.flip(px, 8, gen)
        h = F.pad(px[:, None].float() / 127.5 - 1, (2, 2, 2, 2), value=-1.0)
        for i, l in enumerate(layers):
            w = self.weights(l)
            z = F.conv2d(h, w, l["b"]) if l["conv"] else F.linear(h, w, l["b"])
            if i == len(layers) - 1:
                return z
            h = torch.tanh(z.flatten(1) if i == 2 else z)
            if i < 2:
                h = F.max_pool2d(h, 2)
            code = torch.round(h * 127).clamp(-127, 127).long()
            if site == "act":
                code = fl.flip_int8(code, gen)
            h = code.float() / 127


class Int8VGG(Int8Net):
    """ReLU activations stored as uint8 codes round(h / s_l), s_l = max over calibration images / 255 per layer."""

    def __init__(self, ckpt, device, calib_pixels):
        from models.teacher_vgg import load_cifar_vgg16_bn
        m = load_cifar_vgg16_bn(os.path.expanduser(ckpt))
        self.device = device
        self.mean, self.std = m.mean.to(device), m.std.to(device)
        convs = [l for l in m.features if isinstance(l, torch.nn.Conv2d)]
        bns = [l for l in m.features if isinstance(l, torch.nn.BatchNorm2d)]
        fcs = [l for l in m.classifier if isinstance(l, torch.nn.Linear)]
        self.pool = [i in (1, 3, 6, 9, 12) for i in range(13)] + [False] * 3
        self.layers = [quant_layer(c.weight.detach(), c.bias.detach(), b) for c, b in zip(convs, bns)]
        self.layers += [quant_layer(f.weight.detach(), f.bias.detach()) for f in fcs]
        self.layers = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in l.items()} for l in self.layers]
        self.act_scale = [1.0] * (len(self.layers) - 1)
        mx = torch.zeros(len(self.layers) - 1)
        for i in range(0, len(calib_pixels), 128):
            for li, h in enumerate(self.forward(calib_pixels[i:i + 128], trace=True)):
                mx[li] = max(mx[li], float(h.max()))
        self.act_scale = (mx / 255).tolist()

    def forward(self, pixels, site=None, fl=None, gen=None, layers=None, trace=False):
        layers = layers or self.layers
        px = pixels.long().to(self.device)
        if site == "act":
            px = fl.flip(px, 8, gen)
        h = (px.float() / 255 - self.mean) / self.std
        acts = []
        for i, l in enumerate(layers):
            w = self.weights(l)
            z = F.conv2d(h, w, l["b"], padding=1) if l["conv"] else F.linear(h, w, l["b"])
            if i == len(layers) - 1:
                return acts if trace else z
            h = F.relu(z)
            if self.pool[i]:
                h = F.max_pool2d(h, 2)
            if i == 12:
                h = h.flatten(1)
            if trace:
                acts.append(h)
                continue
            s = self.act_scale[i]
            code = torch.round(h / s).clamp(0, 255).long()
            if site == "act":
                code = fl.flip(code, 8, gen)
            h = code.float() * s


# ---------------------------------------------------------------------------------------------------- driver
def batched(fn, n, bs):
    return torch.cat([fn(slice(i, min(i + bs, n))).cpu() for i in range(0, n, bs)])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="lenet")
    ap.add_argument("--n", type=int, default=10000, help="evaluate the first n test images")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--static_trials", type=int, default=5)
    ap.add_argument("--ps", default="1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,2e-1")
    ap.add_argument("--sites", default="sc:stream,sc:stream_comp,tern:pp,sc:b2s,tern:read,sc:act,int8:act,sc:param,int8:param")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--update", action="store_true", help="replace only the swept sites' rows in an existing sweep.json")
    args = ap.parse_args()
    M = MODELS[args.model]
    out = args.out or os.path.join(ROOT, "results/fault_injection", args.model)
    bs = args.batch or (500 if args.model == "lenet" else 50)
    dev = torch.device(args.device)

    raw = np.load(os.path.join(ROOT, M["dir"], "data", M["raw"]))
    golden = np.load(os.path.join(ROOT, M["dir"], "data", "golden_all_L16.npz"))
    n = args.n
    pixels = torch.tensor(raw["pixels"][:n].astype(np.int64))
    labels = torch.tensor(raw["labels"][:n].astype(np.int64))
    m0 = torch.tensor(ref.quantize_pixels(raw["pixels"][:n], L))

    gn = GateNet(os.path.join(ROOT, M["dir"], "model"), dev)
    t0 = time.time()
    counts = batched(lambda s: gn.forward(m0[s]), n, bs)
    bad = int((counts != torch.tensor(golden["OUT_count"][:n].astype(np.float32))).sum())
    print(f"clean gate net OUT counts vs golden: {bad} mismatches on {n} images ({time.time() - t0:.1f} s)", flush=True)
    if bad or args.check_only:
        return 1 if bad else 0
    if args.model == "lenet":
        i8 = Int8LeNet(os.path.join(ROOT, M["fp"]), dev)
    else:
        calib = torch.tensor(raw["pixels"][5000:5512].astype(np.int64))                     # labels never read
        assert n <= 5000
        i8 = Int8VGG(M["fp"], dev, calib)

    def acc(logits):
        return float((logits.argmax(1) == labels).float().mean())

    if any("+mean" in spec for spec in args.sites.split(",")):
        gn.calibrate_means(torch.tensor(ref.quantize_pixels(raw["pixels"][5000:5512], L)))  # labels never read
    clean = {"sc": acc(counts), "int8": acc(batched(lambda s: i8.forward(pixels[s]), n, bs))}
    clean["tern"] = clean["sc"]
    print("clean accuracy", clean, flush=True)

    ps = [float(v) for v in args.ps.split(",")]
    os.makedirs(out, exist_ok=True)
    rows, kept = [], []
    if args.update:
        swept = {tuple(spec.split(":")) for spec in args.sites.split(",")}
        kept = [r for r in json.load(open(os.path.join(out, "sweep.json")))["rows"] if (r["design"], r["site"]) not in swept]
    chance = 1.2 / int(labels.max() + 1)
    for spec in args.sites.split(","):
        design, site = spec.split(":")
        static = site.startswith("param")
        for p in ps:
            if rows and rows[-1]["design"] == design and rows[-1]["site"] == site and rows[-1]["mean"] < chance:
                break                                                               # at chance: larger p adds nothing
            fl, accs = Faults(p, dev), []
            for trial in range(args.static_trials if static else args.trials):
                gen = torch.Generator(device=dev).manual_seed(zlib.crc32(f"{args.model}/{design}/{site}/{p}/{trial}".encode()))
                t0 = time.time()
                if design == "int8":
                    W = i8.faulty_weights(fl, gen) if static else None
                    pred = batched(lambda s: i8.forward(pixels[s], None if static else site, fl, gen, W), n, bs)
                else:
                    if static:
                        scheme, _, off = site[len("param"):].lstrip("_").partition("+")
                        T = gn.faulty_tables(fl, gen, scheme or "raw", off or None)
                    else:
                        T = None
                    pred = batched(lambda s: gn.forward(m0[s], None if static else site, fl, gen, T), n, bs)
                accs.append(acc(pred))
                dt = time.time() - t0
            row = dict(design=design, site=site, p=p, mean=float(np.mean(accs)), std=float(np.std(accs)),
                       min=float(np.min(accs)), trials=len(accs), accs=accs)
            rows.append(row)
            print(f"{design:5s} {site:11s} p={p:<7g} acc {row['mean'] * 100:6.2f} +- {row['std'] * 100:4.2f}"
                  f"  ({dt:.1f} s/trial)", flush=True)
        json.dump(dict(meta=dict(model=args.model, n_images=n, clean=clean, gate_bits=gn.n_bits,
                                 int8_weight_bits=i8.n_bits, args=vars(args)), rows=kept + rows),
                  open(os.path.join(out, "sweep.json"), "w"), indent=1)
    with open(os.path.join(out, "sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "site", "p", "mean_acc", "std_acc", "min_acc", "trials"])
        for r in kept + rows:
            w.writerow([r["design"], r["site"], r["p"], f"{r['mean']:.4f}", f"{r['std']:.4f}", f"{r['min']:.4f}",
                        r["trials"]])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
