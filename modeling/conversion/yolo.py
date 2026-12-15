r"""
FP32 darknet YOLOv3-tiny (COCO) -> hard shared-source gate network (CPC), post-training: the VGG16 conversion
(conversion/vgg.py) carried to a darknet DAG with leaky activations and linear detection heads.

Teacher: conversion/darknet.DarknetNet with the released anchor masks.  Student: every [convolutional] becomes a gate
layer with the mechanism unchanged (L = 16, one de Bruijn state per layer, exact APC, 16 integer thresholds per output
channel); max-pool, nearest upsample and route act on levels.  What differs from VGG:
* Leaky ReLU.  A hidden unit's level is m = Q17(h / step_c + k) with step_c = hi_c / (16 - k): a per-channel range hi_c
  and one zero level k, so level m stands for step_c (m - k), FP 0 is exactly level k and the teacher's zero padding
  of a hidden layer is the pad level k (the hardware pads with a per-layer level).  k = 0 clips the negative side.
  Q17(p) = #{j : (j + .5)/16 < p} (to_level_p).  Any monotone neuron folds into the thresholds, so the grid is free.
* The input image is m = Q17(p) of the letterboxed RGB value p in [0, 1]: black padding = level 0, the 0.5 letterbox
  fill = level 8.  Value tables per tensor: (step, kz) per channel; routes concatenate them.
* 1x1 convs (no padding), the size-2 stride-1 max-pool (max over the in-bounds taps, = on levels because the grid is
  monotone), upsample and route are level copies.
* Heads (layers 15, 22, linear): their integer counts c go to the ARM, logit = A_c (2c/L - n_in) + B_c per channel, so
  unlike VGG's OUT there is no shared-scale constraint.
Layer reconstruction gains use the rank-3 gate identity phi_g(x) = c_g + alpha_g min(x, 0) + beta_g max(x, 0): the
residual r enters only through S0 = sum r, S- = sum r min(x_i, 0), S+ = sum r max(x_i, 0) per (output, synapse), two
conv2d_weight calls per sweep instead of VGG's 17 level masks; the quadratic term uses the level histogram H as before.
"""
import math
import torch
import torch.nn.functional as F
from conversion.gate_dictionary import phi, abc, basis, L, XNEG, XPOS
from conversion.darknet import maxpool, upsample
from stochastic.exact_inference_cnn import fold_thresholds
from stochastic.gate_streams import TT

GRID = (torch.arange(L, dtype=torch.float32) + 0.5) / L


def to_level_p(p):
    """Level of a stream probability, the deployed rule m = #{k : (k + .5)/16 < p}, on any device."""
    return torch.searchsorted(GRID.to(p.device), p.contiguous())


def _v(t):
    return t.view(1, -1, 1, 1)


def _custom_basis():
    """The active gate table's level basis (17, 3) when it is not the deployed [min(x,0), max(x,0), 1] (another
    random-source arrangement, conversion/lenet_streams.py), else None."""
    b = basis()
    return None if torch.equal(b[:, 0], XNEG) and torch.equal(b[:, 1], XPOS) else b


def quantize(h, step, kz):
    """Levels (float) of FP values h (B, C, H, W) on the grid value(m) = step_c (m - kz_c)."""
    return to_level_p(((h / _v(step) + _v(kz)) / L).clamp(0, 1)).float()


def dequantize(m, step, kz):
    return _v(step) * (m - _v(kz))


def pad_const(t, pad, val):
    """Pad (B, C, H, W) by `pad` on every side with the per-channel constant val (C,)."""
    return t if not pad else F.pad(t - _v(val), (pad,) * 4) + _v(val)


def fit_range(h, k, fracs=None, max_positions=1 << 18, mode="mse"):
    """Per-channel hi (and its mean squared error) of the grid step = hi / (16 - k) on the calibration activations h
    (B, C, H, W); k scalar or per channel.  mode 'mse': hi minimising E[(h - step (m - k))^2] over a grid of clipping
    fractions; 'mse0.8' etc.: that hi times 0.8 (clips harder); 'max': no clipping; 'p0.9999' etc.: that quantile of the
    channel's values (clips only the far tail)."""
    C = h.shape[1]
    hc = h.transpose(0, 1).reshape(C, -1)
    if hc.shape[1] > max_positions:
        hc = hc[:, torch.randperm(hc.shape[1], device=h.device)[:max_positions]]
    kz = torch.as_tensor(k, dtype=torch.float32, device=h.device).expand(C).contiguous()
    mx = hc.max(1).values.clamp(min=1e-6)
    def err_of(hi):
        step = hi / (L - kz)
        return ((hc - dequantize(quantize(hc[None, :, :, None], step, kz), step, kz)[0, :, :, 0]) ** 2).mean(1)

    if not mode.startswith("mse"):
        hi = mx if mode == "max" else hc.sort(1).values[:, int(float(mode[1:]) * (hc.shape[1] - 1))].clamp(min=1e-6)
        return hi, err_of(hi)
    fracs = fracs or [0.04 * 1.15 ** i for i in range(24)] + [1.0]
    best, err_best = mx.clone(), torch.full_like(mx, float("inf"))
    for f in fracs:
        hi = mx * min(f, 1.0)
        step = hi / (L - kz)
        q = dequantize(quantize(hc[None, :, :, None], step, kz), step, kz)[0, :, :, 0]
        err = ((hc - q) ** 2).mean(1)
        better = err < err_best
        best, err_best = torch.where(better, hi, best), torch.where(better, err, err_best)
    if mode != "mse":
        best = best * float(mode[3:])
        err_best = err_of(best)
    return best, err_best


def head_kinds(n_out, classes):
    """Per head channel: True where the decode applies the logistic (x, y, objectness, classes), False for w, h (exp)."""
    k = torch.ones(n_out, dtype=torch.bool)
    per = 5 + classes
    for a0 in range(0, n_out - per + 1, per):
        k[a0 + 2:a0 + 4] = False
    return k


@torch.no_grad()
def fit_head_affine(u, y, prob, iters=30, max_positions=1 << 17):
    """Per-channel logit = A u + B of a head from its gate sums u and the teacher's values y (B, C, H, W).  Channels
    the decode passes through the logistic (prob True) minimise the cross-entropy to the teacher's probability
    sigmoid(y) (damped Newton, 2 parameters per channel); the others (w, h, exp-decoded) are least squares.  Least
    squares on logits shrinks rare large logits toward the mean when u is an imperfect copy of the teacher, so no
    objectness clears darknet's .005 threshold; matching the decoded probability keeps the tail."""
    C = u.shape[1]
    uc, yc = (t.transpose(0, 1).reshape(C, -1).cpu().double() for t in (u, y))
    if uc.shape[1] > max_positions:
        idx = torch.randperm(uc.shape[1])[:max_positions]
        uc, yc = uc[:, idx], yc[:, idx]
    mu, mz = yc.mean(1), uc.mean(1)
    var = ((uc - mz[:, None]) ** 2).mean(1)
    A = torch.where(var > 1e-12, ((uc - mz[:, None]) * (yc - mu[:, None])).mean(1) / var.clamp(min=1e-12), 0 * var)
    B = mu - A * mz
    pc = prob.cpu()
    if pc.any():
        up, tp = uc[pc], torch.sigmoid(yc[pc])
        a, b = A[pc].clone(), B[pc].clone()
        loss = lambda a, b: (F.softplus(a[:, None] * up + b[:, None]) - tp * (a[:, None] * up + b[:, None])).mean(1)
        for _ in range(iters):
            p = torch.sigmoid(a[:, None] * up + b[:, None])
            g, w = p - tp, p * (1 - p)
            ga, gb = (g * up).mean(1), g.mean(1)
            haa, hab, hbb = (w * up * up).mean(1), (w * up).mean(1), w.mean(1)
            lam = 1e-6 * (haa + hbb) + 1e-12                   # ridge: the curvature vanishes where p saturates
            det = (haa + lam) * (hbb + lam) - hab * hab
            da, db = ((hbb + lam) * ga - hab * gb) / det, ((haa + lam) * gb - hab * ga) / det
            l0, step = loss(a, b), torch.ones_like(a)          # backtracking: every accepted step lowers the loss
            done = torch.zeros_like(a, dtype=torch.bool)
            na, nb = a.clone(), b.clone()
            for _ in range(40):
                ca, cb = a - step * da, b - step * db
                ok = (loss(ca, cb) <= l0) & ~done
                na, nb, done = torch.where(ok, ca, na), torch.where(ok, cb, nb), done | ok
                if done.all():
                    break
                step = torch.where(done, step, step / 2)
            a, b = na, nb
        A[pc], B[pc] = a, b
    return A.float().to(u.device), B.float().to(u.device)


def fit_scale(Y, Z, W=None):
    """Closed-form Y ~= s Z + t per channel of (B, C, H, W), least squares weighted by W (same shape) if given."""
    d = (0, 2, 3)
    if W is None:
        mY, mZ = Y.mean(d, keepdim=True), Z.mean(d, keepdim=True)
        cov, var = ((Y - mY) * (Z - mZ)).mean(d), ((Z - mZ) ** 2).mean(d)
    else:
        sw = W.sum(d, keepdim=True).clamp(min=1e-12)
        mY, mZ = (W * Y).sum(d, keepdim=True) / sw, (W * Z).sum(d, keepdim=True) / sw
        cov, var = (W * (Y - mY) * (Z - mZ)).sum(d) / sw.view(-1), (W * (Z - mZ) ** 2).sum(d) / sw.view(-1)
    s = torch.where(var > 1e-12, cov / var.clamp(min=1e-12), torch.zeros_like(cov))
    return s, mY.reshape(-1) - s * mZ.reshape(-1)


def leaky_weight(Y, e):
    """Gauss-Newton weight of the h-space error for a leaky layer: leaky'(z)^2 of the teacher's z = A_T Y + B_T
    (1 where z > 0, 0.01 below), so the reconstruction spends its moves where the activation passes them on."""
    A_T, B_T = e["mod"].fold()
    return torch.where(_v(A_T) * Y + _v(B_T) > 0, 1.0, 0.01)


# ------------------------------------------------------------------------------------------------ converted network
class ConvertedYOLO:
    """A DarknetNet whose convs are gate layers once set.  Conv i: gates[i] (n_out, n_in) in (c, ky, kx) order, kern[i]
    (alpha, beta kernels, constant), A[i], B[i]: z = A u + B on the gate sum u (u = 2 count / L - n_in); step[i], kz[i]:
    the level grid of its leaky output (heads have none).  Unconverted convs run the teacher."""

    def __init__(self, net):
        self.net = net
        self.dev = net.convs[0].weight.device
        self.gates, self.kern, self.A, self.B, self.step, self.kz = {}, {}, {}, {}, {}, {}
        self.feat = {}                      # conv i -> level basis (17, 3) of another random-source table, or None
        self.heads = [e["src"][0] for e in net.layers if e["type"] == "yolo"]

    def conv(self, i):
        return i in self.gates

    def set_range(self, i, hi, k):
        kz = torch.as_tensor(k, dtype=torch.float32, device=self.dev).expand(hi.numel()).contiguous()
        self.step[i], self.kz[i] = (hi.to(self.dev).float() / (L - kz)).contiguous(), kz

    def meta(self, i):
        """(step, kz) per channel of layer i's output (i = -1: the image)."""
        if i < 0:
            return torch.full((3,), 1.0 / L, device=self.dev), torch.zeros(3, device=self.dev)
        e = self.net.layers[i]
        if e["type"] == "conv":
            return self.step[i], self.kz[i]
        if e["type"] == "route":
            ms = [self.meta(j) for j in e["src"]]
            return torch.cat([m[0] for m in ms]), torch.cat([m[1] for m in ms])
        return self.meta(e["src"][0])

    @torch.no_grad()
    def set_layer(self, i, gates, s, t):
        mod = self.net.layers[i]["mod"]
        shp = mod.weight.shape
        gates = gates.to(self.dev).long()
        ab = abc().to(self.dev, torch.float32)[gates]                                       # (out, n_in, 3)
        self.gates[i] = gates
        self.kern[i] = (ab[..., 0].reshape(shp).contiguous(), ab[..., 1].reshape(shp).contiguous(), ab[..., 2].sum(1))
        fb = _custom_basis()                                                                # the table active now
        self.feat[i] = None if fb is None else fb.to(self.dev, torch.float32).clone()
        A_T, B_T = mod.fold()
        s, t = s.to(self.dev).float().expand(shp[0]), t.to(self.dev).float().expand(shp[0])
        self.A[i], self.B[i] = A_T * s, A_T * t + B_T

    def gate_u(self, i, m):
        """u = sum over the patch of phi(x), x = 2m/L - 1, input padded with its pad level.  A conv set on another
        random-source table reads that table's level features instead of min(x, 0), max(x, 0)."""
        e = self.net.layers[i]
        wa, wb, cs = self.kern[i]
        mp = pad_const(m, e["pad"], self.meta(e["src"][0])[1])
        if self.feat.get(i) is None:
            x = 2 * mp / L - 1
            xa, xb = x.clamp(max=0), x.clamp(min=0)
        else:
            ml = mp.round().long()
            xa, xb = self.feat[i][:, 0][ml], self.feat[i][:, 1][ml]
        st = e["stride"]
        return F.conv2d(xa, wa, stride=st) + F.conv2d(xb, wb, stride=st) + _v(cs)

    def forward(self, x, quant="all", record=None, stop_at=None, stop_pre=None):
        """x (B, 3, H, W) letterboxed RGB in [0, 1].  quant: 'none' (FP; converted layers still read levels), 'input'
        (17-level image), 'all' (every conv input on its grid: the deployed network).  Returns the heads (FP logits);
        with record (layer indices) also {i: output FP values}.  stop_at=i: conv i's FP input; stop_pre=i: conv i's
        pre-activation (teacher: pre-BN y; converted: u)."""
        outs, heads, rec = {-1: x}, [], {}
        for e in self.net.layers:
            i, t = e["i"], e["type"]
            if t == "route":
                h = torch.cat([outs[j] for j in e["src"]], 1)
            else:
                inp = outs[i - 1]
                if t == "conv":
                    if stop_at == i:
                        return inp
                    lvl = self.conv(i) or quant == "all" or (quant == "input" and i == 0)
                    if lvl:
                        step, kz = self.meta(i - 1)
                        m = quantize(inp, step, kz)
                    if self.conv(i):
                        u = self.gate_u(i, m)
                        if stop_pre == i:
                            return u
                        z = _v(self.A[i]) * u + _v(self.B[i])
                    else:
                        y = e["mod"].pre(dequantize(m, step, kz) if lvl else inp)
                        if stop_pre == i:
                            return y
                        z = e["mod"].z(y)
                    h = e["mod"].act(z)
                elif t == "maxpool":
                    h = maxpool(inp, e["size"], e["stride"], e["padding"])
                elif t == "upsample":
                    h = upsample(inp, e["stride"], e["scale"])
                else:
                    h = inp
                    heads.append(inp)
            outs[i] = h
            if record is not None and i in record:
                rec[i] = h
            if i - 1 >= 0 and i - 1 not in self.net.saved:
                del outs[i - 1]
        return (heads, rec) if record is not None else heads

    # -------------------------------------------------------------------------------------------------- export
    @torch.no_grad()
    def export_cfg(self):
        """The deployed network: per darknet layer its geometry; per conv gates, input pad level, and either integer
        thresholds + direction (hidden) or the head affine logit = A (2c/L - n_in) + B."""
        layers = []
        for e in self.net.layers:
            d = {k: e[k] for k in ("i", "type", "src", "in_ch", "out_ch", "in_hw", "out_hw")}
            if e["type"] == "conv":
                i, shp = e["i"], e["mod"].weight.shape
                d.update(k=e["k"], stride=e["stride"], pad=e["pad"], gates=self.gates[i].cpu(), n_out=shp[0],
                         n_in=shp[1] * shp[2] * shp[3], pad_level=self.meta(e["src"][0])[1].cpu())
                A, B = self.A[i].cpu(), self.B[i].cpu()
                if e["act"] == "linear":
                    d["head"] = (A, B)
                else:
                    step, kz = self.step[i].cpu(), self.kz[i].cpu()
                    d["dir"] = torch.where(A < 0, -1, 1)
                    f = lambda u, A=A, B=B, step=step, kz=kz: \
                        2 * ((F.leaky_relu(A * u + B, 0.1) / step + kz) / L).clamp(0, 1) - 1
                    d["thr"] = fold_thresholds(f, d["n_in"], d["n_out"], L, d["dir"])
                    d["step"], d["kz"] = step, kz
            elif e["type"] == "maxpool":
                d.update(size=e["size"], stride=e["stride"], padding=e["padding"])
            elif e["type"] == "upsample":
                d.update(stride=e["stride"])
            layers.append(d)
        return {"L": L, "layers": layers}


# ---------------------------------------------------------------------------------------- fast exact integer runner
def prepare_fast(cfg, device, tables=None):
    """Integer weights of the ternary identity: count = k0 + conv(a, wa) + conv(b, wb), a = min(m, 8), b = max(m-8, 0).
    tables {conv i: table} of another random-source arrangement (conversion/lenet_streams.py): a = cm(m), b = n11(m),
    count = sum k + conv(cm(m), p) + conv(n11(m), q), padding at the input's pad level."""
    out = {}
    for d in cfg["layers"]:
        if d["type"] != "conv":
            continue
        shp = (d["n_out"], d["in_ch"], d["k"], d["k"])
        kz = d["pad_level"].float()
        if tables is None:
            f = TT[d["gates"]].float()
            q = {"k0": (8 * (f[..., 0] + f[..., 1]).sum(1)).to(device),
                 "wa": (f[..., 3] - f[..., 1]).reshape(shp).to(device), "wb": (f[..., 2] - f[..., 0]).reshape(shp).to(device),
                 "pad_a": kz.clamp(max=8).to(device), "pad_b": (kz - 8).clamp(min=0).to(device)}
        else:
            tb, g = tables[d["i"]], d["gates"].long()
            q = {"k0": tb["k"][g].sum(1).float().to(device), "wa": tb["p"][g].float().reshape(shp).to(device),
                 "wb": tb["q"][g].float().reshape(shp).to(device), "pad_lv": kz.to(device),
                 "fa": tb["cm"].float().to(device), "fb": tb["n11"].float().to(device)}
        if "thr" in d:
            q["thr"], q["dir"] = d["thr"].float().t().contiguous().to(device), (d["dir"] > 0).to(device)
        out[d["i"]] = q
    return out


@torch.no_grad()
def run_fast(cfg, prep, m0, record=False):
    """Image levels m0 (B, 3, H, W) -> head counts [(B, n_out, H, W) int64] and, with record, {conv i: output levels}.
    Every sum is an integer < 2^24, so float32 is exact."""
    outs, heads, rec = {-1: m0.float()}, [], {}
    saved = {j for d in cfg["layers"] if d["type"] == "route" for j in d["src"]}
    for d in cfg["layers"]:
        i, t = d["i"], d["type"]
        if t == "route":
            h = torch.cat([outs[j] for j in d["src"]], 1)
        else:
            inp = outs[i - 1]
            if t == "conv":
                q = prep[i]
                if "fa" in q:                                      # another random-source table: level features
                    ml = pad_const(inp, d["pad"], q["pad_lv"]).round().long()
                    a, b = q["fa"][ml], q["fb"][ml]
                else:
                    a = pad_const(inp.clamp(max=8), d["pad"], q["pad_a"])
                    b = pad_const((inp - 8).clamp(min=0), d["pad"], q["pad_b"])
                c = F.conv2d(a, q["wa"], stride=d["stride"]) + F.conv2d(b, q["wb"], stride=d["stride"]) + _v(q["k0"])
                if "thr" in q:
                    thr, up = q["thr"], q["dir"].view(-1, 1, 1)
                    h = torch.zeros_like(c)
                    for k in range(L):
                        h += torch.where(up, c >= thr[k].view(-1, 1, 1), c <= thr[k].view(-1, 1, 1)).float()
                    if record:
                        rec[i] = h
                else:
                    h = c
            elif t == "maxpool":
                h = maxpool(inp, d["size"], d["stride"], d["padding"])
            elif t == "upsample":
                h = upsample(inp, d["stride"])
            else:
                h = inp
                heads.append(inp.round().long())
        outs[i] = h
        if i - 1 >= 0 and i - 1 not in saved:
            del outs[i - 1]
    return (heads, rec) if record else heads


def head_logits(cfg, counts):
    """Head counts -> FP logits, logit = A (2c/L - n_in) + B (what the ARM does before decode)."""
    out, hd = [], [d for d in cfg["layers"] if d["type"] == "conv" and "head" in d]
    for d, c in zip(hd, counts):
        A, B = (v.to(c.device) for v in d["head"])
        out.append(_v(A) * (2 * c.float() / cfg["L"] - d["n_in"]) + _v(B))
    return out


# ---------------------------------------------------------------------------------------- per-layer mapping tools
def _geom(e):
    return tuple(e["mod"].weight.shape), e["stride"], e["pad"]


def patch_inputs(lev, kz, pad):
    """The active gate table's two level features of the padded inputs (padding at level kz): min(x, 0), max(x, 0) of
    x = 2m/L - 1 for the deployed table, cm(m), n11(m) for another random-source arrangement."""
    m = pad_const(lev.float(), pad, kz)
    if _custom_basis() is None:
        x = 2 * m / L - 1
        return x.clamp(max=0), x.clamp(min=0)
    bs = basis().to(lev.device, torch.float32)
    ml = m.round().long()
    return bs[:, 0][ml], bs[:, 1][ml]


def gate_output(lev, kz, gates, e, xs=None):
    """u (B, out, Ho, Wo) of hard gates on input levels (exact)."""
    shp, st, pad = _geom(e)
    ab = abc().to(lev.device, torch.float32)[gates]
    xn, xp = patch_inputs(lev, kz, pad) if xs is None else xs
    return (F.conv2d(xn, ab[..., 0].reshape(shp), stride=st) + F.conv2d(xp, ab[..., 1].reshape(shp), stride=st)
            + _v(ab[..., 2].sum(1)))


def level_hist(lev, kz, e, W=None):
    """(n_in, 17): number of (image, output position) pairs at which synapse input i is at level m (padding included).
    With per-output weights W (B, out, Ho, Wo): (out, n_in, 17), the W-weighted counts of every output channel."""
    shp, st, pad = _geom(e)
    P = pad_const(lev.float(), pad, kz)
    Ho, Wo = (P.shape[2] - shp[2]) // st + 1, (P.shape[3] - shp[3]) // st + 1
    g = torch.ones(P.shape[0], 1, Ho, Wo, device=P.device) if W is None else W
    ws = (g.shape[1],) + shp[1:]
    H = torch.stack([torch.nn.grad.conv2d_weight((P == m).float(), ws, g, stride=st).reshape(ws[0], -1)
                     for m in range(L + 1)], -1)
    return H[0] if W is None else H


def residual_moments(xs, r, e):
    """S0 (out,), S- and S+ (out, n_in): sums of r, r min(x_i, 0), r max(x_i, 0) over images and positions."""
    shp, st, _ = _geom(e)
    Sm = torch.nn.grad.conv2d_weight(xs[0], shp, r, stride=st).reshape(shp[0], -1)
    Sp = torch.nn.grad.conv2d_weight(xs[1], shp, r, stride=st).reshape(shp[0], -1)
    return r.sum((0, 2, 3)), Sm, Sp


def best_moves(S0, Sm, Sp, H, gates, s, cj=64):
    """Exact SSE decrease of the best single-gate change of every synapse, and that gate:
    gain = 2 s sum r (phi_g - phi_cur) - s^2 sum (phi_g - phi_cur)^2.  H: level histogram (1, n_in, 17), or per output
    channel (out, n_in, 17) for a weighted SSE (then S0, S-, S+ are sums of the weighted residual)."""
    PH = phi().to(Sm.device, torch.float32)
    PH2, AB = PH * PH, abc().to(Sm.device, torch.float32)
    n_out, n_in = gates.shape
    bg = torch.empty(n_out, n_in, device=Sm.device)
    bk = torch.empty(n_out, n_in, dtype=torch.long, device=Sm.device)
    for j0 in range(0, n_out, cj):
        g0 = gates[j0:j0 + cj]
        cur, ab = PH[g0], AB[g0]
        lin = (Sm[j0:j0 + cj, :, None] * (AB[:, 0] - ab[..., 0:1]) + Sp[j0:j0 + cj, :, None] * (AB[:, 1] - ab[..., 1:2])
               + S0[j0:j0 + cj, None, None] * (AB[:, 2] - ab[..., 2:3]))
        Hj = H if H.shape[0] == 1 else H[j0:j0 + cj]
        Hc = Hj * cur
        quad = Hj @ PH2.t() - 2 * Hc @ PH.t() + (Hc * cur).sum(-1, keepdim=True)
        sj = s[j0:j0 + cj].view(-1, 1, 1)
        bg[j0:j0 + cj], bk[j0:j0 + cj] = (2 * sj * lin - sj ** 2 * quad).max(-1)
    return bg, bk


def metrics(Y, Zs, e):
    """nMSE / cosine of the layer output after the teacher's BN (z); for leaky layers also after the activation."""
    A_T, B_T = e["mod"].fold()
    zY, zH = _v(A_T) * Y + _v(B_T), _v(A_T) * Zs + _v(B_T)
    r = {"nmse_z": (((zY - zH) ** 2).sum() / (zY ** 2).sum()).item(),
         "cos_z": ((zY * zH).sum() / (zY.norm() * zH.norm()).clamp(min=1e-30)).item()}
    if e["act"] == "leaky":
        hY, hH = F.leaky_relu(zY, 0.1), F.leaky_relu(zH, 0.1)
        r["nmse_h"] = (((hY - hH) ** 2).sum() / (hY ** 2).sum().clamp(min=1e-30)).item()
    return r


def fmt(r, s=None):
    txt = " ".join(f"{k}={v:.4f}" for k, v in r.items())
    return txt + ("" if s is None else f" s=[{float(s.min()):.4g}, {float(s.max()):.4g}]")


@torch.no_grad()
def local_search(lev, kz, Y, gates, s, t, e, frac, iters, sweeps, log=print, cj=64, W=None):
    """Layer reconstruction (method 3 of the LeNet/VGG conversion) with rank-3 gains: batch-greedy moves of the best
    single-gate changes, K per channel per sweep adapted (/4 on failure, x2 on success), per-channel fallback to the
    single best move, then a closed-form channel scale; repeated `iters` times.  W: per-position weights of the SSE
    (e.g. leaky_weight), None = plain SSE."""
    n_out, n_in = gates.shape
    K = max(1, math.ceil(frac * n_in))
    H = level_hist(lev, kz, e)[None] if W is None else level_hist(lev, kz, e, W)
    xs = patch_inputs(lev, kz, e["pad"])
    Wt = torch.ones_like(Y) if W is None else W
    sse = lambda Z, s, t: (Wt * (Y - Z * _v(s) - _v(t)) ** 2).sum((0, 2, 3))
    Z = gate_output(lev, kz, gates, e, xs)
    rows = torch.arange(n_out, device=Y.device)[:, None].expand(n_out, K)
    rank = torch.arange(K, device=Y.device)[None, :]
    kj = torch.full((n_out,), K, device=Y.device)
    for it in range(iters):
        moves, sw = 0, -1
        for sw in range(sweeps):
            e_old = sse(Z, s, t)
            bg, bk = best_moves(*residual_moments(xs, Wt * (Y - Z * _v(s) - _v(t)), e), H, gates, s, cj)
            val, idx = bg.topk(K, dim=1)
            ok = val > 1e-7 * e_old.view(-1, 1)
            if not ok.any():
                break
            sel = ok & (rank < kj[:, None])
            new = gates.clone()
            new[rows[sel], idx[sel]] = bk[rows[sel], idx[sel]]
            Zn = gate_output(lev, kz, new, e, xs)
            bad = (sse(Zn, s, t) > e_old) & sel.any(1)
            good = sel.any(1) & ~bad
            kj[good] = (2 * kj[good]).clamp(max=K)
            if bad.any():
                j = bad.nonzero()[:, 0]
                kj[j] = (kj[j] // 4).clamp(min=1)
                new[j] = gates[j]
                new[j, idx[j, 0]] = bk[j, idx[j, 0]]
                Zn = gate_output(lev, kz, new, e, xs)
            moves += int((new != gates).sum())
            gates, Z = new, Zn
        s, t = fit_scale(Y, Z, W)
        log(f"    recon iter {it + 1}: {moves} gate changes in {sw + 1} sweeps  " + fmt(metrics(Y, Z * _v(s) + _v(t), e), s))
    return gates, s, t
