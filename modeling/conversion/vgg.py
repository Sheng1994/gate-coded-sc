r"""
FP32 VGG16-BN (CIFAR-10, ReLU) -> hard shared-source gate VGG16 (CPC): the LeNet-5 conversion carried to 16 layers.

Teacher: models/teacher_vgg.CifarVGG16BN (chenyaofo, 93.63% test): 13 x [conv 3x3 pad 1 + bias -> BN -> ReLU], 2x2
max-pool after conv 1, 3, 6, 9, 12, then FC 512-512 ReLU, 512-512 ReLU, 512-10 (dropout = identity at inference).
Student: the same 16 layers as gate layers with the existing mechanism unchanged (L = 16, one de Bruijn state per
layer, R = [s < 8], exact APC, 16 integer thresholds per channel, 2x2 pool = OR of bits, padding level 0).

What differs from LeNet, handled without touching the mechanism:
* ReLU instead of tanh.  A hidden unit's level is m = Q17(clamp(ReLU(z) / a_c, 0, 1)) with a per-channel range a_c,
  and level m stands for the FP value a_c * m / 16.  Level 0 is exactly 0 - most ReLU outputs, and the teacher's zero
  padding of hidden layers.  Any monotone neuron folds into the thresholds, so the range costs nothing; it is set per
  channel to minimise the quantisation MSE of that channel on calibration images.
* Input normalisation (p - mean_c) / std_c goes into the value a conv0 input level stands for.
* Padding: the teacher pads the NORMALISED image with 0 (a mid-grey pixel); the CPC pads with level 0 (black).  The
  reference teacher pads the raw image with black instead (93.73% vs 93.63% as trained) and is what is converted.
* Two hidden fully connected gate layers (fc1, fc2, no BN: z = s u + t).

Activations between layers are carried as the stream probability p in [0, 1] (x = 2p - 1 bipolar, level = 16 p) with
the FP value off_c + sc_c * p, or, between two teacher layers of a partly converted network, as raw FP values.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from models.teacher_vgg import load_cifar_vgg16_bn
from stochastic.exact_inference import quantize
from stochastic.exact_inference_cnn import fold_thresholds
from conversion.gate_dictionary import phi, abc, basis, L, XNEG, XPOS
from conversion import gate_dictionary as gd

POOL_AFTER = (1, 3, 6, 9, 12)
GRID = (torch.arange(L, dtype=torch.float32) + 0.5) / L


def to_level_p(p, n=L):
    """Level of a stream probability on a stream of length n, the deployed rule m = #{k : (k + .5)/n < p}."""
    grid = GRID if n == L else (torch.arange(n, dtype=torch.float32) + 0.5) / n
    return torch.searchsorted(grid.to(p.device), p.contiguous())


def cifar(root, train):
    ds = datasets.CIFAR10(root, train=train, download=False)
    x = (torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5
    return x, torch.tensor(ds.targets), torch.from_numpy(ds.data).permute(0, 3, 1, 2)


def calibration_images(root, n, seed=0, skip=0):
    """n training images of a fixed permutation, after the first `skip` (labels are not returned)."""
    x, _, _ = cifar(root, True)
    return x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[skip:skip + n]]


class VGGTeacher:
    def __init__(self, path, device):
        m = load_cifar_vgg16_bn(path).eval().to(device)
        for q in m.parameters():
            q.requires_grad_(False)
        self.net = m
        convs = [l for l in m.features if isinstance(l, nn.Conv2d)]
        bns = [l for l in m.features if isinstance(l, nn.BatchNorm2d)]
        fcs = [l for l in m.classifier if isinstance(l, nn.Linear)]
        self.layers = [dict(name=f"conv{i}", mod=c, bn=b, conv=True, pool=i in POOL_AFTER, in_ch=c.in_channels,
                            n_in=c.in_channels * 9, n_out=c.out_channels, k=3) for i, (c, b) in enumerate(zip(convs, bns))]
        for i, f in enumerate(fcs):
            self.layers.append(dict(name="OUT" if i == 2 else f"fc{i + 1}", mod=f, bn=None, conv=False, pool=False,
                                    in_ch=f.in_features, n_in=f.in_features, n_out=f.out_features, k=1))
        self.mean, self.std = m.mean.view(3), m.std.view(3)
        self.device = device

    def pre(self, li, v):
        """Pre-BN output of layer li on FP input v (conv: already padded)."""
        mod = self.layers[li]["mod"]
        return F.conv2d(v, mod.weight, mod.bias) if self.layers[li]["conv"] else F.linear(v, mod.weight, mod.bias)

    def z(self, li, y):
        bn = self.layers[li]["bn"]
        return y if bn is None else bn(y)

    def weight(self, li):
        mod = self.layers[li]["mod"]
        return mod.weight.reshape(mod.weight.shape[0], -1), mod.bias


def _bc(t, like):
    """Per-channel vector broadcast over (B, C, H, W) or (B, C)."""
    return t.view(1, -1, 1, 1) if like.dim() == 4 else t.view(1, -1)


def _custom_basis():
    """The active gate table's level basis (17, 3) when it is not the deployed [min(x,0), max(x,0), 1] (another
    random-source arrangement, conversion/lenet_streams.py), else None."""
    b = basis()
    return None if torch.equal(b[:, 0], gd.XNEG) and torch.equal(b[:, 1], gd.XPOS) else b


class ConvertedVGG:
    def __init__(self, teacher):
        self.T = teacher
        n = len(teacher.layers)
        self.n = n
        self.gates, self.A, self.B, self.affine = [None] * n, [None] * n, [None] * n, {}
        self.kern = [None] * n
        self.feat = [None] * n                    # per-layer level basis of another random-source table, else None
        self.s_out = None
        self.a = [None] * (n - 1)                  # per-channel ReLU range of every hidden layer's output
        self.Ls = [L] * n                          # stream length of every layer's input (levels 0..Ls[li])

    def converted(self, li):
        return 0 <= li < self.n and self.gates[li] is not None

    def input_value(self, li):
        """(off, sc) per input channel: the FP value of stream probability p entering layer li is off + sc * p."""
        if li == 0:
            return -self.T.mean / self.T.std, 1 / self.T.std
        return torch.zeros_like(self.a[li - 1]), self.a[li - 1]

    def value_table(self, li):
        """(in_ch, Ls[li] + 1) FP value of each input level of layer li."""
        off, sc = self.input_value(li)
        n = self.Ls[li]
        return off[:, None] + sc[:, None] * torch.arange(n + 1, device=sc.device, dtype=sc.dtype) / n

    @torch.no_grad()
    def set_layer(self, li, gates, s, t):
        e = self.T.layers[li]
        dev = self.T.device
        s, t = s.to(dev, torch.float32).reshape(-1), t.to(dev, torch.float32).reshape(-1)
        self.gates[li] = gates.to(dev).long()
        ab = abc().to(dev, torch.float32)[self.gates[li]]                          # (out, n_in, 3)
        shp = (e["n_out"], e["in_ch"], e["k"], e["k"]) if e["conv"] else (e["n_out"], e["n_in"])
        self.kern[li] = (ab[..., 0].reshape(shp).contiguous(), ab[..., 1].reshape(shp).contiguous(), ab[..., 2].sum(1))
        fb = _custom_basis()                                                           # the table active now
        self.feat[li] = None if fb is None else fb.to(dev, torch.float32).clone()
        self.affine[li] = (s.cpu(), t.cpu())
        if e["name"] == "OUT":
            assert s.numel() == 1 and s.item() > 0, "OUT needs one positive scale shared by all classes"
            self.s_out = s.item()
            return
        if e["bn"] is None:
            self.A[li], self.B[li] = s.expand(e["n_out"]).clone(), t.expand(e["n_out"]).clone()
        else:
            bn = e["bn"]
            g = bn.weight / (bn.running_var + bn.eps).sqrt()
            self.A[li], self.B[li] = g * s, g * (t - bn.running_mean) + bn.bias

    def gate_u(self, li, x):
        """u = sum_i phi(x_i) for bipolar stream values x (conv input already padded with x = -1).  A layer set on
        another random-source table reads its level features instead of min(x, 0), max(x, 0) (x must be on levels)."""
        wa, wb, cs = self.kern[li]
        if self.feat[li] is None:
            xa, xb = x.clamp(max=0), x.clamp(min=0)
        else:
            m = ((x + 1) * L / 2).round().long()
            xa, xb = self.feat[li][:, 0][m], self.feat[li][:, 1][m]
        if self.T.layers[li]["conv"]:
            return F.conv2d(xa, wa) + F.conv2d(xb, wb) + cs.view(1, -1, 1, 1)
        return xa @ wa.t() + xb @ wb.t() + cs

    def _clipped(self, b, quant):
        return quant == "all" or self.converted(b) or self.converted(b - 1)

    def _quantized(self, b, quant):
        if quant == "input":
            return b == 0
        return quant == "all" or (quant == "auto" and (self.converted(b) or self.converted(b - 1)))

    def forward(self, x, quant="all", record=False, stop_at=None, stop_pre=None):
        """quant: 'none' (continuous; clipped to the ranges only next to converted layers), 'all' (input and every
        activation on the 17 levels), 'auto' (levels only at the inputs / outputs of converted layers).
        stop_at=li: return the record once layer li's input levels are known.  stop_pre=li: return layer li's
        pre-activation (teacher: pre-BN y; converted: u)."""
        rec = {}
        p, v = (x + 1) / 2, None
        for li, e in enumerate(self.T.layers):
            if p is not None and self._quantized(li, quant):
                m = to_level_p(p, self.Ls[li])
                p = m.float() / self.Ls[li]
                if record:
                    rec[e["name"]] = m.to(torch.uint8)
            if stop_at == li:
                return rec
            if e["conv"]:
                p = None if p is None else F.pad(p, (1, 1, 1, 1), value=0.0)
                v = None if v is None else F.pad(v, (1, 1, 1, 1), value=0.0)
            else:
                p = None if p is None else p.flatten(1)
                v = None if v is None else v.flatten(1)
            if self.converted(li):
                u = self.gate_u(li, 2 * p - 1)
                if stop_pre == li:
                    return u
                if e["name"] == "OUT":
                    if record:
                        rec["OUT_u"] = u
                    return (u * self.s_out, rec) if record else u * self.s_out
                z = _bc(self.A[li], u) * u + _bc(self.B[li], u)
            else:
                if v is None:
                    off, sc = self.input_value(li)
                    v = _bc(off, p) + _bc(sc, p) * p
                y = self.T.pre(li, v)
                if stop_pre == li:
                    return y
                if e["name"] == "OUT":
                    return (y, rec) if record else y
                z = self.T.z(li, y)
            h = F.relu(z)
            if record == "h" and stop_at == li + 1:
                rec["h"] = h
            if self._clipped(li + 1, quant):
                p, v = (h / _bc(self.a[li], h)).clamp(0, 1), None
            else:
                p, v = None, h
            if e["pool"]:
                p = None if p is None else F.max_pool2d(p, 2)
                v = None if v is None else F.max_pool2d(v, 2)

    @torch.no_grad()
    def batched(self, x, bs=500, **kw):
        outs = [self.forward(x[i:i + bs].to(self.T.device), **kw) for i in range(0, len(x), bs)]
        if isinstance(outs[0], dict):
            return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
        return torch.cat(outs)

    @torch.no_grad()
    def accuracy(self, x, y, quant, bs=500):
        return (self.batched(x, bs, quant=quant).argmax(1).cpu() == y).float().mean().item()

    # ------------------------------------------------------------------------------------------------ export
    @torch.no_grad()
    def export_cfg(self):
        assert all(self.converted(i) for i in range(self.n))
        layers = []
        for li, e in enumerate(self.T.layers):
            d = {"name": e["name"], "gates": self.gates[li].cpu(), "n_in": e["n_in"], "n_out": e["n_out"], "conv": e["conv"],
                 "k": 3 if e["conv"] else None, "in_ch": e["in_ch"], "pad": 1 if e["conv"] else 0,
                 "pool": 2 if e["pool"] else 0}
            if e["name"] != "OUT":
                A, B, a = self.A[li].cpu(), self.B[li].cpu(), self.a[li].cpu()
                d["dir"] = torch.where(A < 0, -1, 1)
                f = lambda u, A=A, B=B, a=a: 2 * (F.relu(A * u + B) / a).clamp(0, 1) - 1
                d["thr"] = fold_thresholds(f, e["n_in"], e["n_out"], self.Ls[li], d["dir"], L_out=self.Ls[li + 1])
            layers.append(d)
        return {"L": L, "Ls": list(self.Ls), "layers": layers}


# ---------------------------------------------------------------------------------------- fast exact integer runner
def prepare_fast(cfg, device, tables=None):
    """Integer weights of the ternary identity: count = k0 + conv(a, wa) + conv(b, wb), a = min(m, 8), b = max(m-8, 0).
    tables: per-layer tables of another random-source arrangement (conversion/lenet_streams.py): a = cm(m), b = n11(m),
    count = k0 + conv(cm(m), p) + conv(n11(m), q)."""
    from stochastic.gate_streams import TT
    out = []
    Ls = cfg.get("Ls", [L] * len(cfg["layers"]))
    for li, e in enumerate(cfg["layers"]):
        if tables is None:
            f = TT[e["gates"]].float()
            h = Ls[li] // 2                                    # R = [s < n/2]: a = min(m, n/2), b = max(m - n/2, 0)
            q = {"conv": e["conv"], "pool": e["pool"], "half": h, "k0": (h * (f[..., 0] + f[..., 1]).sum(1)).to(device),
                 "wa": f[..., 3] - f[..., 1], "wb": f[..., 2] - f[..., 0]}
        else:
            tb, g = tables[li], e["gates"].long()
            q = {"conv": e["conv"], "pool": e["pool"], "k0": tb["k"][g].sum(1).float().to(device),
                 "wa": tb["p"][g].float(), "wb": tb["q"][g].float(),
                 "fa": tb["cm"].float().to(device), "fb": tb["n11"].float().to(device)}
        if e["conv"]:
            shp = (e["n_out"], e["in_ch"], 3, 3)
            q["wa"], q["wb"] = q["wa"].reshape(shp), q["wb"].reshape(shp)
        q["wa"], q["wb"] = q["wa"].to(device), q["wb"].to(device)
        if "thr" in e:
            q["thr"], q["dir"] = e["thr"].float().t().contiguous().to(device), (e["dir"] > 0).to(device)
        out.append(q)
    return out


@torch.no_grad()
def run_fast(prep, m0, record=False):
    """m0 (B, 3, 32, 32) levels on the device.  Returns OUT counts (B, 10) int64 and, with record, every layer's
    output levels after pooling (the next layer's input levels).  All sums are integers < 2^24: float32 is exact."""
    m, rec = m0.float(), []
    for q in prep:
        if "fa" in q:                                          # another random-source table (padding: features 0)
            a, b = q["fa"][m.long()], q["fb"][m.long()]
        else:
            h = q.get("half", 8)
            a, b = m.clamp(max=h), (m - h).clamp(min=0)
        if q["conv"]:
            c = F.conv2d(a, q["wa"], padding=1) + F.conv2d(b, q["wb"], padding=1) + q["k0"].view(1, -1, 1, 1)
        else:
            a, b = a.flatten(1), b.flatten(1)
            c = a @ q["wa"].t() + b @ q["wb"].t() + q["k0"]
        if "thr" not in q:
            return c.round().long(), rec
        thr, d = q["thr"], q["dir"]
        shp = (-1, 1, 1) if q["conv"] else (-1,)
        m = torch.zeros_like(c)
        for k in range(thr.shape[0]):
            m += torch.where(d.view(shp), c >= thr[k].view(shp), c <= thr[k].view(shp)).float()
        if q["pool"]:
            m = F.max_pool2d(m, 2)
        if record:
            rec.append(m.to(torch.uint8))


# ---------------------------------------------------------------------------------------- per-layer GPU mapping tools
def level_hist_channels(lev, pad):
    """(C, 17) level counts per input channel over the (padded) input maps."""
    C = lev.shape[1]
    if pad:
        lev = F.pad(lev, (1, 1, 1, 1), value=0)
    idx = lev.transpose(0, 1).reshape(C, -1).long()
    H = torch.zeros(C, gd.L + 1, device=lev.device)                  # the active layer's levels (gd.set_levels)
    return H.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float32))


def gate_output(lev, gates, conv, in_ch):
    """u (B, out, H, W) or (B, out) of hard gates on input levels (exact), on the active gate table: the level
    features basis()[:, 0], [:, 1] (min(x,0), max(x,0) for the deployed table), padding = level 0's features."""
    ab = abc().to(lev.device, torch.float32)[gates]
    bs = basis().to(lev.device, torch.float32)
    m = lev.long()
    xa, xb = bs[:, 0][m], bs[:, 1][m]
    if conv:
        k = (gates.shape[0], in_ch, 3, 3)
        xa = F.pad(xa, (1, 1, 1, 1), value=float(bs[0, 0]))
        xb = F.pad(xb, (1, 1, 1, 1), value=float(bs[0, 1]))
        return F.conv2d(xa, ab[..., 0].reshape(k)) + F.conv2d(xb, ab[..., 1].reshape(k)) + ab[..., 2].sum(1).view(1, -1, 1, 1)
    xa, xb = xa.flatten(1), xb.flatten(1)
    return xa @ ab[..., 0].t() + xb @ ab[..., 1].t() + ab[..., 2].sum(1)


def _dims(Y):
    return (0, 2, 3) if Y.dim() == 4 else (0,)


def fit_scale(Y, Z, shared):
    """Closed-form Y ~= s Z + t per channel (shared: one s, one t)."""
    if shared:
        Y, Z = Y.reshape(-1, 1), Z.reshape(-1, 1)
    d = _dims(Y)
    mY, mZ = Y.mean(d, keepdim=True), Z.mean(d, keepdim=True)
    cov, var = ((Y - mY) * (Z - mZ)).mean(d), ((Z - mZ) ** 2).mean(d)
    s = torch.where(var > 1e-12, cov / var.clamp(min=1e-12), torch.zeros_like(cov))
    return s, mY.reshape(-1) - s * mZ.reshape(-1)


def metrics(Y, Zs, bn):
    """nMSE / cosine of the layer output after the teacher's BN (the ReLU input); logits for OUT."""
    if bn is not None:
        g = (bn.weight / (bn.running_var + bn.eps).sqrt())
        zY = (Y - _bc(bn.running_mean, Y)) * _bc(g, Y) + _bc(bn.bias, Y)
        zH = (Zs - _bc(bn.running_mean, Y)) * _bc(g, Y) + _bc(bn.bias, Y)
    else:
        zY, zH = Y, Zs
    r = {"nmse_z": (((zY - zH) ** 2).sum() / (zY ** 2).sum()).item(),
         "cos_z": ((zY * zH).sum() / (zY.norm() * zH.norm()).clamp(min=1e-30)).item()}
    if bn is not None or zY.shape[1] != 10:
        hY, hH = F.relu(zY), F.relu(zH)
        r["nmse_relu"] = (((hY - hH) ** 2).sum() / (hY ** 2).sum().clamp(min=1e-30)).item()
    return r


def _level_sums(lev, r, conv, in_ch):
    """R (out, n_in, 17): sum of r over the positions where synapse input i is at level m (padding = level 0)."""
    out = r.shape[1]
    if conv:
        P = F.pad(lev, (1, 1, 1, 1), value=0)
        ws = (out, in_ch, 3, 3)
    else:
        P, r = lev.flatten(1)[..., None, None], r[..., None, None]
        ws = (out, P.shape[1], 1, 1)
    R = torch.empty(out, ws[1] * ws[2] * ws[3], gd.L + 1, device=lev.device)
    for m in range(gd.L + 1):
        R[:, :, m] = torch.nn.grad.conv2d_weight((P == m).float(), ws, r).reshape(out, -1)
    return R


@torch.no_grad()
def local_search(lev, Y, gates, s, t, conv, in_ch, shared, frac, iters, sweeps, bn=None, log=print, cj=64):
    """Method 3 on the GPU (see conversion/layer_reconstruction.py for the derivation): exact single-move gains of all
    16 gates for every synapse from R = residual summed per input level, batch-greedy moves with per-channel fallback."""
    PH = phi().to(Y.device, torch.float32)
    PH2 = PH * PH
    n_out, n_in = gates.shape
    K = max(1, math.ceil(frac * n_in))
    H = _level_sums(lev, torch.ones_like(Y[:, :1]), conv, in_ch)                  # (1, n_in, 17)
    d = _dims(Y)
    sse = lambda Z, s, t: ((Y - Z * _bc(s.expand(n_out), Y) - _bc(t.expand(n_out), Y)) ** 2).sum(d)
    Z = gate_output(lev, gates, conv, in_ch)
    rows = torch.arange(n_out, device=Y.device)[:, None].expand(n_out, K)
    rank = torch.arange(K, device=Y.device)[None, :]
    kj = torch.full((n_out,), K, device=Y.device)         # moves per channel per sweep: /4 on failure, x2 on success
    for it in range(iters):
        moves = 0
        for sw in range(sweeps):
            e_old = sse(Z, s, t)
            R = _level_sums(lev, Y - Z * _bc(s.expand(n_out), Y) - _bc(t.expand(n_out), Y), conv, in_ch)
            bg, bk = torch.empty(n_out, n_in, device=Y.device), torch.empty(n_out, n_in, dtype=torch.long, device=Y.device)
            for j0 in range(0, n_out, cj):
                cur = PH[gates[j0:j0 + cj]]                                              # (cj, n_in, 17)
                Rj, sj = R[j0:j0 + cj], s.expand(n_out)[j0:j0 + cj].view(-1, 1, 1)
                lin = Rj @ PH.t() - (Rj * cur).sum(-1, keepdim=True)
                Hc = H * cur
                quad = H @ PH2.t() - 2 * Hc @ PH.t() + (Hc * cur).sum(-1, keepdim=True)
                g = 2 * sj * lin - sj ** 2 * quad
                if gd.ALLOWED is not None:                                               # restricted gate set
                    g = g.masked_fill(~gd.ALLOWED.to(g.device), float("-inf"))
                bg[j0:j0 + cj], bk[j0:j0 + cj] = g.max(-1)
            val, idx = bg.topk(K, dim=1)
            ok = val > 1e-7 * e_old.view(-1, 1)
            if not ok.any():
                break
            sel = ok & (rank < kj[:, None])
            new = gates.clone()
            new[rows[sel], idx[sel]] = bk[rows[sel], idx[sel]]
            Zn = gate_output(lev, new, conv, in_ch)
            bad = (sse(Zn, s, t) > e_old) & sel.any(1)
            good = sel.any(1) & ~bad
            kj[good] = (2 * kj[good]).clamp(max=K)
            if bad.any():
                j = bad.nonzero()[:, 0]
                kj[j] = (kj[j] // 4).clamp(min=1)
                new[j] = gates[j]
                new[j, idx[j, 0]] = bk[j, idx[j, 0]]
                Zn = gate_output(lev, new, conv, in_ch)
            moves += int((new != gates).sum())
            gates, Z = new, Zn
        s, t = fit_scale(Y, Z, shared)
        log(f"    recon iter {it + 1}: {moves} gate changes in {sw + 1} sweeps  "
            + fmt(metrics(Y, Z * _bc(s.expand(n_out), Y) + _bc(t.expand(n_out), Y), bn), s))
    return gates, s, t


def fmt(r, s=None):
    txt = " ".join(f"{k}={v:.4f}" for k, v in r.items())
    return txt + ("" if s is None else f" s=[{float(s.min()):.4f}, {float(s.max()):.4f}]")


@torch.no_grad()
def act_range(h, fracs=None, max_positions=1 << 18, n=L):
    """Per-channel range a_c minimising E[(h - a Q(h / a))^2] on calibration activations h (ReLU outputs), Q the
    n + 1 levels of the next layer's stream."""
    C = h.shape[1]
    hc = h.transpose(0, 1).reshape(C, -1)
    if hc.shape[1] > max_positions:
        hc = hc[:, torch.randperm(hc.shape[1], device=h.device)[:max_positions]]
    mx = hc.max(1).values.clamp(min=1e-6)
    fracs = fracs or [0.04 * 1.15 ** i for i in range(24)] + [1.0]
    best, err_best = mx.clone(), torch.full_like(mx, float("inf"))
    for f in fracs:
        a = mx * min(f, 1.0)
        q = to_level_p((hc / a[:, None]).clamp(0, 1), n).float() / n * a[:, None]
        err = ((hc - q) ** 2).mean(1)
        better = err < err_best
        best, err_best = torch.where(better, a, best), torch.where(better, err, err_best)
    return best
