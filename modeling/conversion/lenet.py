r"""
FP32 LeNet-5 <-> hard gate LeNet-5 (CPC), layer for layer, and the evaluation paths.

Both networks are models/gate_conv.py's LeNet-5 (C1 C3 C5 F6 OUT, BN + tanh after every hidden layer, 2x2 max-pool
after C1 and C3, the 28x28 input padded to 32x32 with -1).  ConvertedLeNet holds the frozen FP32 teacher and a
GateLeNet5; every layer is either FP (teacher module) or converted (gate module), so progressive conversion is the
same object with fewer layers switched.

A converted layer computes u = sum_i phi[k_i, m_i] (bipolar APC count) and approximates the teacher's pre-BN output
y ~= s * u + t per output channel.  (s, t) are folded into a BatchNorm on u (eps = 0, mean 0, var 1) so that
tanh(bn_cpc(u)) = tanh(bn_fp(s u + t)); export_lenet5() then folds that into the integer thresholds exactly as for a
trained gate network, so s and t cost nothing in hardware.  OUT has no BN: the readout is argmax of the counts, so only
one positive scale shared by all ten classes is free there (a shared offset is too, and is dropped).

Activation encoding: the value fed to a layer is the stream value v in [-1, 1] times a per-boundary scale a
(default 1): a hidden unit's level is m = Q17(clamp(tanh(z) / a, -1, 1)), Q17(p) = #{k : (k + .5)/16 < (1 + p)/2},
and v = x(m) = 2 m / 16 - 1.  a = 1 is the existing mapping; activation calibration may pick a < 1.
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from models.gate_conv import GateLeNet5, FloatLeNet5
from stochastic.exact_inference import quantize
from stochastic.exact_inference_cnn import LAYERS, export_lenet5, fold_thresholds, run_closed, run_bit, cols
from conversion.gate_dictionary import L, debruijn_sequence

NAMES = [e[0] for e in LAYERS]                   # C1 C3 C5 F6 OUT
N_IN = [25, 150, 400, 120, 84]
N_OUT = [6, 16, 120, 84, 10]


# ---------------------------------------------------------------------------------------------------- data
def load_fp(path):
    fp = FloatLeNet5()
    fp.load_state_dict(torch.load(path, map_location="cpu"))
    fp.eval()
    for q in fp.parameters():
        q.requires_grad_(False)
    return fp


def mnist(root, train):
    """Bipolar images exactly as experiments/common.mnist_loaders produces them, plus labels and raw pixels."""
    ds = datasets.MNIST(root, train=train, download=False)
    return ((ds.data.float() / 255 - 0.5) / 0.5).unsqueeze(1), ds.targets.clone(), ds.data


def calibration_images(root, n, seed=0):
    """n training images from a fixed permutation.  Labels are deliberately not returned."""
    x, _, _ = mnist(root, True)
    return x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]]


def to_level(v, a=1.0, n=L):
    """Level on 0..n of a stream of length n (default the deployed 16)."""
    p = (1 + (v / a).clamp(-1, 1)) / 2
    if p.device.type == "cpu":
        return quantize(p, n)
    return torch.searchsorted(((torch.arange(n, dtype=torch.float32) + 0.5) / n).to(p.device), p.float().contiguous())


def level_value(m, n=L):
    return 2 * m.float() / n - 1


# ---------------------------------------------------------------------------------------------------- model
class ConvertedLeNet(nn.Module):
    def __init__(self, fp):
        super().__init__()
        self.fp = fp
        self.cpc = GateLeNet5()
        self.cpc.eval()
        self.cpc.set_hard(True)
        self.converted = [False] * 5
        self.act_scale = [1.0] * 4                # a of the activation after C1, C3, C5, F6
        self.Ls = [L] * 5                         # stream length of the input of C1 C3 C5 F6 OUT (levels 0..Ls[li])
        self.affine = {}                          # li -> (s, t): teacher pre-BN output ~= s * u + t

    def in_scale(self, li):
        return 1.0 if li == 0 else self.act_scale[li - 1]

    def gate(self, li):
        return getattr(self.cpc, LAYERS[li][1])

    @torch.no_grad()
    def set_layer(self, li, s, t, gates=None, logits=None):
        g = self.gate(li)
        g.logits.data.copy_((F.one_hot(gates.long(), 16).float() if logits is None else logits).view_as(g.logits))
        g._cache = None                           # a .data write does not bump _version, which the cache keys on
        s = torch.as_tensor(s, dtype=torch.float64).reshape(-1)
        t = torch.as_tensor(t, dtype=torch.float64).reshape(-1)
        bname = LAYERS[li][2]
        if bname is None:
            assert torch.all(s == s[0]) and s[0] > 0, "OUT needs one positive scale shared by all classes"
            self.cpc.scale.log_s.data.fill_(math.log(float(s[0])))
        else:
            bf = getattr(self.fp, bname)
            sd = (bf.running_var.double() + bf.eps).sqrt()
            bn = type(bf)(bf.num_features, eps=0.0)
            bn.weight.data.copy_((bf.weight.double() * s / sd).float())
            bn.bias.data.copy_((bf.weight.double() * (t - bf.running_mean.double()) / sd + bf.bias.double()).float())
            bn.eval()
            setattr(self.cpc, bname, bn)
        self.converted[li] = True
        self.affine[li] = (s.float(), t.float())

    def _gate_u(self, li, v):
        """Bipolar APC count u of converted layer li on its (padded) input values v."""
        return self.gate(li)(v)

    def _quantized(self, b, quant):
        """Is boundary b (input of layer b) on the 17 levels?  'auto' = wherever the hardware has levels."""
        if quant == "all":
            return True
        if quant == "none":
            return False
        return self.converted[b] or (b > 0 and self.converted[b - 1])

    def forward(self, x, quant="all", record=False, stop_at=None, ste=False):
        """quant: 'none' continuous activations, 'all' input and every activation on 17 levels, 'auto' levels only
        at the inputs and outputs of converted layers.  record: input levels of every layer (where quantised), the
        continuous post-pool activation of every hidden layer ('h{li}'), and OUT's bipolar count ('OUT_u')."""
        rec = {}
        v, a = x, 1.0
        for li, (name, gname, bname, pad, pool) in enumerate(LAYERS):
            if self._quantized(li, quant):
                m = to_level(v, n=self.Ls[li])
                q = level_value(m, self.Ls[li])
                v = v + (q - v).detach() if ste else q                                # ste: straight-through (KD)
                if record:
                    rec[name] = m
            if stop_at == li:
                return rec
            if li == 0:
                v = F.pad(v, (2, 2, 2, 2), value=-1.0)
            if self.converted[li]:
                u = self._gate_u(li, v)
                u = u.flatten(1) if li == 2 else u
                if bname is None:
                    rec["OUT_u"] = u
                out = self.cpc.scale(u) if bname is None else getattr(self.cpc, bname)(u)
            else:
                y = getattr(self.fp, gname)(v if a == 1.0 else a * v)
                y = y.flatten(1) if li == 2 else y
                out = y if bname is None else getattr(self.fp, bname)(y)
            if bname is None:
                return (out, rec) if record else out
            h = torch.tanh(out)
            if pool:
                h = F.max_pool2d(h, 2)
            if record:
                rec[f"h{li}"] = h
            a = self.act_scale[li]
            v = h if a == 1.0 else (h / a).clamp(-1, 1)


def soft_copy(model, soft_state, tau):
    """The network with the soft gate mixtures of soft reconstruction (for the 'mapped-soft' number only)."""
    m = ConvertedLeNet(model.fp)
    m.act_scale = list(model.act_scale)
    for li, (logits, s, t) in soft_state.items():
        m.set_layer(li, s, t, logits=logits)
        m.gate(li).hard, m.gate(li).tau = False, tau
    for li in range(5):
        if li not in soft_state and model.converted[li]:
            m.set_layer(li, *model.affine[li], gates=model.gate(li).hard_choice()[0])
    return m


def save_converted(model, path, meta):
    torch.save({"cpc": model.cpc.state_dict(), "converted": model.converted, "act_scale": model.act_scale,
                "affine": model.affine, "Ls": model.Ls, "meta": meta}, path)


def load_converted(path, fp):
    ck = torch.load(path, map_location="cpu")
    m = ConvertedLeNet(fp)
    m.cpc.load_state_dict(ck["cpc"])
    for li, (_, _, bname, _, _) in enumerate(LAYERS):
        if bname is not None and ck["converted"][li]:
            getattr(m.cpc, bname).eps = 0.0
    m.converted, m.act_scale, m.affine = list(ck["converted"]), list(ck["act_scale"]), ck["affine"]
    m.Ls = list(ck.get("Ls", [L] * 5))
    m.cpc.set_hard(True)
    return m, ck["meta"]


# ---------------------------------------------------------------------------------------------------- export
@torch.no_grad()
def export_cfg(model):
    """Integer configuration (gates, thresholds, directions) of a fully converted network.  With per-layer stream
    lengths, layer li counts over Ls[li] clocks and has Ls[li + 1] thresholds; cfg['Ls'] records them."""
    assert all(model.converted), "exact / deployment inference needs every layer converted"
    cfg, Ls = export_lenet5(model.cpc, L), model.Ls
    for li in range(4):
        a = model.act_scale[li]
        if a != 1.0 or Ls[li] != L or Ls[li + 1] != L:
            e, bn = cfg["layers"][li], getattr(model.cpc, LAYERS[li][2])
            if isinstance(bn, nn.BatchNorm2d):
                f = lambda u, bn=bn, a=a: (torch.tanh(bn(u[:, :, None, None]))[:, :, 0, 0] / a).clamp(-1, 1)
            else:
                f = lambda u, bn=bn, a=a: (torch.tanh(bn(u)) / a).clamp(-1, 1)
            e["thr"] = fold_thresholds(f, e["n_in"], e["n_out"], Ls[li], e["dir"], L_out=Ls[li + 1])
    cfg["Ls"] = list(Ls)
    return cfg


@torch.no_grad()
def integer_eval(model, cfg, m0, labels, x, deploy=True, chunk=500):
    """exact = integer closed form; deploy = literal clock-by-clock hardware on the de Bruijn sequence.
    Cross-checks every count and level of exact vs deploy, and the float hard-q model's levels / OUT counts vs exact."""
    assert set(cfg.get("Ls", [L])) == {L}, "per-layer stream lengths: lenet_streams.integer_eval_table(correlated_tables)"
    seq = debruijn_sequence()
    pe, pd, ph = [], [], []
    mm = {"exact_vs_deploy_values": 0, "hardq_vs_exact_levels": 0, "hardq_vs_exact_out_counts": 0, "values_compared": 0}
    nxt = {"C1": ("C3", "pooled"), "C3": ("C5", "pooled"), "C5": ("F6", "level"), "F6": ("OUT", "level")}
    for i in range(0, len(m0), chunk):
        mc, n = m0[i:i + chunk], min(chunk, len(m0) - i)
        rc, pc = run_closed(cfg, mc)
        pe.append(pc)
        if deploy:
            rb, pb = run_bit(cfg, mc, [seq.view(L, 1).expand(L, n).contiguous() for _ in cfg["layers"]])
            pd.append(pb)
            for nm in rc:
                for k in (k for k in rc[nm] if k in rb[nm]):          # run_bit does not return 'pooled'
                    mm["exact_vs_deploy_values"] += int((rc[nm][k] != rb[nm][k]).sum())
                    mm["values_compared"] += rc[nm][k].numel()
            mm["exact_vs_deploy_values"] += int((pc != pb).sum())
        logits, rh = model(x[i:i + chunk], quant="all", record=True)
        ph.append(logits.argmax(1))
        for nm, (to, key) in nxt.items():
            mm["hardq_vs_exact_levels"] += int((rh[to] != rc[nm][key]).sum())
        c = (rh["OUT_u"].double() + cfg["layers"][-1]["n_in"]) * L / 2
        mm["hardq_vs_exact_out_counts"] += int((c.round().long() != rc["OUT"]["count"]).sum())
    acc = lambda p: (torch.cat(p) == labels).float().mean().item() if p else None
    mm["hardq_vs_exact_predictions"] = int((torch.cat(ph) != torch.cat(pe)).sum())
    return {"exact": acc(pe), "deploy": acc(pd), "mismatch": mm}


# ---------------------------------------------------------------------------------------------------- per-layer data
class LayerData:
    """Calibration data of one layer: the CPC-side input levels and the teacher's pre-BN output."""
    def __init__(self, li, lev, Y):
        self.li, self.lev, self.Y = li, lev, Y
        _, _, _, self.pad, _ = LAYERS[li]
        self.conv = li <= 2

    def M(self):
        """(N, n_in) uint8 input levels per output position, column order (c, ky, kx) like the conv weight."""
        if not self.conv:
            return self.lev.to(torch.uint8)
        c, _, _ = cols(self.lev.long(), 5, self.pad)
        return c.permute(0, 2, 1).reshape(-1, c.shape[1]).to(torch.uint8)

    def Yflat(self):
        Y = self.Y
        return Y.permute(0, 2, 3, 1).reshape(-1, Y.shape[1]) if Y.dim() == 4 else Y


def fp_weight(fp, li, in_scale=1.0):
    mod = getattr(fp, LAYERS[li][1])
    return mod.weight.reshape(mod.weight.shape[0], -1).double() * in_scale, mod.bias.double()


def fp_bn(fp, li):
    b = LAYERS[li][2]
    return None if b is None else getattr(fp, b)


@torch.no_grad()
def accuracy(model, x, y, quant, batch=2000):
    return sum(int((model(x[i:i + batch], quant=quant).argmax(1) == y[i:i + batch]).sum())
               for i in range(0, len(x), batch)) / len(x)
