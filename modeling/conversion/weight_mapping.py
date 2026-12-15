r"""
FP weight -> hard gate, per synapse, and the per-channel scale.

Per synapse (j, i) with FP weight w (times the input scale a) and a level distribution P_i(m) of its input:
    E(w, k; s) = sum_m P_i(m) [ w x(m) - s phi_k(m) ]^2                                   (uncentered)
    E_c        = Var_{P_i}[ w x - s phi_k ]                                                (centered)
The centered form is used wherever the layer's offset t is fitted afterwards (every hidden layer: t folds into the
threshold), because a constant error per synapse then costs nothing.  Everything is built from five 17-level moments
per input, so the whole (out, in, 16) cost tensor is a handful of broadcasts; no sample loop.

    nearest            P uniform over the 17 levels, uncentered, data-free (the literal formula of the plan)
    activation_aware   P = calibration histogram of the synapse's input (per input channel by default), centered
Scales: 'one' (s = 1), 'layer' or 'channel', each fitted on the same weight-level cost by alternating
assign / closed-form s (Lloyd iterations); or, with --channel_scale, the output-level closed form
    s_j = <Y_j - mean, Z_j - mean> / |Z_j - mean|^2,   t_j = mean(Y_j) - s_j mean(Z_j)
alternated with re-assigning the gates.
"""
import math
import torch
from conversion import gate_dictionary as gd
from conversion.gate_dictionary import phi, abc, basis


# ------------------------------------------------------------------------------------------ level statistics
# The number of levels is read from the gate dictionary at call time (gd.L + 1 = 17 unless gd.set_levels()).
def level_hist(M, chunk=1 << 18):
    """M (N, n) uint8 levels -> (n, 17) float64 counts."""
    H = torch.zeros(M.shape[1], gd.L + 1, dtype=torch.float64)
    for i in range(0, M.shape[0], chunk):
        Mc = M[i:i + chunk].t().long()
        H.scatter_add_(1, Mc, torch.ones(Mc.shape, dtype=torch.float64))
    return H


def pooled_probs(H, mode, in_ch=None, kk=25):
    """Share histograms: per_synapse (one per (c, ky, kx)), per_channel (c), per_layer; rows sum to 1."""
    if mode == "per_channel" and in_ch is not None:
        nl = H.shape[1]
        H = H.view(in_ch, kk, nl).sum(1, keepdim=True).expand(in_ch, kk, nl).reshape(-1, nl)
    elif mode == "per_layer":
        H = H.sum(0, keepdim=True).expand_as(H)
    elif mode not in ("per_synapse", "per_channel"):
        raise ValueError(mode)
    return H / H.sum(1, keepdim=True).clamp(min=1e-30)


def uniform_probs(n_in):
    return torch.full((n_in, gd.L + 1), 1.0 / (gd.L + 1), dtype=torch.float64)


def moments(P, xv=None):
    """17-level moments of every input.  xv: the value each level stands for, (17,) or per input (n_in, 17);
    default x(m) = 2m/16 - 1.  Follows P's device and dtype (MPS has no float64)."""
    PH = phi().to(P.device, P.dtype)
    xv = (gd.X_OF_M if xv is None else xv).to(P.device, P.dtype).expand(P.shape[0], gd.L + 1)
    Px = P * xv
    return {"Ex": Px.sum(1), "Ex2": (Px * xv).sum(1), "Ep": P @ PH.t(), "Ep2": P @ (PH * PH).t(), "Exp": Px @ PH.t()}


# ------------------------------------------------------------------------------------------ per-synapse cost
def synapse_cost(w, s, mom, centered):
    """(out, in, 16) cost of every gate for every synapse."""
    w3, s3 = w[:, :, None], s.view(-1, 1, 1)
    E = w3 ** 2 * mom["Ex2"][None, :, None] - 2 * w3 * s3 * mom["Exp"][None] + s3 ** 2 * mom["Ep2"][None]
    if centered:
        E = E - (w3 * mom["Ex"][None, :, None] - s3 * mom["Ep"][None]) ** 2
    if gd.ALLOWED is not None:                                     # gates outside the active set are never chosen
        E = E.masked_fill(~gd.ALLOWED.to(E.device), float("inf"))
    return E


def assign(w, s, mom, centered):
    return synapse_cost(w, s, mom, centered).argmin(-1)


def fit_weight_scale(w, gates, mom, centered, per_channel):
    ar = torch.arange(w.shape[1])[None, :]
    Exp, Ep2, Ep = mom["Exp"][ar, gates], mom["Ep2"][ar, gates], mom["Ep"][ar, gates]
    if centered:
        num, den = w * (Exp - mom["Ex"][None] * Ep), Ep2 - Ep ** 2
    else:
        num, den = w * Exp, Ep2
    if per_channel:
        num, den = num.sum(1), den.sum(1)
    else:
        num, den = num.sum().expand(w.shape[0]), den.sum().expand(w.shape[0])
    return torch.where(den > 1e-12, num / den.clamp(min=1e-12), torch.full_like(num, float("nan")))


def weight_scale(w, mom, centered, mode, iters=50):
    """Scale 'one' | 'layer' | 'channel' and the gates, on the weight-level cost (Lloyd iterations)."""
    if mode == "one":
        s = torch.ones(w.shape[0], dtype=w.dtype, device=w.device)
        return s, assign(w, s, mom, centered)
    per = mode == "channel"
    s = 1.5 * (w.abs().mean(1) if per else w.abs().mean().expand(w.shape[0]))
    for _ in range(iters):
        g = assign(w, s, mom, centered)
        s_new = fit_weight_scale(w, g, mom, centered, per)
        s_new = torch.where(torch.isfinite(s_new) & (s_new > 0), s_new, s)
        if torch.allclose(s_new, s, rtol=1e-10):
            break
        s = s_new
    return s, assign(w, s, mom, centered)


def prior_offset(w, b, s, gates, mom):
    """Data-free t: the teacher's bias plus the mean error under the prior P."""
    ar = torch.arange(w.shape[1])[None, :]
    return b + (w * mom["Ex"][None]).sum(1) - s * mom["Ep"][ar, gates].sum(1)


# ------------------------------------------------------------------------------------------ layer output
def layer_output(M, gates, chunk=1 << 17):
    """u (N, out) = sum_i phi[k_ji, m_ni], computed on the gate table's level basis: c + x- @ alpha + x+ @ beta for
    the deployed table (exact in float32)."""
    A = abc()[gates.long()]                                                   # (out, in, 3)
    al, be, cs = A[..., 0].float().t().contiguous(), A[..., 1].float().t().contiguous(), A[..., 2].sum(1).float()
    xn, xp = basis()[:, 0].float(), basis()[:, 1].float()
    out = torch.empty(M.shape[0], gates.shape[0])
    for i in range(0, M.shape[0], chunk):
        Mi = M[i:i + chunk].long()
        out[i:i + chunk] = xn[Mi] @ al + xp[Mi] @ be + cs
    return out


def fit_output_scale(Y, Z, shared=False, weight=None):
    """Closed-form least squares Y_j ~= s_j Z_j + t_j (shared: one s and one t for the whole layer)."""
    Y, Z = Y.double(), Z.double()
    w = torch.ones_like(Y) if weight is None else weight.double()
    if shared:
        Y, Z, w = Y.reshape(-1, 1), Z.reshape(-1, 1), w.reshape(-1, 1)
    W = w.sum(0)
    mY, mZ = (w * Y).sum(0) / W, (w * Z).sum(0) / W
    cov, var = (w * (Y - mY) * (Z - mZ)).sum(0), (w * (Z - mZ) ** 2).sum(0)
    s = torch.where(var > 1e-12, cov / var.clamp(min=1e-12), torch.zeros_like(cov))
    t = mY - s * mZ
    return s, t


def layer_metrics(Y, Yhat, bn):
    """Errors of the layer output.  z-space = after the teacher's BN (the tanh input), where every channel has the
    weight it has downstream; h-space = after tanh.  OUT (bn None): logits."""
    Y, Yhat = Y.double(), Yhat.double()
    if bn is None:
        zY, zH = Y, Yhat
    else:
        g = bn.weight.double() / (bn.running_var.double() + bn.eps).sqrt()
        mu, be = bn.running_mean.double(), bn.bias.double()
        zY, zH = (Y - mu) * g + be, (Yhat - mu) * g + be
    r = {"mse_preBN": ((Y - Yhat) ** 2).mean().item(),
         "nmse_z": (((zY - zH) ** 2).sum() / (zY ** 2).sum()).item(),
         "cos_z": ((zY * zH).sum() / (zY.norm() * zH.norm()).clamp(min=1e-30)).item()}
    if bn is not None:
        hY, hH = torch.tanh(zY), torch.tanh(zH)
        r["nmse_h"] = (((hY - hH) ** 2).sum() / (hY ** 2).sum()).item()
    return r


def fmt(r, s=None):
    txt = f"mse={r['mse_preBN']:.5f} nmse_z={r['nmse_z']:.4f} cos={r['cos_z']:.4f}"
    if "nmse_h" in r:
        txt += f" nmse_h={r['nmse_h']:.4f}"
    if s is not None:
        txt += f" s=[{float(s.min()):.4f}, {float(s.max()):.4f}]"
    return txt
