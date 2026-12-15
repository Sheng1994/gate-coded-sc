r"""
Layer-output reconstruction: choose the hard gates to minimise |Y_fp - (s Z + t)|^2 over the calibration positions.

local_search (Method 3, gradient-free).  Gates of one output channel only affect that channel, so every channel is an
independent problem.  For the residual r = Y - s Z - t, moving synapse i of channel j from gate k to k' changes the
SSE by
    -2 s <r, D> + s^2 |D|^2,    D_n = phi_k'(m_ni) - phi_k(m_ni)
and since phi only depends on the 17 levels, <r, D> = sum_m R_ji(m) D(m) with R_ji(m) = sum_{n: m_ni = m} r_nj and
|D|^2 = sum_m H_i(m) D(m)^2.  One pass over the data gives the exact gain of all 16 gates for all synapses; each sweep
applies the best move of the top candidate_fraction synapses per channel (the moves interact, so a channel whose
error rises falls back to its single best move, which is exact), then s and t are refitted in closed form.
The FP weights are never touched.

soft_recon (optional).  Each synapse keeps 16 logits; the soft gate is sum_k softmax(z/tau)_k phi_k (the existing
GateLinear / GateConv2d mixture), tau annealed; loss = normalised output MSE + lambda * mean(1 - max p).  Only the
logits and the channel scale / offset (= the BN affine after folding) are trained.  Returns the logits; the caller
hardens them with argmax.
"""
import copy
import math
import torch
import torch.nn.functional as F
from conversion import gate_dictionary as gd
from conversion.gate_dictionary import phi
from conversion.weight_mapping import layer_output, fit_output_scale, layer_metrics, level_hist, fmt
from conversion.lenet import level_value


def tanh_weight(Y, bn):
    """Per-sample weight (1 - tanh(z)^2)^2: errors where the teacher's tanh is saturated matter less."""
    if bn is None:
        return None
    g = bn.weight.double() / (bn.running_var.double() + bn.eps).sqrt()
    z = (Y.double() - bn.running_mean.double()) * g + bn.bias.double()
    return (1 - torch.tanh(z) ** 2) ** 2


def _level_sums(M, r, w=None):
    """R (out, n_in, 17) = sum over positions of r at each level; H (out|1, n_in, 17) the (weighted) level counts."""
    N, n_in = M.shape
    out, nl = r.shape[1], gd.L + 1
    chunk = max(1024, (1 << 24) // (n_in * nl))
    off = torch.arange(n_in) * nl
    R = torch.zeros(out, n_in * nl, dtype=torch.float64)
    H = torch.zeros(out, n_in * nl, dtype=torch.float64) if w is not None else None
    for i in range(0, N, chunk):
        idx = M[i:i + chunk].long() + off
        oh = torch.zeros(idx.shape[0], n_in * nl, dtype=torch.float64).scatter_(1, idx, 1.0)
        R += r[i:i + chunk].t() @ oh
        if w is not None:
            H += w[i:i + chunk].t() @ oh
    return R.view(out, n_in, nl), (None if H is None else H.view(out, n_in, nl))


@torch.no_grad()
def local_search(M, Y, gates, s, t, shared, frac=0.1, iters=3, sweeps=20, weight=None, bn=None, log=print):
    PH = phi()
    Yd = Y.double()
    out, n_in = gates.shape
    K = max(1, math.ceil(frac * n_in))
    H1 = level_hist(M).unsqueeze(0) if weight is None else None
    sse = lambda Z, s, t: ((Yd - Z.double() * s - t) ** 2 * (1 if weight is None else weight)).sum(0)
    Z = layer_output(M, gates)
    rows = torch.arange(out)[:, None].expand(out, K)
    for it in range(iters):
        moves, e0 = 0, sse(Z, s, t).sum()
        for sw in range(sweeps):
            r = Yd - Z.double() * s - t
            R, Hw = _level_sums(M, r if weight is None else weight * r, weight)
            Hw = H1 if Hw is None else Hw
            D = PH.view(1, 1, 16, gd.L + 1) - PH[gates].unsqueeze(2)                 # (out, n_in, 16, 17)
            s3 = s.view(-1, 1, 1)
            gain = 2 * s3 * (R.unsqueeze(2) * D).sum(-1) - s3 ** 2 * (Hw.unsqueeze(2) * D * D).sum(-1)
            bg, bk = gain.max(-1)                                                     # (out, n_in)
            val, idx = bg.topk(K, dim=1)
            ok = val > 1e-9 * float(e0) / out
            if not ok.any():
                break
            new = gates.clone()
            new[rows[ok], idx[ok]] = bk[rows[ok], idx[ok]]
            Zn = layer_output(M, new)
            bad = (sse(Zn, s, t) > sse(Z, s, t)) & ok.any(1)
            if bad.any():
                j = bad.nonzero()[:, 0]
                new[j] = gates[j]
                new[j, idx[j, 0]] = bk[j, idx[j, 0]]
                Zn = layer_output(M, new)
            moves += int((new != gates).sum())
            gates, Z = new, Zn
        s, t = fit_output_scale(Y, Z, shared, weight)
        log(f"    recon iter {it + 1}: {moves} gate changes in {sw + 1} sweeps  "
            + fmt(layer_metrics(Y, Z.double() * s + t, bn), s))
    return gates, s, t


def soft_recon(gate_mod, lev, Y, bn, gates0, s0, t0, li, steps, lr, tau0, tau1, lam, batch, init_logit, space,
               device, seed=0, log=print):
    g = copy.deepcopy(gate_mod).to(device)
    g.hard, g.ste, g._cache = False, False, None
    with torch.no_grad():
        g.logits.copy_(init_logit * F.one_hot(gates0.long(), 16).float().view_as(g.logits))
    g.logits.requires_grad_(True)
    s = torch.nn.Parameter(s0.float().clone().to(device))
    t = torch.nn.Parameter(t0.float().clone().to(device))
    bnd = None if bn is None else copy.deepcopy(bn).to(device).eval()
    opt = torch.optim.Adam([g.logits, s, t], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    view = (1, -1, 1, 1) if Y.dim() == 4 else (1, -1)
    for step in range(steps):
        g.tau = tau0 * (tau1 / tau0) ** (step / max(steps - 1, 1))
        idx = torch.randint(len(lev), (batch,), generator=gen)
        v = level_value(lev[idx]).to(device)
        if li == 0:
            v = F.pad(v, (2, 2, 2, 2), value=-1.0)
        u = g(v)
        u = u.flatten(1) if li == 2 else u
        y, tgt = u * s.view(view) + t.view(view), Y[idx].to(device)
        if bnd is None:
            zh, zt = y, tgt
        else:
            zh, zt = bnd(y), bnd(tgt)
            if space == "h":
                zh, zt = torch.tanh(zh), torch.tanh(zt)
        rec = ((zh - zt) ** 2).mean() / (zt ** 2).mean()
        hard = (1 - g.probs().max(-1).values).mean()
        loss = rec + lam * hard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(steps // 4, 1) == 0 or step == steps - 1:
            flips = int((g.logits.detach().argmax(-1).cpu() != gates0.view(g.logits.shape[:-1])).sum())
            log(f"    soft step {step:4d} tau={g.tau:.3f} recon={rec.item():.4f} (1-maxp)={hard.item():.3f} "
                f"argmax changes={flips}")
    return g.logits.detach().cpu(), s.detach().cpu().double(), t.detach().cpu().double()
