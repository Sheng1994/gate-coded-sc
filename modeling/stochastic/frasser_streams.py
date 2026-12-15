r"""
Faithful Mode-B simulation of the baseline paper's two-RNG architecture (Frasser et al., TNNLS 2023):
ONE activation RNG U drives every activation stream  X_i(t)  = [U(t)  < px_i],
ONE weight RNG     Uw drives every weight stream     W_ij(t) = [Uw(t) < pw_ij],
synapse = XNOR, APC over the fan-in.

This corrects the earlier simulator (`stochastic/correlation.py::layer_apc_stochastic`), which gave every
activation input its own independent RNG.  That choice does not change expectations but does change the
variance, so every stream-length comparison against the gate networks must use this file.

    XNOR(X, W) = 1 - X - W + 2XW   =>   count_j(t) = n - sum_i X_i - sum_i W_ij + 2 X(t) . W_j(t)
"""
import torch
from stochastic.gate_streams import uniforms


@torch.no_grad()
def xnor_layer_frasser(x, w, L, rng="iid", generator=None, chunk=8):
    """x (B, in) bipolar, w (out, in) bipolar.  Returns the bipolar APC output u (B, out)."""
    B, n_in = x.shape
    px = (1 + x) / 2
    pw = (1 + w.clamp(-1, 1)) / 2
    U = uniforms(L, B, rng, generator, x.device, which=0)
    Uw = uniforms(L, B, rng, generator, x.device, which=1)
    count = torch.zeros(B, w.shape[0], device=x.device)
    for t0 in range(0, L, chunk):
        u, uw = U[t0:t0 + chunk], Uw[t0:t0 + chunk]                       # (l, B)
        X = (u.unsqueeze(-1) < px.unsqueeze(0)).float()                   # (l, B, in)
        W = (uw[..., None, None] < pw[None, None]).float()                # (l, B, out, in)
        XW = (W @ X.unsqueeze(-1)).squeeze(-1)                            # (l, B, out)
        count += (n_in - X.sum(-1, keepdim=True) - W.sum(-1) + 2 * XW).sum(0)
    return 2 * count / L - n_in


@torch.no_grad()
def correlation_mlp_frasser(model, x, L, rng="iid", generator=None, rescale=True):
    """Mode B for a c=0 CorrelationMLP (Baseline B) under the two-RNG architecture.

    rescale=True maps every neuron's weights to full scale, w'_ij = w_ij / s_j with s_j = max_i |w_ij|,
    and multiplies the counted APC value back by s_j.  That per-neuron constant is exactly what a hardware
    implementation folds into the following BN / threshold, so it changes nothing analytically.  Without it
    a trained net's small weights (|w| ~ 0.04) make every weight stream nearly the same bit [Uw < 0.5], and
    only the few clocks with Uw near 0.5 carry any weight information (observed: ~11% accuracy at L<=64)."""
    from models.correlation_linear import CorrelationLinear
    h = x.flatten(1)
    for m in model.net:
        if isinstance(m, CorrelationLinear):
            assert m.c_mode == "zero", "the two-RNG architecture implements c = 0 only"
            w = m.weight.clamp(-1, 1)
            s = w.abs().amax(1).clamp(min=1e-8) if rescale else torch.ones(w.shape[0])
            h = s * xnor_layer_frasser(h, w / s[:, None], L, rng, generator)
            if m.bias is not None:
                h = h + m.bias
        else:
            h = m(h)
    return h
