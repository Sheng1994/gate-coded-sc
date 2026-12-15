"""Physical correlation generators (Stage 14 first version).

Mechanisms:
  1. independent       : Y from its own source                     -> c = 0
  2. shared            : Y from X's source                          -> c = +1
  3. anti-shared       : Y from (1 - U_X)                           -> c = -1
  4. mux-mixed         : per-bit MUX between (shared | anti-shared) and independent with
                         select probability alpha = |c| from a third source -> any c in [-1,1]
Expected joint probability of (4):  q = |c|·q_ext + (1-|c|)·px·py  (verified Stage 1).
"""
import torch
from .rng import Source


def correlated_pair(px, py, c, L, generator=None, device="cpu"):
    """Generate (X, Y) streams with target SCC c.  px, py, c broadcastable tensors."""
    shape = torch.broadcast_shapes(px.shape, py.shape, c.shape)
    px, py, c = px.expand(shape), py.expand(shape), c.expand(shape)
    srcX, srcY, srcS = (Source(L, shape, generator, device) for _ in range(3))
    X = srcX.bits(px)
    Y_ind = srcY.bits(py)
    Y_pos = srcX.bits(py)
    Y_neg = srcX.bits(py, invert=True)
    Y_dep = torch.where((c >= 0).unsqueeze(0), Y_pos, Y_neg)
    S = srcS.bits(c.abs())
    Y = torch.where(S == 1, Y_dep, Y_ind)
    return X, Y


def layer_streams(x, w, c, L, generator=None, device="cpu"):
    """Streams for one dense layer, hardware-style:
       * all activations x_i share ONE RNG (as in the baseline paper)
       * weights w_ij use a second RNG, per-synapse MUX-mixed with the activation RNG
         (or its inverse) with probability |c_ij|.
       x: (B, in) bipolar,  w: (out, in),  c: (out, in) -> X (L,B,1,in), W (L,B,out,in)"""
    B, n_in = x.shape
    n_out = w.shape[0]
    px = ((1 + x) / 2).unsqueeze(1)                    # (B,1,in)
    pw = ((1 + w) / 2).unsqueeze(0).expand(B, n_out, n_in)
    cc = c.unsqueeze(0).expand(B, n_out, n_in)
    UA = torch.rand((L, B, 1, n_in), generator=generator, device=device)   # activation RNG (shared over j)
    UW = torch.rand((L, B, n_out, n_in), generator=generator, device=device)
    US = torch.rand((L, B, n_out, n_in), generator=generator, device=device)
    X = (UA < px).to(torch.int8)
    W_ind = (UW < pw).to(torch.int8)
    W_dep = torch.where((cc >= 0).unsqueeze(0), (UA < pw), ((1 - UA) < pw)).to(torch.int8)
    S = US < cc.abs()
    W = torch.where(S, W_dep, W_ind)
    return X, W


def layer_apc_stochastic(x, w, c, L, gate="XNOR", chunk=8, generator=None, device="cpu"):
    """Memory-bounded Mode B evaluation of one dense layer: returns the bipolar APC output
    u = 2·(1/L)·Σ_t Σ_i gate(X_i(t), W_ij(t)) − n_in, streaming over L in chunks so that at most
    chunk×B×out×in uniforms are alive at once.  Same RNG structure as layer_streams."""
    from .boolean_gates import gate_bits
    B, n_in = x.shape
    n_out = w.shape[0]
    px = ((1 + x) / 2).unsqueeze(1)
    pw = ((1 + w) / 2).unsqueeze(0)
    cc = c.unsqueeze(0)
    pos = (cc >= 0)
    acc = torch.zeros(B, n_out, device=device)
    done = 0
    while done < L:
        l = min(chunk, L - done)
        UA = torch.rand((l, B, 1, n_in), generator=generator, device=device)
        X = UA < px
        W_dep = torch.where(pos, UA < pw, (1 - UA) < pw)
        UW = torch.rand((l, B, n_out, n_in), generator=generator, device=device)
        W_ind = UW < pw
        S = torch.rand((l, B, n_out, n_in), generator=generator, device=device) < cc.abs()
        W = torch.where(S, W_dep, W_ind)
        Z = gate_bits(gate, X.expand_as(W).to(torch.int8), W.to(torch.int8))
        acc += Z.sum(0).sum(-1).float()
        done += l
    return 2 * acc / L - n_in
