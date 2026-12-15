r"""
Does correlation reduce the finite-bitstream variance of a stochastic layer?

This is a mechanism-level measurement with no model confounds: one dense layer, ONE fixed set
of weights and activations, and the ONLY thing that changes is the correlation c.  We measure
the standard deviation of the APC output around its analytical expectation as a function of
(c, L).  Stage 1 measured this for a single synapse (std 0.249 at c=0 vs 0.147 at c=+1 for
px=0.7, py=0.6); here we ask whether it survives summation over a realistic fan-in, where the
shared activation RNG already correlates the error terms across i.

Run:  .venv/bin/python theory/verify_variance.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from stochastic.correlation import layer_apc_stochastic
from models.correlation_synapse import phi_xnor

g = torch.Generator().manual_seed(0)
torch.manual_seed(0)

B, n_in, n_out = 8, 256, 32
TRIALS = 24

for wname, wscale in [("standard init |w|<=1/sqrt(n)", 1 / n_in ** 0.5), ("O(1) weights |w|~U(-1,1)", 1.0)]:
    x = (torch.rand(B, n_in) * 2 - 1) * 0.8
    w = (torch.rand(n_out, n_in) * 2 - 1) * wscale
    print(f"\n== {wname};  fan-in {n_in} ==")
    print("   L   " + "".join(f"   c={c:+.2f}" for c in [-1.0, -0.5, 0.0, 0.5, 1.0]) + "     ratio c=+1 / c=0")
    for L in [16, 64, 256]:
        row = []
        for cval in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            c = torch.full((n_out, n_in), cval)
            u_th = phi_xnor(x.unsqueeze(1), w.unsqueeze(0), c.unsqueeze(0)).sum(-1)
            errs = torch.stack([layer_apc_stochastic(x, w, c, L, generator=g) - u_th for _ in range(TRIALS)])
            row.append(errs.std().item())
        print(f"  {L:4d}  " + "".join(f"  {v:7.3f}" for v in row) + f"   {row[4]/row[2]:16.3f}")

print("""
Reading: the numbers are the std of the APC output error, in the same units as the layer
pre-activation (a sum of n_in synapse values, each in [-1,1]).  A ratio below 1 in the last
column means positive correlation makes the layer's finite-bitstream estimate more accurate
at the same stream length L.""")
