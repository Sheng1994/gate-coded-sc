r"""
The reduction theorem for the correlation-programmable XNOR synapse.

THEOREM (exact, no approximation).  For all c in [-1,1] and all (x,w) with |x| >= |w|:

    Phi(x,w;c) = w * [ (1-|c|)*x + |c|*sign(x) ]  +  c * (1 - |x|)
                 \_________ MAC with a per-synapse ________/     \__ linear in c __/
                            soft-sign-shaped activation            on the feature 1-|x|

Proof: |x| >= |w| implies |x - s*w| = |x| - s*sign(x)*w with s = sign(c); substitute into
Phi = (1-|c|)xw + s|c|(1-|x-s*w|) and collect terms.  (Both sign branches give the same
closed form; verified below.)

CONSEQUENCES.
1. On the branch |x| >= |w| the correlation parameter buys NO new interaction between x and w.
   A layer u_j = sum_i Phi(x_i,w_ij;c_ij) equals
        sum_i w_ij * g(x_i; c_ij)  +  sum_i c_ij * (1 - |x_i|),
   i.e. an ordinary MAC whose activation is per-synapse interpolated between x and sign(x),
   PLUS an ordinary linear layer applied to the fixed feature vector (1 - |x_i|).
   The second term is absorbable by the following per-neuron affine only in its mean, but it
   carries no weight interaction at all.
2. All genuinely new behaviour lives on the complementary branch |x| < |w|, whose measure is
   P(|x| < |w|) ~ E|w|.  With the standard init |w| <= 1/sqrt(fan_in) that branch is ~3% of
   synapses; with |w| ~ U(-1,1) it is ~50%.
3. Therefore correlation can only act as a genuine computational degree of freedom when
   |w| = O(1), which forces the fan-in accumulation to be averaged rather than summed.

This is the theoretical explanation of the Stage 5 result that c stays at 0 and buys nothing.

Run:  .venv/bin/python theory/verify_degeneracy.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.manual_seed(0)
from models.correlation_synapse import phi_xnor

ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("  " + extra if extra else ""))

N = 500000
x = torch.rand(N) * 2 - 1
w = torch.rand(N) * 2 - 1
c = torch.rand(N) * 2 - 1

def reduced(x, w, c):
    return w * ((1 - c.abs()) * x + c.abs() * torch.sign(x)) + c * (1 - x.abs())

# ---- 1. the identity, on its branch ---------------------------------------
branch = x.abs() >= w.abs()
err = (phi_xnor(x, w, c) - reduced(x, w, c))[branch].abs().max()
check("exact identity holds whenever |x| >= |w|", err < 1e-6, f"max err={err:.2e}  branch={branch.float().mean():.2%} of samples")
err_off = (phi_xnor(x, w, c) - reduced(x, w, c))[~branch].abs().mean()
check("identity genuinely fails off-branch", err_off > 1e-3, f"mean err={err_off:.4f}")

# separately for each sign of c
for lo, hi, nm in [(0.0, 1.0, "c>0"), (-1.0, 0.0, "c<0")]:
    cc = torch.empty(N).uniform_(lo, hi)
    b = x.abs() >= w.abs()
    e = (phi_xnor(x, w, cc) - reduced(x, w, cc))[b].abs().max()
    check(f"identity holds for {nm}", e < 1e-6)

# ---- 2. how much of the layer is explained by the reduction ----------------
print("\n== fraction of synapses on the reducible branch, and residual of the reduced model ==")
print("  |w| bound   P(|x|>=|w|)   relative residual of the reduced layer")
n_in, n_out, B = 784, 256, 256
xb = torch.rand(B, n_in) * 2 - 1
for W in [1 / n_in ** 0.5, 0.1, 0.3, 1.0]:
    wb = (torch.rand(n_out, n_in) * 2 - 1) * W
    cb = torch.rand(n_out, n_in) * 2 - 1
    X, Wt, C = xb.unsqueeze(1), wb.unsqueeze(0), cb.unsqueeze(0)
    u = phi_xnor(X, Wt, C).mean(-1)
    ur = reduced(X, Wt, C).mean(-1)
    frac = (X.abs() >= Wt.abs()).float().mean()
    rel = (u - ur).abs().mean() / u.std()
    print(f"  {W:9.4f}   {frac:10.3f}   {rel:34.5f}")
    if W < 0.05:
        check("standard init: layer is reducible to <2% of its own scale", rel < 0.02)
    if W == 1.0:
        check("O(1) weights: reduction fails (c genuinely interacts with w)", rel > 0.1)

# ---- 3. the w-free part dominates at standard init -------------------------
print("\n== decomposition of the c-dependent part at standard init ==")
W = 1 / n_in ** 0.5
wb = (torch.rand(n_out, n_in) * 2 - 1) * W
cb = torch.rand(n_out, n_in).abs()
X, Wt, C = xb.unsqueeze(1), wb.unsqueeze(0), cb.unsqueeze(0)
c_part = phi_xnor(X, Wt, C) - (1 - C.abs()) * X * Wt
bias_term = C * (1 - X.abs())
inter_term = Wt * C.abs() * torch.sign(X)
print(f"  std of the w-free bias term  c*(1-|x|)      : {bias_term.std():.4f}")
print(f"  std of the interaction term  w*|c|*sign(x)  : {inter_term.std():.4f}")
print(f"  variance share of the interaction term      : {inter_term.var()/(bias_term.var()+inter_term.var()):.4%}")
check("interaction term carries <1% of the c-part variance at standard init",
      inter_term.var() / (bias_term.var() + inter_term.var()) < 0.01)

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
