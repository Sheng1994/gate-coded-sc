r"""
Weight-free gate synapse:  z = F(X, R)  where X is the activation stream (bipolar x) and R is a
random-source stream with P(R=1)=pr (bipolar r) and dependence c on X.  Training only picks F
among the 16 two-input Boolean functions.

Using P(F=1) = a0 + a1*px + a2*pr + a3*q(c), each gate becomes a FIXED univariate function of x.
This script enumerates the distinct functions each source configuration yields and checks them
against real bitstreams.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import itertools, torch
from models.correlation_synapse import GATE_TT, phi_gate
from stochastic.correlation import correlated_pair
from stochastic.boolean_gates import gate_bits
from stochastic.bitstream import estimate_bipolar

xs = torch.linspace(-1, 1, 201)

def library(r, c):
    out = {}
    for name in GATE_TT:
        z = phi_gate(name, xs, torch.full_like(xs, r), torch.full_like(xs, c))
        out[name] = z
    # group gates that give the same function of x
    groups = []
    for name, z in out.items():
        for gset in groups:
            if torch.allclose(out[gset[0]], z, atol=1e-6):
                gset.append(name); break
        else:
            groups.append([name])
    return out, groups

def describe(z):
    """Name the function by matching simple templates."""
    x = xs
    T = {
        "-1": -torch.ones_like(x), "0": torch.zeros_like(x), "+1": torch.ones_like(x),
        "x": x, "-x": -x,
        "(x-1)/2": (x - 1) / 2, "(x+1)/2": (x + 1) / 2, "(-x-1)/2": (-x - 1) / 2, "(1-x)/2": (1 - x) / 2,
        "ReLU(x)": x.clamp(min=0), "-ReLU(x)": -x.clamp(min=0), "ReLU(-x)": (-x).clamp(min=0), "-ReLU(-x)": -(-x).clamp(min=0),
        "ReLU(x)-1": x.clamp(min=0) - 1, "ReLU(-x)-1": (-x).clamp(min=0) - 1,
        "1-ReLU(x)": 1 - x.clamp(min=0), "1-ReLU(-x)": 1 - (-x).clamp(min=0),
        "|x|": x.abs(), "-|x|": -x.abs(), "1-|x|": 1 - x.abs(), "|x|-1": x.abs() - 1,
        "min(x,0)": x.clamp(max=0), "max(x,0)": x.clamp(min=0),
    }
    for k, v in T.items():
        if torch.allclose(z, v, atol=1e-6):
            return k
    return "?"

g = torch.Generator().manual_seed(0)
for label, r, c in [("independent source, p=0.5", 0.0, 0.0),
                    ("shared RNG with activation, p=0.5", 0.0, 1.0),
                    ("inverted shared RNG, p=0.5", 0.0, -1.0)]:
    out, groups = library(r, c)
    print(f"\n== {label}:  {len(groups)} distinct functions from 16 gates ==")
    for gset in groups:
        print(f"   {describe(out[gset[0]]):>12s}   <-  {', '.join(gset)}")
    # bitstream check
    xb = torch.linspace(-0.9, 0.9, 7)
    X, R = correlated_pair((1 + xb) / 2, torch.full_like(xb, (1 + r) / 2), torch.full_like(xb, c), L=1 << 16, generator=g)
    err = max((estimate_bipolar(gate_bits(n, X, R)) - phi_gate(n, xb, torch.full_like(xb, r), torch.full_like(xb, c))).abs().max().item() for n in GATE_TT)
    print(f"   bitstream check, L=65536: max |measured - analytic| = {err:.4f}")

# union over the three dependence states
print("\n== union of the three dependence states ==")
allf = {}
for r, c in [(0.0, 0.0), (0.0, 1.0), (0.0, -1.0)]:
    out, _ = library(r, c)
    for n, z in out.items():
        key = describe(z)
        allf.setdefault(key, z)
print(f"   {len(allf)} distinct functions: {sorted(allf)}")
