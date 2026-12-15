"""17-level activation statistics of every layer boundary (FP teacher and converted network)."""
import torch
from conversion import gate_dictionary as gd


def level_stats(h, m, L=None):
    """h: continuous activation in FP units, m: its levels (same shape) on 0..L (default: the gate dictionary's L)."""
    L = gd.L if L is None else L
    hist = torch.bincount(m.flatten().long(), minlength=L + 1).double()
    p = hist / hist.sum()
    nz = p[p > 0]
    return {"min": h.min().item(), "max": h.max().item(), "mean": h.mean().item(), "std": h.std().item(),
            "hist17": [round(v, 5) for v in p.tolist()], "frac_level0": p[0].item(), "frac_level16": p[L].item(),
            "frac_saturated": (p[0] + p[L]).item(), "frac_abs_gt_0.95": (h.abs() > 0.95).float().mean().item(),
            "entropy_bits": float(-(nz * nz.log2()).sum())}


def fmt_stats(name, s):
    hist = " ".join(f"{100 * v:4.1f}" for v in s["hist17"])
    return (f"{name:9s} min={s['min']:+.3f} max={s['max']:+.3f} mean={s['mean']:+.3f} std={s['std']:.3f} "
            f"L0={100 * s['frac_level0']:5.1f}% L16={100 * s['frac_level16']:5.1f}% sat={100 * s['frac_saturated']:5.1f}% "
            f"H={s['entropy_bits']:.2f}b\n          hist% [{hist}]")
