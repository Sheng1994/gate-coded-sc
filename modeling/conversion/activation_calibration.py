r"""
Per-boundary activation range a_l:  level m = Q17(clamp(tanh(z) / a_l, -1, 1)),  value fed on = a_l * x(m).

This keeps the teacher's function (tanh) and only changes what the 17 levels cover: a_l < 1 spends them on
[-a_l, a_l] and clips beyond.  It is free in hardware: the thresholds are re-folded with the new mapping, and the
next layer's gates are mapped against the weight w * a_l.  a_l is chosen by grid search to minimise the error the
quantisation causes in the teacher's NEXT layer (z-space, after its BN), on the converted network's own activations.
"""
import torch
from stochastic.exact_inference_cnn import LAYERS
from conversion.lenet import to_level, level_value, fp_bn

DEFAULT_GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]


@torch.no_grad()
def calibrate_act_scale(h, fp, li_next, grid=DEFAULT_GRID):
    mod, bn = getattr(fp, LAYERS[li_next][1]), fp_bn(fp, li_next)

    def z(inp):
        y = mod(inp)
        y = y.flatten(1) if li_next == 2 else y
        return y if bn is None else bn(y)

    ref = z(h)
    errs = [(((z(a * level_value(to_level(h, a))) - ref) ** 2).sum() / (ref ** 2).sum()).item() for a in grid]
    best = min(range(len(grid)), key=lambda i: errs[i])
    return grid[best], dict(zip(grid, errs))
