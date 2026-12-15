"""Forward hooks on the FP32 teacher: every layer's input and pre-BN output on the calibration images."""
import torch
from stochastic.exact_inference_cnn import LAYERS


@torch.no_grad()
def collect_fp(fp, x, batch=1000):
    """Returns {name: (X_in, Y_preBN)} of the continuous FP32 network.  C5's output is flattened to (B, 120)."""
    ins, outs, hooks = {}, {}, []
    for name, gname, _, _, _ in LAYERS:
        def hook(mod, inp, out, name=name):
            ins.setdefault(name, []).append(inp[0])
            outs.setdefault(name, []).append(out)
        hooks.append(getattr(fp, gname).register_forward_hook(hook))
    try:
        for i in range(0, len(x), batch):
            fp(x[i:i + batch])
    finally:
        for h in hooks:
            h.remove()
    res = {}
    for name, *_ in LAYERS:
        Y = torch.cat(outs[name])
        res[name] = (torch.cat(ins[name]), Y.flatten(1) if name == "C5" else Y)
    return res
