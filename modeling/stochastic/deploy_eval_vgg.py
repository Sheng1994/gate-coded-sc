r"""
Exact integer inference of the exported gate VGG16 (export_vgg) on the GPU, fast enough to score every probe.

With the shared source on a full-period sequence (X = [s < m], R = [s < L/2]) a synapse's count over the L clocks is
    f11*a + f10*b + f01*(L/2 - a) + f00*(L/2 - b),     a = min(m, L/2),  b = max(m - L/2, 0),
so a layer is two ordinary integer convolutions of (a, b) plus a per-channel constant; padding level 0 gives
a = b = 0 and contributes only the constant, exactly as in hardware.  All partial sums are integers below
2^24, so float32 is exact.  run_closed (the golden generator) is the reference: check_against_closed() compares.
"""
import torch
import torch.nn.functional as F
from stochastic.exact_inference import TT, quantize


def prepare(cfg, device):
    L, h = cfg["L"], cfg["L"] // 2
    out = []
    for e in cfg["layers"]:
        f = TT[e["gates"]].float()                                           # (out, n, 4): f00 f01 f10 f11
        q = {"conv": e["conv"], "pool": e["pool"], "pad": e["pad"],
             "k0": (h * (f[..., 0] + f[..., 1]).sum(1)).to(device),
             "wa": f[..., 3] - f[..., 1], "wb": f[..., 2] - f[..., 0]}
        if e["conv"]:
            shp = (e["n_out"], e["in_ch"], e["k"], e["k"])
            q["wa"], q["wb"] = q["wa"].reshape(shp), q["wb"].reshape(shp)
            q["thr"] = e["thr"].float().t().contiguous().to(device)           # (L, out)
            q["dir"] = (e["dir"] > 0).to(device)
        q["wa"], q["wb"] = q["wa"].to(device), q["wb"].to(device)
        out.append(q)
    return {"L": L, "layers": out}


@torch.no_grad()
def run_fast(prep, m0):
    """m0 (B, 3, 32, 32) integer levels on the device -> OUT counts (B, 10) int64 on the CPU."""
    L, h = prep["L"], prep["L"] // 2
    m = m0.float()
    for q in prep["layers"]:
        a, b = m.clamp(max=h), (m - h).clamp(min=0)
        if q["conv"]:
            c = F.conv2d(a, q["wa"], padding=q["pad"]) + F.conv2d(b, q["wb"], padding=q["pad"]) + q["k0"].view(1, -1, 1, 1)
            thr, d = q["thr"].view(L, 1, -1, 1, 1), q["dir"].view(1, -1, 1, 1)
            m = torch.zeros_like(c)
            for k in range(L):
                m += torch.where(d, c >= thr[k], c <= thr[k]).float()
            if q["pool"]:
                m = F.max_pool2d(m, 2)
        else:
            a, b = a.flatten(1), b.flatten(1)
            c = a @ q["wa"].t() + b @ q["wb"].t() + q["k0"]
            return c.round().long().cpu()


def input_levels(x, L=16):
    """Normalised bipolar images -> B2S levels, the same rule as the golden builder."""
    return quantize(((1 + x) / 2).cpu(), L)


@torch.no_grad()
def deploy_accuracy(model, loader, device, L=16):
    """Export the model as it is (hard gates, current BN running statistics) and score it in integer arithmetic.
    Prediction = argmax of the OUT counts with the lowest index on ties (torch CPU argmax), as on the board."""
    from stochastic.exact_inference_vgg import export_vgg
    was = next(model.parameters()).device
    model.cpu()
    cfg = export_vgg(model, L)
    model.to(was)
    prep = prepare(cfg, device)
    correct = tot = 0
    for x, y in loader:
        cnt = run_fast(prep, input_levels(x, L).to(device))
        correct += (cnt.argmax(1) == y).sum().item(); tot += y.numel()
    return correct / tot, cfg


@torch.no_grad()
def check_against_closed(cfg, m0, device):
    """True if run_fast reproduces run_closed's OUT counts on the images m0 (B, 3, 32, 32)."""
    from stochastic.exact_inference_vgg import run_closed
    rec, _ = run_closed(cfg, m0, keep=())
    return torch.equal(run_fast(prepare(cfg, device), m0.to(device)), rec["OUT"]["count"])
