r"""
Exact integer inference for the shared-source gate VGG16 (models/gate_vgg.py), the same rules as
exact_inference_cnn.py: L = 16 clocks, X = [s < m], R = [s < 8], exact APC, integer thresholds folded from
BN + tanh + the next layer's B2S, 2x2 max-pool on levels, padding level 0.  Multi-channel input.
"""
import torch
from stochastic.exact_inference import neuron_levels
from stochastic.exact_inference_cnn import fold_thresholds, cols, pool2, counts_closed, _neuron


@torch.no_grad()
def export_vgg(model, L):
    model.eval()
    layers, i = [], 0
    cfg = model.cfg
    for li, v in enumerate(cfg):
        if v == "M":
            continue
        g, bn = model.convs[i], model.bns[i]
        gates, _ = g.hard_choice()
        d = torch.where(bn.weight < 0, -1, 1)
        f = lambda u, bn=bn: torch.tanh(bn(u[:, :, None, None]))[:, :, 0, 0]
        e = {"name": f"conv{i}", "gates": gates.long(), "n_in": g.in_features, "n_out": g.out_features,
             "conv": True, "k": g.k, "in_ch": g.in_ch, "pad": 1, "pool": 2 if cfg[li + 1] == "M" else 0}
        e["thr"], e["dir"] = fold_thresholds(f, g.in_features, g.out_features, L, d), d
        layers.append(e)
        i += 1
    g = model.fo
    gates, _ = g.hard_choice()
    layers.append({"name": "OUT", "gates": gates.long(), "n_in": g.in_features, "n_out": g.out_features,
                   "conv": False, "k": None, "in_ch": None, "pad": 0, "pool": 0})
    return {"L": L, "layers": layers}


def run_closed(cfg, m0, keep=("pooled",)):
    """m0 (B, 3, 32, 32) input levels 0..16.  Returns (record, pred); record[name] holds the requested
    tensors among count / level / pooled (all int64)."""
    L, src, rec = cfg["L"], m0, {}
    for e in cfg["layers"]:
        if e["conv"]:
            mc, Ho, Wo = cols(src, e["k"], e["pad"])
            c = counts_closed(mc, e["gates"], L)
            lev = _neuron(c, e).reshape(-1, e["n_out"], Ho, Wo)
            nxt = pool2(lev) if e["pool"] else lev
            r = {"count": c.reshape(-1, e["n_out"], Ho, Wo), "level": lev, "pooled": nxt}
            src = nxt
        else:
            c = counts_closed(src.flatten(1).unsqueeze(-1), e["gates"], L)[..., 0]
            r = {"count": c}
        rec[e["name"]] = {k: v for k, v in r.items() if k in keep or e["name"] == "OUT"}
    return rec, rec["OUT"]["count"].argmax(1)
