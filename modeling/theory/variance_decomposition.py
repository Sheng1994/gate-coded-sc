r"""
Why is the shared-source gate network far less robust than the independent-source one under i.i.d. RNGs?

Hypothesis: ~80% of MNIST pixels are background (x = -1, so X_i(t) = 0 always).  A background synapse's
output bit then depends only on the source bit R(t); in the shared-source layer R(t) = [U(t) < 0.5] is
the same single coin for every synapse, so hundreds of synapses flip together each clock and the APC
error variance grows like n^2 instead of n.

Test: split the first layer's synapses by whether their input pixel is background.  Replace one group's
gates by the constant TRUE gate (no noise at all) and measure the APC error std that the other group
alone produces, for both trained networks, at L = 64 with i.i.d. uniforms.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models.gate_layer import GateMLP, GATE_NAMES
from stochastic.gate_streams import gate_layer_stochastic
from experiments.common import mnist_loaders

TRUE = GATE_NAMES.index("TRUE")
_, te = mnist_loaders("./data", 64)
x = next(iter(te))[0].flatten(1)                                   # (64, 784) bipolar
bg = (x <= -0.999)                                                 # background pixels, per sample
print(f"background fraction of pixels: {bg.float().mean():.3f}")
L, TRIALS = 64, 12
for src in ["shr", "ind"]:
    m = GateMLP(source=src); m.load_state_dict(torch.load(f"results/gates/mnist_G{src}_h256_s0_is0.3_lr0.02.pt", map_location="cpu"))
    m.eval(); m.set_hard(True)
    layer = m.gate_layers()[0]
    g, s = layer.hard_choice()
    exact = layer(x)
    res = {}
    for name, keep in [("all synapses", None), ("background only", True), ("foreground only", False)]:
        errs = []
        for t in range(TRIALS):
            gen = torch.Generator().manual_seed(t)
            # samples differ in which pixels are background, so run them one at a time
            e = []
            for b in range(x.shape[0]):
                gb = g.clone()
                if keep is not None:
                    silence = (~bg[b]) if keep else bg[b]                   # inputs whose synapses become TRUE
                    gb[:, silence] = TRUE
                est = gate_layer_stochastic(x[b:b + 1], gb, s, layer.states, L, 0.5, "iid", gen)
                ref = layer(x[b:b + 1]) if keep is None else None
                e.append(est)
            est = torch.cat(e)
            if keep is None:
                errs.append(est - exact)
            else:
                # analytic value of the modified layer, computed through the same factorisation at huge L is
                # unnecessary: the constant gates are exact, so the modified layer's expectation is
                # exact minus the silenced synapses' analytic contribution plus their constant +1.
                errs.append(est)
        E = torch.stack(errs)                                            # (TRIALS, B, out)
        res[name] = (E - E.mean(0, keepdim=True)).std().item() if keep is not None else E.std().item()
    print(f"\n{src}:  first-layer APC error std at L={L}, i.i.d.")
    for k, v in res.items():
        print(f"   {k:18s} {v:7.3f}")
    print(f"   sqrt(bg^2 + fg^2)  {(res['background only']**2 + res['foreground only']**2) ** 0.5:7.3f}   (value if the two groups were uncorrelated)")
