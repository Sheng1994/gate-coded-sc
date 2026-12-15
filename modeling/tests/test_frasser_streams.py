import torch
from stochastic.frasser_streams import xnor_layer_frasser
from stochastic.gate_streams import uniforms


def test_matches_bit_level_xnor():
    torch.manual_seed(0)
    x, w = torch.rand(2, 5) * 2 - 1, torch.rand(3, 5) * 2 - 1
    L = 50
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    fast = xnor_layer_frasser(x, w, L, "iid", g1)
    U, Uw = uniforms(L, 2, "iid", g2), uniforms(L, 2, "iid", g2)
    X = (U.unsqueeze(-1) < ((1 + x) / 2).unsqueeze(0)).long()                  # (L, B, in)
    W = (Uw[..., None, None] < ((1 + w) / 2)[None, None]).long()               # (L, B, out, in)
    bits = (X.unsqueeze(2) == W).long()                                        # XNOR
    assert torch.allclose(fast, 2 * bits.sum((0, 3)).float() / L - 5, atol=1e-5)


def test_converges_to_product_sum():
    torch.manual_seed(1)
    x, w = torch.rand(8, 64) * 1.8 - 0.9, torch.rand(16, 64) * 1.8 - 0.9
    est = xnor_layer_frasser(x, w, 1 << 13, "iid", torch.Generator().manual_seed(0), chunk=256)
    assert (est - x @ w.t()).abs().max() < 1.5


def test_rescaled_model_matches_analytic_and_beats_naive():
    import sys; sys.path.insert(0, ".")
    from models.baseline import build_model
    from stochastic.frasser_streams import correlation_mlp_frasser
    torch.manual_seed(3)
    m = build_model("B", hidden=(32,)).eval()
    x = torch.rand(16, 1, 28, 28) * 2 - 1
    ref = m(x)
    g = torch.Generator().manual_seed(0)
    err = lambda rs, L: (correlation_mlp_frasser(m, x, L, "iid", g, rescale=rs) - ref).abs().mean().item()
    assert err(True, 4096) < 0.5 * err(False, 4096)
