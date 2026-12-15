import pytest
import torch
import torch.nn.functional as F
from models.gate_conv import GateConv2d, GateLeNet5
from models.gate_layer import GATE_NAMES
from models.correlation_synapse import phi_gate
from stochastic.exact_inference import quantize, make_sequence, neuron_levels
from stochastic.exact_inference_cnn import export_lenet5, run_closed, run_bit, cols, counts_closed


def rand_lenet(seed):
    torch.manual_seed(seed)
    m = GateLeNet5()
    with torch.no_grad():
        for bn in (m.bn1, m.bn3, m.bn5, m.bn6):
            n = bn.num_features
            bn.running_mean.copy_(torch.randn(n) * 2)
            bn.running_var.copy_(torch.rand(n) * 3 + 0.5)
            bn.weight.copy_(torch.randn(n))
            bn.bias.copy_(torch.randn(n) * 0.5)
    m.eval(); m.set_hard(True)
    return m


def test_gate_conv_equals_definition():
    torch.manual_seed(0)
    layer = GateConv2d(2, 3, 3).double()
    x = torch.rand(2, 2, 6, 6, dtype=torch.double) * 2 - 1
    pi = layer.probs().view(3, 18, 1, 16)
    patches = F.unfold(x, 3)                                                   # (B, 18, P), order (c, ky, kx)
    ref = torch.zeros(2, 3, patches.shape[-1], dtype=torch.double)
    for gi, name in enumerate(GATE_NAMES):
        phi = phi_gate(name, patches, torch.zeros_like(patches), torch.ones_like(patches))
        ref += torch.einsum("jn,bnp->bjp", pi[:, :, 0, gi], phi)
    assert torch.allclose(layer(x).flatten(2), ref, atol=1e-9)


def test_cols_matches_unfold_order():
    x = torch.randint(0, 17, (2, 3, 7, 7))
    c, _, _ = cols(x, 5, 0)
    assert torch.equal(c, F.unfold(x.double(), 5).long())


@pytest.mark.parametrize("kind", ["counter", "perm", "debruijn", "lfsr"])
def test_closed_equals_bit_true(kind):
    m = rand_lenet(1)
    cfg = export_lenet5(m, 16)
    x = torch.rand(3, 1, 28, 28) * 2 - 1
    x[:, :, :4] = -1                                                           # some background
    m0 = quantize((1 + x[:, 0]) / 2, 16)
    g = torch.Generator().manual_seed(3)
    seqs, s0s = zip(*[make_sequence(kind, 16, 3, g) for _ in cfg["layers"]])
    rc, pc = run_closed(cfg, m0, None if kind != "lfsr" else list(s0s))
    rb, pb = run_bit(cfg, m0, list(seqs))
    for name in rc:
        assert torch.equal(rc[name]["count"], rb[name]["count"]), name
        if "level" in rc[name]:
            assert torch.equal(rc[name]["level"], rb[name]["level"]), name
    assert torch.equal(pc, pb)


def test_thresholds_reproduce_float_neuron():
    m = rand_lenet(2)
    L = 16
    cfg = export_lenet5(m, L)
    for e, bn in zip(cfg["layers"][:4], (m.bn1, m.bn3, m.bn5, m.bn6)):
        c = torch.arange(e["n_in"] * L + 1)
        u = (2 * c.float() / L - e["n_in"]).unsqueeze(1).expand(-1, e["n_out"]).contiguous()
        h = torch.tanh(bn(u[:, :, None, None]))[:, :, 0, 0] if bn.__class__.__name__ == "BatchNorm2d" else torch.tanh(bn(u))
        ref = quantize((1 + h) / 2, L)
        got = neuron_levels(c.unsqueeze(1).expand(-1, e["n_out"]).contiguous(), e["thr"], e["dir"])
        assert torch.equal(got, ref), e["name"]


def test_full_period_c1_equals_analytic_at_quantised_input():
    m = rand_lenet(4)
    L = 16
    m0 = quantize((1 + torch.rand(2, 28, 28) * 2 - 1) / 2, L)
    cfg = export_lenet5(m, L)
    mc, Ho, Wo = cols(m0.unsqueeze(1), 5, 2)
    c = counts_closed(mc, cfg["layers"][0]["gates"], L)
    xq = F.pad((2 * m0.float() / L - 1).unsqueeze(1), (2, 2, 2, 2), value=-1.0)
    u = m.c1(xq).flatten(2)
    assert torch.allclose(2 * c.float() / L - 25, u, atol=1e-4)
