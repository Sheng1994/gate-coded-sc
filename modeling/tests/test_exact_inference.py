import pytest
import torch
from models.gate_layer import GateMLP
from stochastic.gate_streams import gate_mlp_stochastic
from stochastic.exact_inference import (export_config, quantize, run, make_sequence, lfsr_states, grid,
                                        closed_form_layer, neuron_levels)


def small_net(seed=0):
    torch.manual_seed(seed)
    m = GateMLP(in_dim=20, hidden=(12,), n_classes=5, source="shr")
    bn = m.net[1].norm
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(12) * 3)
        bn.running_var.copy_(torch.rand(12) * 4 + 0.5)
        bn.weight.copy_(torch.randn(12))              # some negative: exercises decreasing neurons
        bn.bias.copy_(torch.randn(12) * 0.5)
    m.eval(); m.set_hard(True)
    return m


@pytest.mark.parametrize("n", [4, 5, 6, 8])
def test_debruijn_has_period_exactly_L(n):
    L = 1 << n
    s = lfsr_states(L, torch.tensor([0, 3, L - 1]), debruijn=True)
    for col in range(3):
        assert sorted(s[:, col].tolist()) == list(range(L))


@pytest.mark.parametrize("L", [16, 32])
def test_thresholds_reproduce_float_neuron_for_every_count(L):
    m = small_net()
    cfg = export_config(m, L)
    e = cfg["layers"][0]
    c = torch.arange(20 * L + 1)
    ref = quantize((1 + m.net[1]((2 * c.float() / L - 20).unsqueeze(1).expand(-1, 12).contiguous())) / 2, L)
    assert torch.equal(neuron_levels(c.unsqueeze(1).expand(-1, 12).contiguous(), e["thr"], e["dir"]), ref)
    assert (e["dir"] < 0).any() and (e["dir"] > 0).any()


@pytest.mark.parametrize("L", [16, 32])
@pytest.mark.parametrize("kind", ["counter", "perm", "debruijn", "lfsr"])
def test_three_implementations_agree_exactly(L, kind):
    m = small_net(1)
    cfg = export_config(m, L)
    x = torch.rand(40, 20) * 2 - 1
    m0 = quantize((1 + x) / 2, L)
    g = torch.Generator().manual_seed(5)
    seqs, s0s = zip(*[make_sequence(kind, L, 40, g) for _ in cfg["layers"]])
    closed = run(cfg, m0, "closed", s0s=None if kind != "lfsr" else list(s0s))
    fact = run(cfg, m0, "factorized", seqs=list(seqs))
    bit = run(cfg, m0, "bit", seqs=list(seqs))
    for a, b, c in zip(closed[0], fact[0], bit[0]):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert torch.equal(closed[2], bit[2])


def test_every_full_period_sequence_gives_identical_counts():
    m = small_net(2)
    cfg = export_config(m, 32)
    m0 = quantize((1 + torch.rand(30, 20) * 2 - 1) / 2, 32)
    g = torch.Generator().manual_seed(0)
    outs = [run(cfg, m0, "bit", seqs=[make_sequence(k, 32, 30, g)[0] for _ in cfg["layers"]])[0]
            for k in ["counter", "perm", "debruijn"]]
    for o in outs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(outs[0], o))


def test_full_period_equals_analytic_model_at_quantised_inputs():
    m = small_net(3)
    L = 64
    m0 = quantize((1 + torch.rand(25, 20) * 2 - 1) / 2, L)
    c = closed_form_layer(m0, m.gate_layers()[0].hard_choice()[0].long(), L)
    u_analytic = m.gate_layers()[0](2 * m0.float() / L - 1)
    assert torch.allclose(2 * c.float() / L - 20, u_analytic, atol=1e-4)


def test_integer_pipeline_reproduces_float_lds_simulator():
    m = small_net(4)
    L = 32
    x = torch.rand(60, 20) * 2 - 1
    pred_int = run(export_config(m, L), quantize((1 + x) / 2, L), "closed")[2]
    pred_lds = gate_mlp_stochastic(m, x, L, "lds", torch.Generator().manual_seed(0)).argmax(1)
    assert torch.equal(pred_int, pred_lds)
