import pytest
import torch
from models.gate_conv import FloatLeNet5
from conversion import gate_dictionary as gd
from conversion.lenet import ConvertedLeNet, export_cfg, integer_eval, to_level, level_value
from conversion.weight_mapping import layer_output, fit_output_scale
from conversion.layer_reconstruction import local_search


def test_gate_table_agrees_with_every_implementation():
    count, checks = gd.build_table()
    assert all(v == 0 for v in checks.values())
    assert int(torch.linalg.matrix_rank(gd.phi())) == 3
    assert len(gd.functional_classes(count)) == 15


def rand_fp(seed):
    torch.manual_seed(seed)
    fp = FloatLeNet5()
    with torch.no_grad():
        for bn in (fp.bn1, fp.bn3, fp.bn5, fp.bn6):
            n = bn.num_features
            bn.running_mean.copy_(torch.randn(n))
            bn.running_var.copy_(torch.rand(n) + 0.5)
            bn.weight.copy_(torch.randn(n))
            bn.bias.copy_(torch.randn(n) * 0.3)
    return fp.eval()


@pytest.mark.parametrize("act", [1.0, 0.7])
def test_folded_float_model_equals_exact_and_deploy(act):
    fp = rand_fp(0)
    m = ConvertedLeNet(fp)
    g = torch.Generator().manual_seed(1)
    for li, (n_out, n_in) in enumerate([(6, 25), (16, 150), (120, 400), (84, 120), (10, 84)]):
        gates = torch.randint(0, 16, (n_out, n_in), generator=g)
        s = torch.rand(n_out, generator=g) * 0.3 + 0.05 if li < 4 else torch.tensor([0.2])
        t = torch.randn(n_out, generator=g) if li < 4 else torch.zeros(1)
        if li < 4:
            s[0] = -s[0]                                            # a decreasing neuron too
        m.set_layer(li, s, t, gates)
    m.act_scale = [act] * 4
    x = torch.rand(6, 1, 28, 28) * 2 - 1
    x[:, :, :5] = -1
    cfg = export_cfg(m)
    r = integer_eval(m, cfg, to_level(x)[:, 0], torch.zeros(6, dtype=torch.long), x, deploy=True)
    mm = r["mismatch"]
    assert mm["exact_vs_deploy_values"] == 0 and mm["hardq_vs_exact_levels"] == 0
    assert mm["hardq_vs_exact_out_counts"] == 0 and mm["hardq_vs_exact_predictions"] == 0


def test_layer_output_is_the_gate_module():
    fp = rand_fp(2)
    m = ConvertedLeNet(fp)
    gates = torch.randint(0, 16, (16, 150))
    m.set_layer(1, torch.ones(16), torch.zeros(16), gates)
    lev = torch.randint(0, 17, (3, 6, 14, 14))
    u = m.gate(1)(level_value(lev))                                  # (3, 16, 10, 10)
    from stochastic.exact_inference_cnn import cols
    c, _, _ = cols(lev, 5, 0)
    M = c.permute(0, 2, 1).reshape(-1, 150).to(torch.uint8)
    assert torch.equal(layer_output(M, gates), u.permute(0, 2, 3, 1).reshape(-1, 16))


def test_local_search_never_increases_error():
    g = torch.Generator().manual_seed(3)
    M = torch.randint(0, 17, (500, 40), generator=g).to(torch.uint8)
    true = torch.randint(0, 16, (5, 40), generator=g)
    Y = layer_output(M, true).double() * 0.3 + torch.randn(500, 5, generator=g, dtype=torch.float64) * 0.1
    gates = torch.randint(0, 16, (5, 40), generator=g)
    s, t = fit_output_scale(Y, layer_output(M, gates))
    e0 = ((Y - layer_output(M, gates).double() * s - t) ** 2).sum()
    gates2, s2, t2 = local_search(M, Y, gates, s, t, False, frac=0.2, iters=3, sweeps=20, log=lambda *_: None)
    e1 = ((Y - layer_output(M, gates2).double() * s2 - t2) ** 2).sum()
    assert e1 < 0.5 * e0
