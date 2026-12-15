import torch
from stochastic.correlation import correlated_pair, layer_streams
from stochastic.boolean_gates import gate_bits, apc
from stochastic.bitstream import estimate_bipolar
from models.correlation_synapse import phi_gate, GATE_TT, phi_xnor

g = torch.Generator().manual_seed(1)


def test_all_16_gates_vs_analytical():
    x = torch.tensor([-0.4, 0.3, 0.8, 0.0, -0.7]).view(-1, 1)
    w = torch.tensor([0.6, 0.3, -0.6, 0.0, -0.5]).view(-1, 1)
    c = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]).view(1, -1)
    X, W = correlated_pair((1 + x) / 2, (1 + w) / 2, c, L=1 << 17, generator=g)
    for name in GATE_TT:
        z = estimate_bipolar(gate_bits(name, X, W))
        assert (z - phi_gate(name, x, w, c)).abs().max() < 1.5e-2, name


def test_dense_layer_streams_vs_analytical():
    torch.manual_seed(0)
    B, n_in, n_out, L = 4, 16, 6, 4096
    x = torch.rand(B, n_in) * 1.6 - 0.8
    w = torch.rand(n_out, n_in) * 1.6 - 0.8
    c = torch.rand(n_out, n_in) * 2 - 1
    X, W = layer_streams(x, w, c, L, generator=g)
    z_bits = gate_bits("XNOR", X.expand_as(W), W)        # (L,B,out,in)
    u_meas = 2 * apc(z_bits, dim=-1).float().mean(0) - n_in   # bipolar sum via APC
    u_th = phi_xnor(x.unsqueeze(1), w.unsqueeze(0), c.unsqueeze(0)).sum(-1)
    assert (u_meas - u_th).abs().max() < 0.35  # n_in=16 terms, each std ~ 1/sqrt(L)


def test_chunked_apc_matches_analytical():
    torch.manual_seed(0)
    from stochastic.correlation import layer_apc_stochastic
    B, n_in, n_out, L = 4, 16, 6, 4096
    x = torch.rand(B, n_in) * 1.6 - 0.8
    w = torch.rand(n_out, n_in) * 1.6 - 0.8
    c = torch.rand(n_out, n_in) * 2 - 1
    u_meas = layer_apc_stochastic(x, w, c, L, chunk=100, generator=g)
    u_th = phi_xnor(x.unsqueeze(1), w.unsqueeze(0), c.unsqueeze(0)).sum(-1)
    assert (u_meas - u_th).abs().max() < 0.35
