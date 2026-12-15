import torch
from stochastic.correlation import correlated_pair
from stochastic.bitstream import joint_prob, scc
from models.correlation_synapse import joint_q

g = torch.Generator().manual_seed(0)


def test_generator_hits_target_q():
    px = torch.tensor([0.3, 0.65, 0.9, 0.5, 0.15]).view(-1, 1)
    py = torch.tensor([0.8, 0.65, 0.2, 0.5, 0.25]).view(-1, 1)
    c = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]).view(1, -1)
    X, Y = correlated_pair(px, py, c, L=1 << 17, generator=g)
    q_meas = joint_prob(X, Y)
    q_tgt = joint_q(px, py, c)
    assert (q_meas - q_tgt).abs().max() < 6e-3
    assert torch.allclose(X.float().mean(0), px.expand_as(q_tgt), atol=6e-3)
    assert torch.allclose(Y.float().mean(0), py.expand_as(q_tgt), atol=6e-3)


def test_measured_scc_matches_c():
    px, py = torch.full((7,), 0.4), torch.full((7,), 0.7)
    c = torch.linspace(-1, 1, 7)
    X, Y = correlated_pair(px, py, c, L=1 << 17, generator=g)
    assert (scc(X, Y) - c).abs().max() < 0.05
