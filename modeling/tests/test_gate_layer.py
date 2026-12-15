import torch
import pytest
from models.gate_layer import GateLinear, GATE_NAMES, STATE_C, GateMLP
from models.correlation_synapse import phi_gate
from stochastic.gate_streams import gate_layer_stochastic, uniforms, source_bits, TT

torch.manual_seed(0)


def brute(layer, x):
    """sum_i sum_{s,g} pi_ijsg * Phi_g(x_i; r = 2pr-1, c = c(state))  -- the definition, term by term."""
    S = len(layer.states)
    pi = layer.probs().view(layer.out_features, layer.in_features, S, 16)
    r = 2 * layer.pr - 1
    X = x.unsqueeze(1).expand(-1, layer.out_features, -1)
    out = torch.zeros(x.shape[0], layer.out_features, dtype=x.dtype)
    for s, st in enumerate(layer.states):
        for g, name in enumerate(GATE_NAMES):
            phi = phi_gate(name, X, torch.full_like(X, r), torch.full_like(X, STATE_C[st]))
            out += (pi[:, :, s, g].unsqueeze(0) * phi).sum(-1)
    return out


@pytest.mark.parametrize("source", ["ind", "shr", "inv", "mix"])
@pytest.mark.parametrize("pr", [0.5, 0.3])
@pytest.mark.parametrize("hard", [False, True])
def test_fast_forward_equals_definition(source, pr, hard):
    layer = GateLinear(7, 5, source, pr).double()
    layer.hard = hard
    x = torch.rand(4, 7, dtype=torch.double) * 2 - 1
    assert torch.allclose(layer(x), brute(layer, x), atol=1e-9)


@pytest.mark.parametrize("source", ["ind", "shr", "mix"])
def test_uniform_logits_give_zero(source):
    layer = GateLinear(9, 4, source, 0.37)
    with torch.no_grad():
        layer.logits.zero_()
    assert layer(torch.rand(3, 9) * 2 - 1).abs().max() < 1e-5


def test_inv_and_shr_libraries_are_the_same_set():
    x = torch.linspace(-1, 1, 101)
    fs = lambda c: {tuple(phi_gate(n, x, torch.zeros_like(x), torch.full_like(x, c)).round(decimals=6).tolist()) for n in GATE_NAMES}
    assert fs(1.0) == fs(-1.0) and len(fs(1.0)) == 15 and len(fs(0.0)) == 9


@pytest.mark.parametrize("source", ["ind", "shr", "inv", "mix"])
def test_factorised_counts_equal_bit_level_gates(source):
    """The factorised APC must be exactly the gate-by-gate bit simulation."""
    layer = GateLinear(6, 3, source, 0.5)
    g, s = layer.hard_choice()
    B, L = 2, 40
    x = torch.rand(B, 6) * 2 - 1
    U, V = uniforms(L, B, "iid"), uniforms(L, B, "iid")
    fast = gate_layer_stochastic(x, g, s, layer.states, L, 0.5, U=U, V=V)
    px = (1 + x) / 2
    X = (U.unsqueeze(-1) < px.unsqueeze(0)).long()                               # (L, B, in)
    count = torch.zeros(B, 3)
    for j in range(3):
        for i in range(6):
            R = source_bits(layer.states[s[j, i]], U, V, 0.5).long()               # (L, B)
            bit = TT[g[j, i]][2 * X[..., i] + R]                                    # (L, B)
            count[:, j] += bit.sum(0)
    assert torch.allclose(fast, 2 * count / L - 6, atol=1e-5)


@pytest.mark.parametrize("source", ["ind", "shr", "mix"])
def test_mode_b_converges_to_analytic(source):
    layer = GateLinear(32, 8, source, 0.5)
    layer.hard = True
    g, s = layer.hard_choice()
    x = torch.rand(16, 32) * 1.8 - 0.9
    est = gate_layer_stochastic(x, g, s, layer.states, 1 << 14, 0.5, "iid", torch.Generator().manual_seed(0))
    assert (est - layer(x)).abs().max() < 0.6            # 32 terms, each with std ~ 1/128


def test_lds_is_near_deterministic_for_shared_source():
    """With the shared source every bit is a function of one U; a full-period value set makes the count a
    Riemann sum, so the error falls like 1/L instead of 1/sqrt(L)."""
    layer = GateLinear(64, 16, "shr", 0.5)
    layer.hard = True
    g, s = layer.hard_choice()
    x = torch.rand(32, 64) * 1.8 - 0.9
    exact = layer(x)
    gen = torch.Generator().manual_seed(1)
    err = lambda rng, L: (gate_layer_stochastic(x, g, s, layer.states, L, 0.5, rng, gen) - exact).abs().mean().item()
    assert err("lds", 1024) < 0.2 * err("iid", 1024)
    assert err("lds", 64) / err("lds", 1024) > 8          # ~16x for a 16x longer stream


def test_gate_mlp_forward_shapes():
    m = GateMLP(hidden=(16,), source="mix")
    assert m(torch.rand(3, 1, 28, 28) * 2 - 1).shape == (3, 10)


@pytest.mark.parametrize("n", [4, 6, 8, 10])
def test_lfsr_is_maximal_and_skips_zero(n):
    from stochastic.gate_streams import lfsr_uniforms, maximal_taps
    L = 1 << n
    a, b = maximal_taps(n)
    assert a != b
    U = lfsr_uniforms(L, 3, 0, torch.Generator().manual_seed(0))
    vals = (U * L).round().long()
    for col in range(3):
        assert set(vals[:, col].tolist()) == set(range(1, L))       # every nonzero state, never 0


def test_real_lfsr_is_near_deterministic_for_shared_source():
    layer = GateLinear(64, 16, "shr", 0.5)
    layer.hard = True
    g, s = layer.hard_choice()
    x = torch.rand(32, 64) * 1.8 - 0.9
    exact = layer(x)
    gen = torch.Generator().manual_seed(2)
    err = lambda rng: (gate_layer_stochastic(x, g, s, layer.states, 1024, 0.5, rng, gen) - exact).abs().mean().item()
    assert err("lfsr") < 0.25 * err("iid")
