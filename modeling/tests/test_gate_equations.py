import itertools, torch, pytest
from models.correlation_synapse import (GATE_TT, affine_coeffs, phi_gate, phi_xnor, phi_xnor_smooth,
                                        CorrelationXNORFunction, joint_q, SENSITIVE_GATES)

torch.manual_seed(0)
N = 20000
x = torch.rand(N) * 2 - 1
w = torch.rand(N) * 2 - 1
c = torch.rand(N) * 2 - 1


def test_affine_form_matches_enumeration():
    px, py = torch.rand(N), torch.rand(N)
    qmin, qmax = (px + py - 1).clamp(min=0), torch.minimum(px, py)
    q = qmin + torch.rand(N) * (qmax - qmin)
    P = {(1, 1): q, (1, 0): px - q, (0, 1): py - q, (0, 0): 1 - px - py + q}
    for name, (f00, f01, f10, f11) in GATE_TT.items():
        direct = f00 * P[(0, 0)] + f01 * P[(0, 1)] + f10 * P[(1, 0)] + f11 * P[(1, 1)]
        a0, a1, a2, a3 = affine_coeffs(name)
        assert torch.allclose(direct, a0 + a1 * px + a2 * py + a3 * q, atol=1e-6)


def test_six_insensitive_gates():
    assert len(SENSITIVE_GATES) == 10


def test_xnor_limits():
    assert torch.allclose(phi_xnor(x, w, torch.zeros(N)), x * w, atol=1e-6)
    assert torch.allclose(phi_xnor(x, w, torch.ones(N)), 1 - (x - w).abs(), atol=1e-6)
    assert torch.allclose(phi_xnor(x, w, -torch.ones(N)), (x + w).abs() - 1, atol=1e-6)


def test_xnor_range_and_monotone():
    z = phi_xnor(x, w, c)
    assert z.min() >= -1 - 1e-6 and z.max() <= 1 + 1e-6
    assert torch.all(phi_xnor(x, w, (c + 0.05).clamp(max=1)) >= z - 1e-6)


def test_sign_symmetry():
    assert torch.allclose(phi_xnor(x, w, -c), -phi_xnor(x, -w, c), atol=1e-6)


def test_gate_closed_forms():
    one, zero = torch.ones(N), torch.zeros(N)
    assert torch.allclose(phi_gate("AND", x, w, one), torch.minimum(x, w), atol=1e-6)
    assert torch.allclose(phi_gate("OR", x, w, one), torch.maximum(x, w), atol=1e-6)
    assert torch.allclose(phi_gate("AND", x, w, -one), (x + w).clamp(min=0) - 1, atol=1e-6)
    assert torch.allclose(phi_gate("X&~Y", x, w, one), (x - w).clamp(min=0) - 1, atol=1e-6)
    assert torch.allclose(phi_gate("X|~Y", x, w, one), 1 - (w - x).clamp(min=0), atol=1e-6)
    assert torch.allclose(phi_gate("XNOR", x, w, c), phi_xnor(x, w, c), atol=1e-6)
    assert torch.allclose(phi_gate("XOR", x, w, c), -phi_xnor(x, w, c), atol=1e-6)


def test_custom_function_matches_reference_and_gradients():
    xd, wd, th = (t.clone().double().requires_grad_(True) for t in (x, w, torch.atanh(c * 0.99)))
    ref = phi_xnor(xd, wd, torch.tanh(th))
    out = CorrelationXNORFunction.apply(xd, wd, th)
    assert torch.allclose(out, ref, atol=1e-9)
    g = torch.randn(N, dtype=torch.double)
    gr = torch.autograd.grad(ref, (xd, wd, th), g)
    go = torch.autograd.grad(out, (xd, wd, th), g)
    # away from kinks the manual backward must equal autograd of the closed form
    kink = ((xd - wd).abs() < 1e-3) | ((xd + wd).abs() < 1e-3) | (torch.tanh(th).abs() < 1e-3)
    for a, b in zip(gr, go):
        assert torch.allclose(a[~kink], b[~kink], atol=1e-7)


def test_custom_function_broadcast_and_gradcheck():
    xb = torch.rand(3, 1, 5, dtype=torch.double, requires_grad=True) * 1.6 - 0.8
    wb = torch.rand(1, 4, 5, dtype=torch.double, requires_grad=True) * 1.6 - 0.8
    th = (torch.rand(1, 4, 5, dtype=torch.double) * 2 - 1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b, t: CorrelationXNORFunction.apply(a, b, t).sum(), (xb, wb, th), eps=1e-6, atol=1e-4)


def test_smooth_variant_close():
    assert (phi_xnor_smooth(x, w, c, eps=1e-6) - phi_xnor(x, w, c)).abs().max() < 2e-3
