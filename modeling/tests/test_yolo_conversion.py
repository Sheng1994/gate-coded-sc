"""YOLOv3-tiny gate conversion (conversion/yolo.py): level grids, rank-3 reconstruction gains, and the exact DAG runner
against the float simulation of the deployed network, on a small darknet net with every YOLOv3-tiny layer type."""
import torch
from conversion.darknet import DarknetNet
from conversion.gate_dictionary import L
from conversion import yolo as cy
from conversion import gate_dictionary as gd, lenet_streams as ls

# conv 3x3 -> maxpool 2/2 -> conv 3x3 -> maxpool 2/1 -> conv 1x1 -> head 1x1 + [yolo]; route to the stride-1 pool,
# upsample, route with the first conv's unpooled output, head 1x1 + [yolo]  (the YOLOv3-tiny pattern at 8x8)
CFG = """[net]
height=8
width=8
channels=3
[convolutional]
batch_normalize=1
filters=4
size=3
stride=1
pad=1
activation=leaky
[maxpool]
size=2
stride=2
[convolutional]
batch_normalize=1
filters=5
size=3
stride=1
pad=1
activation=leaky
[maxpool]
size=2
stride=1
[convolutional]
batch_normalize=1
filters=8
size=1
stride=1
pad=1
activation=leaky
[convolutional]
size=1
stride=1
pad=1
filters=6
activation=linear
[yolo]
mask=0
anchors=10,14
classes=1
num=1
[route]
layers=-4
[upsample]
stride=2
[route]
layers=-1,0
[convolutional]
size=1
stride=1
pad=1
filters=6
activation=linear
[yolo]
mask=0
anchors=10,14
classes=1
num=1
"""


def _random_net(tmp_path, seed=0, tables=None):
    g = torch.Generator().manual_seed(seed)
    (tmp_path / "t.cfg").write_text(CFG)
    net = DarknetNet(str(tmp_path / "t.cfg")).eval()
    with torch.no_grad():
        for m in net.convs:
            m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.4)
            m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.3)
            if m.bn:
                m.scale.copy_(torch.randn(m.scale.shape, generator=g))
                m.mean.copy_(torch.randn(m.mean.shape, generator=g) * 0.2)
                m.var.copy_(torch.rand(m.var.shape, generator=g) + 0.5)
    C = cy.ConvertedYOLO(net)
    for e in net.layers:
        if e["type"] != "conv":
            continue
        n = e["out_ch"]
        if e["act"] == "leaky":                                        # per-channel zero levels: pad tables too
            C.set_range(e["i"], torch.rand(n, generator=g) * 2 + 0.5, torch.randint(0, 4, (n,), generator=g))
        n_in = e["in_ch"] * e["k"] ** 2
        if tables is not None:
            ls.use(tables[e["i"]])                                     # the conv's own random-source table
        C.set_layer(e["i"], torch.randint(0, 16, (n, n_in), generator=g), torch.randn(n, generator=g) * 0.3,
                    torch.randn(n, generator=g))
    gd.reset_table()
    return net, C


def _stream_tables(tmp_path, kind="db_lfsr", seed=3):
    (tmp_path / "t.cfg").write_text(CFG)
    convs = [e["i"] for e in DarknetNet(str(tmp_path / "t.cfg")).layers if e["type"] == "conv"]
    return dict(zip(convs, ls.tables_for(kind, seed, len(convs))[0]))


def test_exact_runner_with_stream_tables(tmp_path):
    """Per-layer tables of independent random sources (conversion/lenet_streams.py): run_fast on the tables equals
    the float model of the deployed net (levels of every leaky conv, both heads' counts), and differs from the
    deployed table's result."""
    tables = _stream_tables(tmp_path)
    net, C = _random_net(tmp_path, tables=tables)
    cfg = C.export_cfg()
    x = torch.rand(3, 3, 8, 8, generator=torch.Generator().manual_seed(2))
    m0 = cy.quantize(x, *C.meta(-1))
    heads, lv = cy.run_fast(cfg, cy.prepare_fast(cfg, "cpu", tables), m0, record=True)
    _, rec = C.forward(x, "all", record={0, 2, 4})
    for i in (0, 2, 4):
        assert torch.equal(lv[i], cy.quantize(rec[i], *C.meta(i))), i
    for c, hi in zip(heads, (5, 10)):
        u = C.forward(x, "all", stop_pre=hi)
        assert torch.equal(c, ((u + net.layers[hi]["in_ch"]) * L / 2).round().long()), hi
    deployed = cy.run_fast(cfg, cy.prepare_fast(cfg, "cpu"), m0)
    assert any(not torch.equal(a, b) for a, b in zip(heads, deployed))


def test_rank3_gains_with_a_stream_table(tmp_path):
    """The reconstruction gains stay exact on another random-source table (basis cm, n11, 1)."""
    net, _ = _random_net(tmp_path)
    e = net.layers[2]
    g = torch.Generator().manual_seed(8)
    lev = torch.randint(0, L + 1, (2, 4, 4, 4), generator=g).float()
    kz = torch.tensor([2., 0., 3., 1.])
    Y = torch.randn(2, 5, 4, 4, generator=g) * 4
    gates = torch.randint(0, 16, (5, 36), generator=g)
    s, t = torch.randn(5, generator=g), torch.randn(5, generator=g)
    v = lambda q: q.view(1, -1, 1, 1)
    try:
        ls.use(ls.tables_for("db_lfsr", 5, 1)[0][0])
        xs = cy.patch_inputs(lev, kz, e["pad"])
        sse = lambda G: ((Y - cy.gate_output(lev, kz, G, e) * v(s) - v(t)) ** 2).sum((0, 2, 3))
        r = Y - cy.gate_output(lev, kz, gates, e, xs) * v(s) - v(t)
        bg, bk = cy.best_moves(*cy.residual_moments(xs, r, e), cy.level_hist(lev, kz, e)[None], gates, s, cj=2)
        base = sse(gates)
        for j, i in [(0, 1), (2, 20), (4, 35), (3, 8)]:
            gains = []
            for k in range(16):
                G = gates.clone()
                G[j, i] = k
                gains.append(float(base[j] - sse(G)[j]))
            assert abs(max(gains) - float(bg[j, i])) < 1e-3 * (1 + abs(max(gains))), (j, i, gains, float(bg[j, i]))
    finally:
        gd.reset_table()


def test_grid_zero_level_and_roundtrip():
    step, kz = torch.tensor([0.1, 0.25, 1.0]), torch.tensor([0., 2., 5.])
    m = torch.arange(L + 1, dtype=torch.float32).view(1, 1, -1, 1).expand(1, 3, L + 1, 1)
    v = cy.dequantize(m, step, kz)
    assert torch.equal(cy.quantize(v, step, kz), m)
    assert torch.equal(v[0, :, :, 0].gather(1, kz.long()[:, None]), torch.zeros(3, 1))      # FP 0 is level kz
    h = torch.randn(1, 2, 64, 64) * torch.tensor([1., 3.]).view(1, 2, 1, 1)
    h = torch.where(h > 0, h, 0.1 * h)                                                      # leaky activations
    hi, err = cy.fit_range(h, 2)
    q = cy.dequantize(cy.quantize(h, hi / (L - 2), torch.full((2,), 2.)), hi / (L - 2), torch.full((2,), 2.))
    assert torch.allclose(((h - q) ** 2).mean((0, 2, 3)), err, rtol=1e-4)


def test_head_affine_recovers_exact_affine():
    """Both fits return (a, b) exactly when the teacher's head value is an affine function of the gate sum."""
    g = torch.Generator().manual_seed(5)
    u = torch.randn(4, 12, 6, 6, generator=g) * 20
    a, b = torch.randn(12, generator=g) * 0.3, torch.randn(12, generator=g) * 3 - 4
    y = a.view(1, -1, 1, 1) * u + b.view(1, -1, 1, 1)
    kinds = cy.head_kinds(12, 1)
    assert kinds.tolist() == [True, True, False, False, True, True] * 2
    A, B = cy.fit_head_affine(u, y, kinds)
    assert torch.allclose(A, a, atol=1e-4) and torch.allclose(B, b, atol=1e-3)


def test_head_affine_stable_on_rare_positives():
    """Objectness-like channels (rare positives, u a noisy copy of the teacher's logit): the cross-entropy fit stays
    finite and lowers the cross-entropy to the teacher's probability below the least-squares start."""
    g = torch.Generator().manual_seed(6)
    y = torch.randn(64, 6, 13, 13, generator=g) * 3 - 9                            # teacher logits, mostly ~0 prob
    y[:, :, 6, 6] += 12                                                             # a few confident cells
    u = (y + torch.randn(y.shape, generator=g) * 4) * 7 + 50                        # noisy gate sums, other units
    prob = torch.ones(6, dtype=torch.bool)
    A, B = cy.fit_head_affine(u, y, prob)
    uc, yc = u.transpose(0, 1).reshape(6, -1), y.transpose(0, 1).reshape(6, -1)
    ce = lambda A, B: (torch.nn.functional.softplus(A[:, None] * uc + B[:, None])
                       - torch.sigmoid(yc) * (A[:, None] * uc + B[:, None])).mean(1)
    mz, my = uc.mean(1), yc.mean(1)
    A0 = ((uc - mz[:, None]) * (yc - my[:, None])).mean(1) / ((uc - mz[:, None]) ** 2).mean(1)
    assert torch.isfinite(A).all() and A.abs().max() < 1 and B.abs().max() < 100
    assert (ce(A, B) <= ce(A0, my - A0 * mz) + 1e-6).all()
    assert (torch.sigmoid(A[:, None] * uc + B[:, None]).max(1).values > 0.5).all()      # confident cells survive


def test_rank3_gains_equal_brute_force(tmp_path):
    """best_moves' gain of every (synapse, gate) is the exact SSE decrease of that single change."""
    net, _ = _random_net(tmp_path)
    e = net.layers[2]                                                  # 3x3 pad 1, 4 -> 5
    g = torch.Generator().manual_seed(1)
    lev = torch.randint(0, L + 1, (2, 4, 4, 4), generator=g).float()
    kz = torch.tensor([0., 1., 3., 8.])
    Y = torch.randn(2, 5, 4, 4, generator=g) * 4
    gates = torch.randint(0, 16, (5, 36), generator=g)
    s, t = torch.randn(5, generator=g), torch.randn(5, generator=g)
    xs = cy.patch_inputs(lev, kz, e["pad"])
    H = cy.level_hist(lev, kz, e)[None]
    sse = lambda G: ((Y - cy.gate_output(lev, kz, G, e) * s.view(1, -1, 1, 1) - t.view(1, -1, 1, 1)) ** 2).sum((0, 2, 3))
    r = Y - cy.gate_output(lev, kz, gates, e, xs) * s.view(1, -1, 1, 1) - t.view(1, -1, 1, 1)
    bg, bk = cy.best_moves(*cy.residual_moments(xs, r, e), H, gates, s, cj=2)
    base = sse(gates)
    for j, i in [(0, 0), (1, 7), (2, 13), (3, 22), (4, 35), (2, 4), (0, 31)]:
        gains = []
        for k in range(16):
            G = gates.clone()
            G[j, i] = k
            gains.append(float(base[j] - sse(G)[j]))
        assert abs(max(gains) - float(bg[j, i])) < 1e-3 * (1 + abs(max(gains))), (j, i, gains, float(bg[j, i]))
        assert abs(gains[int(bk[j, i])] - max(gains)) < 1e-3 * (1 + abs(max(gains)))


def test_weighted_gains_equal_brute_force(tmp_path):
    """With per-position weights W the gains are the exact decrease of the W-weighted SSE, and fit_scale(W) is the
    weighted least-squares optimum."""
    net, _ = _random_net(tmp_path)
    e = net.layers[2]
    g = torch.Generator().manual_seed(7)
    lev = torch.randint(0, L + 1, (2, 4, 4, 4), generator=g).float()
    kz = torch.tensor([2., 0., 5., 1.])
    Y = torch.randn(2, 5, 4, 4, generator=g) * 4
    W = torch.where(torch.randn(2, 5, 4, 4, generator=g) > 0, 1.0, 0.01)
    gates = torch.randint(0, 16, (5, 36), generator=g)
    s, t = torch.randn(5, generator=g), torch.randn(5, generator=g)
    xs = cy.patch_inputs(lev, kz, e["pad"])
    v = lambda q: q.view(1, -1, 1, 1)
    sse = lambda G: (W * (Y - cy.gate_output(lev, kz, G, e) * v(s) - v(t)) ** 2).sum((0, 2, 3))
    r = W * (Y - cy.gate_output(lev, kz, gates, e, xs) * v(s) - v(t))
    bg, bk = cy.best_moves(*cy.residual_moments(xs, r, e), cy.level_hist(lev, kz, e, W), gates, s, cj=2)
    base = sse(gates)
    for j, i in [(0, 3), (1, 17), (4, 35), (3, 9)]:
        gains = []
        for k in range(16):
            G = gates.clone()
            G[j, i] = k
            gains.append(float(base[j] - sse(G)[j]))
        assert abs(max(gains) - float(bg[j, i])) < 1e-3 * (1 + abs(max(gains))), (j, i, gains, float(bg[j, i]))
    Z = cy.gate_output(lev, kz, gates, e)
    s2, t2 = cy.fit_scale(Y, Z, W)
    f = lambda a, b: (W * (Y - Z * v(a) - v(b)) ** 2).sum((0, 2, 3))
    for d in (1e-3, -1e-3):
        assert (f(s2, t2) <= f(s2 + d, t2) + 1e-6).all() and (f(s2, t2) <= f(s2, t2 + d) + 1e-6).all()


def test_exact_runner_equals_float_simulation(tmp_path):
    """Integer thresholds + ternary identity (run_fast) = the float model of the deployed net (forward quant='all'):
    every conv's output levels and both heads' counts, with per-channel pad levels, the stride-1 pool, upsample and
    route."""
    net, C = _random_net(tmp_path)
    cfg = C.export_cfg()
    prep = cy.prepare_fast(cfg, "cpu")
    x = torch.rand(3, 3, 8, 8, generator=torch.Generator().manual_seed(2))
    m0 = cy.quantize(x, *C.meta(-1))
    heads, lv = cy.run_fast(cfg, prep, m0, record=True)
    logits, rec = C.forward(x, "all", record={0, 2, 4})
    for i in (0, 2, 4):
        assert torch.equal(lv[i], cy.quantize(rec[i], *C.meta(i))), i
        u = C.forward(x, "all", stop_pre=i)
        m_in = cy.quantize(C.forward(x, "all", stop_at=i), *C.meta(i - 1))
        assert torch.allclose(u, cy.gate_output(m_in, C.meta(i - 1)[1], C.gates[i], net.layers[i]))
    for c, hi in zip(heads, (5, 10)):
        n_in = net.layers[hi]["in_ch"]
        u = C.forward(x, "all", stop_pre=hi)
        assert torch.equal(c, ((u + n_in) * L / 2).round().long()), hi
    for a, b in zip(cy.head_logits(cfg, heads), logits):
        assert torch.allclose(a, b, atol=1e-4)
    assert [tuple(h.shape) for h in heads] == [(3, 6, 4, 4), (3, 6, 8, 8)]
    assert cfg["layers"][9]["src"] == [8, 0] and torch.equal(cfg["layers"][10]["pad_level"], torch.cat([C.kz[2], C.kz[0]]))
