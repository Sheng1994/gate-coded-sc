"""Other random-source arrangements (conversion/lenet_streams.py): per-layer tables, and the float, integer and
clock-by-clock models of a network that uses them.  Every test restores the deployed gate table."""
import pytest
import torch
from conversion import gate_dictionary as gd, lenet_streams as ls
from conversion.lenet import ConvertedLeNet, export_cfg, to_level
from conversion.weight_mapping import layer_output
from tests.test_conversion import rand_fp


def test_correlated_sources_give_the_deployed_table():
    count, tb = ls.stream_table(*ls.layer_sources("correlated")[0])
    assert torch.equal(count, gd.table_closed())
    assert torch.equal(tb["cm"], torch.arange(17).double())
    assert torch.equal(tb["n11"], torch.arange(17).clamp(max=8).double())
    M = torch.randint(0, 17, (300, 40), generator=torch.Generator().manual_seed(0)).to(torch.uint8)
    gates = torch.randint(0, 16, (7, 40), generator=torch.Generator().manual_seed(1))
    ref = layer_output(M, gates)
    try:
        ls.use(tb)
        assert torch.equal(gd.phi(), 2 * count.double() / 16 - 1)
        assert torch.equal(layer_output(M, gates), ref)
    finally:
        gd.reset_table()
    assert torch.equal(layer_output(M, gates), ref)


@pytest.mark.parametrize("kind,seed", [("db_lfsr", 0), ("db_lfsr", 3), ("lfsr_lfsr", 1)])
def test_independent_tables_and_layer_output(kind, seed):
    tables, src = ls.tables_for(kind, seed)
    for (A, R), tb in zip(src, tables):
        assert torch.equal(ls.table_counts(tb).round().long(), ls.stream_table(A, R)[0])
    assert any(not torch.equal(tb["n11"], torch.arange(17).clamp(max=8).double()) for tb in tables)
    tb = tables[1]
    count = ls.table_counts(tb)
    M = torch.randint(0, 17, (200, 30), generator=torch.Generator().manual_seed(2)).to(torch.uint8)
    gates = torch.randint(0, 16, (5, 30), generator=torch.Generator().manual_seed(3))
    direct = (2 * count[gates[None], M.long()[:, None, :]] / 16 - 1).sum(-1)              # (200, 5)
    try:
        ls.use(tb)
        assert torch.allclose(layer_output(M, gates).double(), direct, atol=1e-5)
    finally:
        gd.reset_table()


def _random_converted(model_cls, fp, **kw):
    g = torch.Generator().manual_seed(1)
    m = model_cls(fp, **kw)
    for li, (n_out, n_in) in enumerate([(6, 25), (16, 150), (120, 400), (84, 120), (10, 84)]):
        gates = torch.randint(0, 16, (n_out, n_in), generator=g)
        s = torch.rand(n_out, generator=g) * 0.3 + 0.05 if li < 4 else torch.tensor([0.2])
        t = torch.randn(n_out, generator=g) if li < 4 else torch.zeros(1)
        if li < 4:
            s[0] = -s[0]                                            # a decreasing neuron too
        m.set_layer(li, s, t, gates)
    return m


@pytest.mark.parametrize("kind,seed", [("correlated", 0), ("db_lfsr", 2), ("lfsr_lfsr", 4)])
def test_table_float_equals_integer_and_clock_by_clock(kind, seed):
    tables, src = ls.tables_for(kind, seed)
    m = _random_converted(ls.TableLeNet, rand_fp(0), tables=tables)
    x = torch.rand(6, 1, 28, 28) * 2 - 1
    x[:, :, :5] = -1
    cfg = export_cfg(m)
    r = ls.integer_eval_table(m, cfg, to_level(x)[:, 0], torch.zeros(6, dtype=torch.long), x, tables, src, deploy_n=6)
    mm = r["mismatch"]
    assert mm["values_compared"] > 0 and mm["exact_vs_deploy_values"] == 0
    assert mm["hardq_vs_exact_levels"] == 0 and mm["hardq_vs_exact_out_counts"] == 0
    assert mm["hardq_vs_exact_predictions"] == 0


def test_correlated_table_model_equals_the_gate_modules():
    fp = rand_fp(0)
    a = _random_converted(ConvertedLeNet, fp)
    b = _random_converted(ls.TableLeNet, fp, tables=ls.tables_for("correlated")[0])
    x = torch.rand(8, 1, 28, 28) * 2 - 1
    _, ra = a(x, quant="all", record=True)
    _, rb = b(x, quant="all", record=True)
    for k in ("C3", "C5", "F6", "OUT"):
        assert torch.equal(ra[k], rb[k]), k
    assert torch.allclose(ra["OUT_u"], rb["OUT_u"], atol=1e-5)


def _synthetic_vgg_cfg(g):
    """vgg.export_cfg's layer format: 3x3 pad-1 conv 3->8 on 8x8, conv 8->8 + 2x2 pool, readout 8*4*4 -> 10.
    Thresholds as fold_thresholds emits them: ascending for an increasing neuron, descending for a decreasing one
    (neuron_levels relies on that order)."""
    layers = []
    for name, cin, out, pool in (("conv0", 3, 8, 0), ("conv1", 8, 8, 2)):
        n_in = cin * 9
        d = torch.where(torch.rand(out, generator=g) < 0.3, -1, 1)
        thr = torch.sort(torch.randint(0, n_in * 16 + 1, (out, 16), generator=g), 1).values
        thr = torch.where(d[:, None] < 0, thr.flip(1), thr)
        layers.append({"name": name, "gates": torch.randint(0, 16, (out, n_in), generator=g), "n_in": n_in,
                       "n_out": out, "conv": True, "k": 3, "in_ch": cin, "pad": 1, "pool": pool, "thr": thr, "dir": d})
    layers.append({"name": "OUT", "gates": torch.randint(0, 16, (10, 128), generator=g), "n_in": 128, "n_out": 10,
                   "conv": False, "k": None, "in_ch": 128, "pad": 0, "pool": 0})
    return {"L": 16, "layers": layers}


@pytest.mark.parametrize("kind,seed", [("correlated", 0), ("db_lfsr", 1), ("lfsr_lfsr", 2)])
def test_vgg_fast_runner_with_tables(kind, seed):
    """vgg.run_fast on per-layer tables = the table integer model = the two-stream clock-by-clock hardware."""
    from conversion.vgg import prepare_fast, run_fast
    g = torch.Generator().manual_seed(seed)
    cfg = _synthetic_vgg_cfg(g)
    tables, src = ls.tables_for(kind, seed, n_layers=3)
    m0 = torch.randint(0, 17, (4, 3, 8, 8), generator=g)
    cnt, lv = run_fast(prepare_fast(cfg, "cpu", tables), m0, record=True)
    rc, _ = ls.run_table(cfg, m0, tables)
    rb, _ = ls.run_bit_two(cfg, m0, src, bchunk=2)
    assert torch.equal(cnt, rc["OUT"]["count"]) and torch.equal(cnt, rb["OUT"]["count"])
    assert torch.equal(lv[0].long(), rc["conv0"]["level"]) and torch.equal(lv[1].long(), rc["conv1"]["pooled"])
    if kind == "correlated":                                  # the deployed ternary identity, unchanged
        assert torch.equal(run_fast(prepare_fast(cfg, "cpu"), m0)[0], cnt)


def test_vgg_gate_output_follows_the_table():
    import torch.nn.functional as F
    from conversion.vgg import gate_output
    g = torch.Generator().manual_seed(4)
    lev = torch.randint(0, 17, (2, 5, 6, 6), generator=g)
    gates = torch.randint(0, 16, (7, 45), generator=g)
    ab, k = gd.abc().float()[gates], (7, 5, 3, 3)
    x = F.pad(2 * lev.float() / 16 - 1, (1, 1, 1, 1), value=-1.0)
    old = (F.conv2d(x.clamp(max=0), ab[..., 0].reshape(k)) + F.conv2d(x.clamp(min=0), ab[..., 1].reshape(k))
           + ab[..., 2].sum(1).view(1, -1, 1, 1))
    assert torch.equal(gate_output(lev, gates, True, 5), old)                 # deployed table: bit for bit as before
    tb = ls.tables_for("db_lfsr", 5, n_layers=1)[0][0]
    count = ls.table_counts(tb)
    try:
        ls.use(tb)
        u = gate_output(lev, gates, True, 5)
    finally:
        gd.reset_table()
    P = F.pad(lev, (1, 1, 1, 1), value=0).unfold(2, 3, 1).unfold(3, 3, 1)             # (2, 5, 6, 6, 3, 3)
    P = P.permute(0, 2, 3, 1, 4, 5).reshape(2, 6, 6, 45)                               # (c, ky, kx) order
    direct = (2 * count[gates[None, None, None], P[:, :, :, None, :]] / 16 - 1).sum(-1)
    assert torch.allclose(u.permute(0, 2, 3, 1).double(), direct, atol=1e-4)


@pytest.mark.parametrize("n", [2, 4, 8, 32])
def test_set_levels_gives_the_shared_source_table_of_that_length(n):
    A = gd.debruijn_states(n)
    assert sorted(A.tolist()) == list(range(n))
    assert torch.equal((A[:-1] << 1) & (n - 1), A[1:] & (n - 2))             # a shift register: one new bit per clock
    try:
        gd.set_levels(n)
        count, tb = ls.stream_table(A.long(), (A < n // 2).long())
        assert torch.equal(gd.table_closed(), count)
        assert torch.equal(tb["n11"], torch.arange(n + 1).clamp(max=n // 2).double())
        assert torch.allclose(gd.basis() @ gd.abc().t(), gd.phi().t(), atol=1e-12)
    finally:
        gd.set_levels(16)
    assert torch.equal(gd.table_closed(), ls.stream_table(*ls.layer_sources("correlated")[0])[0])


@pytest.mark.parametrize("Ls", [[16, 16, 16, 16, 16], [16, 8, 8, 16, 16], [32, 4, 8, 2, 16], [8, 8, 8, 8, 8]])
def test_mixed_stream_lengths_float_equals_integer_and_clock_by_clock(Ls):
    """Layer li counts over Ls[li] clocks on its own de Bruijn register and has Ls[li + 1] thresholds."""
    tables, src = ls.correlated_tables(Ls)
    m = _random_converted(ConvertedLeNet, rand_fp(0))
    m.Ls = list(Ls)
    x = torch.rand(6, 1, 28, 28) * 2 - 1
    x[:, :, :5] = -1
    cfg = export_cfg(m)
    assert [e["thr"].shape[1] for e in cfg["layers"][:4]] == Ls[1:]
    r = ls.integer_eval_table(m, cfg, to_level(x, n=Ls[0])[:, 0], torch.zeros(6, dtype=torch.long), x, tables, src,
                              deploy_n=6)
    mm = r["mismatch"]
    assert mm["values_compared"] > 0 and mm["exact_vs_deploy_values"] == 0
    assert mm["hardq_vs_exact_levels"] == 0 and mm["hardq_vs_exact_out_counts"] == 0
    assert mm["hardq_vs_exact_predictions"] == 0


def test_ideal_table_is_five_level_linear():
    count, _ = ls.ideal_table()
    phi = 2 * count / 16 - 1
    x = 2 * torch.arange(17).double() / 16 - 1
    slope = (phi[:, -1] - phi[:, 0]) / 2
    assert torch.allclose(phi, phi[:, 8:9] + slope[:, None] * x[None], atol=1e-12)
    assert set(slope.tolist()) == {-1.0, -0.5, 0.0, 0.5, 1.0}
    assert len({tuple(r.tolist()) for r in phi}) == 9
