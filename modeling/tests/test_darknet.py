"""FP32 YOLOv3-tiny teacher (conversion/darknet.py) and darknet's COCO validation path (conversion/yolo_eval.py).
Tests needing the darknet / COCO files skip when they are absent."""
import json
import math
import os
import numpy as np
import pytest
import torch
from conversion.darknet import DarknetNet, YOLOV3_TINY_WEIGHTS_MASKS, load_darknet, load_weights, maxpool, parse_cfg
from conversion.yolo_eval import (COCO_IDS, coco_image_id, decode, letterbox_image, letterbox_size, resize_image)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "data/darknet/yolov3-tiny.cfg")
WEIGHTS = os.path.join(ROOT, "data/darknet/yolov3-tiny.weights")
ANN = os.path.join(ROOT, "data/coco/annotations/instances_val2017.json")
need = lambda *p: pytest.mark.skipif(not all(os.path.exists(q) for q in p), reason="data files absent")
ANCHORS = [(10, 14), (23, 27), (37, 58), (81, 82), (135, 169), (344, 319)]
YOLO = [dict(mask=[3, 4, 5], anchors=ANCHORS[3:], classes=80, hw=(13, 13)),
        dict(mask=[0, 1, 2], anchors=ANCHORS[:3], classes=80, hw=(26, 26))]
sig = lambda v: 1 / (1 + math.exp(-v))


@need(CFG, WEIGHTS)
def test_weights_consumed_and_shapes(tmp_path):
    net = load_darknet(CFG, WEIGHTS)
    assert (net.header["major"], net.header["minor"], net.header["revision"]) == (0, 2, 0)
    convs = net.conv_layers()
    assert len(convs) == 13 and sum(e["bn"] for e in convs) == 11
    assert [(e["i"], e["out_ch"], e["act"]) for e in convs if not e["bn"]] == [(15, 255, "linear"), (22, 255, "linear")]
    n_float = sum(q.numel() for q in net.parameters()) + sum(b.numel() for b in net.buffers())
    assert 20 + 4 * n_float == os.path.getsize(WEIGHTS)
    assert net.layers[11]["type"] == "maxpool" and net.layers[11]["in_hw"] == net.layers[11]["out_hw"] == (13, 13)
    assert net.layers[17]["src"] == [13] and net.layers[20]["src"] == [19, 8] and net.layers[20]["out_ch"] == 384
    assert [y["layer"] for y in net.yolo] == [16, 23] and net.yolo[0]["anchors"] == [(81., 82.), (135., 169.), (344., 319.)]
    x = torch.rand(1, 3, 416, 416)
    with torch.no_grad():
        heads, rec = net(x, record=True)
        inp, _ = net(x, stop_at=21)
    assert [tuple(t.shape) for t in heads] == [(1, 255, 13, 13), (1, 255, 26, 26)]
    assert sorted(rec) == [e["i"] for e in convs] and torch.equal(rec[15]["out"], heads[0])
    assert torch.equal(rec[22]["out"], heads[1]) and tuple(inp.shape) == (1, 384, 26, 26)
    m = net.layers[0]["mod"]
    A, B = m.fold()
    assert torch.allclose(A.view(1, -1, 1, 1) * rec[0]["pre"] + B.view(1, -1, 1, 1), m.z(rec[0]["pre"]), atol=1e-4)
    raw = open(WEIGHTS, "rb").read()
    for bad in (raw[:-4], raw + b"\0" * 4):
        (tmp_path / "w").write_bytes(bad)
        with pytest.raises(AssertionError):
            load_weights(str(tmp_path / "w"), DarknetNet(CFG).layers)


@need(CFG)
def test_mask_override():
    """yolov3-tiny.weights were trained with the 26x26 head on mask 1,2,3; the cfg says 0,1,2."""
    assert [y["mask"] for y in DarknetNet(CFG).yolo] == [[3, 4, 5], [0, 1, 2]]
    tiny = DarknetNet(CFG, masks=YOLOV3_TINY_WEIGHTS_MASKS)
    assert [y["mask"] for y in tiny.yolo] == [[3, 4, 5], [1, 2, 3]]
    assert tiny.yolo[1]["anchors"] == tiny.layers[23]["anchors"] == [(23., 27.), (37., 58.), (81., 82.)]


@need(CFG, WEIGHTS)
def test_load_darknet_defaults_to_released_masks():
    assert [y["mask"] for y in load_darknet(CFG, WEIGHTS).yolo] == [[3, 4, 5], [1, 2, 3]]
    assert [y["mask"] for y in load_darknet(CFG, WEIGHTS, masks="cfg").yolo] == [[3, 4, 5], [0, 1, 2]]


def _maxpool_loop(x, size, stride, pad):
    """maxpool_layer.c forward_maxpool_layer, literally (w_offset = -l.pad/2 in C integer division)."""
    B, C, H, W = x.shape
    oh, ow = (H + pad - size) // stride + 1, (W + pad - size) // stride + 1
    off = int(-pad / 2)
    out = torch.empty(B, C, oh, ow)
    for b in range(B):
        for k in range(C):
            for i in range(oh):
                for j in range(ow):
                    m = -3.4e38
                    for n in range(size):
                        for mm in range(size):
                            ch, cw = off + i * stride + n, off + j * stride + mm
                            val = x[b, k, ch, cw].item() if 0 <= ch < H and 0 <= cw < W else -3.4e38
                            m = val if val > m else m
                    out[b, k, i, j] = m
    return out


@pytest.mark.parametrize("hw,size,stride,pad", [((13, 13), 2, 1, 1), ((8, 8), 2, 2, 1), ((7, 9), 2, 2, 1),
                                                ((9, 9), 3, 2, 2), ((6, 7), 3, 1, 2), ((5, 5), 3, 3, 3)])
def test_maxpool_matches_darknet(hw, size, stride, pad):
    x = torch.randn(1, 2, *hw, generator=torch.Generator().manual_seed(0))
    y = maxpool(x, size, stride, pad)
    assert torch.equal(y, _maxpool_loop(x, size, stride, pad))
    if hw == (13, 13):
        assert y.shape[-2:] == (13, 13)
        assert torch.equal(y[..., :12, :12], torch.max(torch.max(x[..., :12, :12], x[..., 1:, :12]),
                                                        torch.max(x[..., :12, 1:], x[..., 1:, 1:])))
        assert torch.equal(y[..., 12, 12], x[..., 12, 12])


def _resize_loop(im, w, h):
    """image.c resize_image, literally, with float32 scalars."""
    f = np.float32
    C, H, W = im.shape
    part, out = np.zeros((C, H, w), f), np.zeros((C, h, w), f)
    ws, hs = f(W - 1) / f(w - 1), f(H - 1) / f(h - 1)
    for k in range(C):
        for r in range(H):
            for c in range(w):
                if c == w - 1 or W == 1:
                    val = im[k, r, W - 1]
                else:
                    sx = f(c) * ws
                    ix = int(sx)
                    dx = sx - f(ix)
                    val = (f(1) - dx) * im[k, r, ix] + dx * im[k, r, ix + 1]
                part[k, r, c] = val
    for k in range(C):
        for r in range(h):
            sy = f(r) * hs
            iy = int(sy)
            dy = sy - f(iy)
            for c in range(w):
                out[k, r, c] = (f(1) - dy) * part[k, iy, c]
            if r == h - 1 or H == 1:
                continue
            for c in range(w):
                out[k, r, c] += dy * part[k, iy + 1, c]
    return out


def test_resize_and_letterbox_match_darknet():
    rng = np.random.default_rng(0)
    im = rng.random((3, 7, 9), dtype=np.float32)
    for w, h in [(5, 4), (13, 11), (9, 7), (2, 12)]:
        assert np.array_equal(resize_image(im, w, h), _resize_loop(im, w, h)), (w, h)
    # darknet's last-row rule: when (h - 1) fl((H - 1) / (h - 1)) rounds below H - 1 the last row is ~0
    H, h = next((H, h) for H in range(20, 400) for h in range(2, 60)
                if np.float32(h - 1) * (np.float32(H - 1) / np.float32(h - 1)) < H - 1)
    im = rng.random((1, H, 3), dtype=np.float32) + 0.5
    r = resize_image(im, 3, h)
    assert np.array_equal(r, _resize_loop(im, 3, h)) and r[0, -1].max() < 1e-3 < r[0, -2].min()
    assert letterbox_size(640, 480, 416, 416) == (416, 312) and letterbox_size(480, 640, 416, 416) == (312, 416)
    assert letterbox_size(640, 427, 416, 416) == (416, 277)
    lb = letterbox_image(np.zeros((3, 480, 640), np.float32), 416, 416)
    assert (lb[:, :52] == .5).all() and (lb[:, 364:] == .5).all() and (lb[:, 52:364] == 0).all()


def _heads(W=13):
    return [torch.full((1, 255, 13, 13), -20.), torch.full((1, 255, 26, 26), -20.)]


def _set(heads, hi, n, row, col, t):
    for e, v in t.items():
        heads[hi][0, n * 85 + e, row, col] = v


def test_decode_nms_hand_made():
    """640x480 image -> letterbox 416x312 at y offset 52.  A: head 13x13, anchor 81x82 at cell (6, 6), centered,
    class 0.  B: the same box from anchor 135x169 (tw = ln 81/135, th = ln 82/169), lower objectness, classes 0 and 2:
    suppressed in class 0 by A (IoU 1), kept in class 2.  C: head 26x26, anchor 37x58 at cell (3, 0), clamped at the
    top-left corner.  D: objectness below .005.  E: obj .8 but obj * cls < .005.  Expected: A, B (class 2), C."""
    H = _heads()
    _set(H, 0, 0, 6, 6, {0: 0., 1: 0., 2: 0., 3: 0., 4: 2., 5: 3.})
    _set(H, 0, 1, 6, 6, {0: 0., 1: 0., 2: math.log(81 / 135), 3: math.log(82 / 169), 4: 1., 5: 3., 7: 0.})
    _set(H, 1, 2, 3, 0, {0: -3., 1: 0., 2: 0., 3: 0., 4: 0., 84: 0.})
    _set(H, 0, 2, 0, 12, {4: -5.3, 5: 20.})
    _set(H, 1, 0, 20, 20, {4: math.log(4), 5: math.log(.006 / .994)})
    dets = decode(H, [[139, 640, 480]], YOLO)
    got = sorted((d["category_id"], d["score"], *d["bbox"]) for d in dets)
    a_w, a_h = 81 / 416 * 640, 82 / 312 * 480
    xc = sig(-3) / 26 * 640
    exp = sorted([(1, sig(2) * sig(3), 320 - a_w / 2, 240 - a_h / 2, a_w, a_h),
                  (3, sig(1) * .5, 320 - a_w / 2, 240 - a_h / 2, a_w, a_h),
                  (90, .25, 0., 0., xc + 37 / 416 * 640 / 2, ((3.5 / 26 - .125) / .75) * 480 + 58 / 312 * 480 / 2)])
    assert len(got) == 3 and all(g[0] == e[0] for g, e in zip(got, exp))
    assert np.allclose(np.array(got)[:, 1:], np.array(exp)[:, 1:], atol=2e-4), (got, exp)
    assert all(d["image_id"] == 139 for d in dets)
    s = sorted((d["category_id"], *d["bbox"]) for d in decode(H, [[139, 640, 480]], YOLO, letterbox=False))
    assert np.allclose(s[0][1:], [320 - a_w / 2, 240 - 82 / 416 * 480 / 2, a_w, 82 / 416 * 480], atol=2e-4)
    assert len(decode(H, [[139, 640, 480]], YOLO, nms=0)) == 4                   # without NMS B keeps class 0 too


def _reference(heads, meta, yolo, thresh=.005, nms=.45, net=416):
    """get_yolo_detections + correct_yolo_boxes + do_nms_sort + print_cocos in plain float64 loops."""
    out = []
    for b, (iid, w, h) in enumerate(meta):
        boxes = []
        for t, y in zip(heads, yolo):
            A, C, Hc, Wc = len(y["mask"]), y["classes"], t.shape[2], t.shape[3]
            for i in range(Hc * Wc):
                row, col = divmod(i, Wc)
                for n in range(A):
                    v = lambda e: float(t[b, n * (5 + C) + e, row, col])
                    obj = sig(v(4))
                    if obj <= thresh:
                        continue
                    p = [obj * sig(v(5 + j)) for j in range(C)]
                    boxes.append([(col + sig(v(0))) / Wc, (row + sig(v(1))) / Hc,
                                  math.exp(v(2)) * y["anchors"][n][0] / net, math.exp(v(3)) * y["anchors"][n][1] / net,
                                  [q if q > thresh else 0 for q in p]])
        nw, nh = letterbox_size(w, h, net, net)
        for q in boxes:
            q[0] = (q[0] - (net - nw) / 2 / net) / (nw / net) * w
            q[1] = (q[1] - (net - nh) / 2 / net) / (nh / net) * h
            q[2], q[3] = q[2] * net / nw * w, q[3] * net / nh * h
        iou = lambda a, c: max(0, min(a[0] + a[2] / 2, c[0] + c[2] / 2) - max(a[0] - a[2] / 2, c[0] - c[2] / 2)) * \
            max(0, min(a[1] + a[3] / 2, c[1] + c[3] / 2) - max(a[1] - a[3] / 2, c[1] - c[3] / 2))
        for k in range(yolo[0]["classes"]):
            order = sorted(boxes, key=lambda q: -q[4][k])
            for i, a in enumerate(order):
                if a[4][k] == 0:
                    continue
                for c in order[i + 1:]:
                    I = iou(a, c)
                    if I / (a[2] * a[3] + c[2] * c[3] - I) > nms:
                        c[4][k] = 0
        for q in boxes:
            x0, x1 = max(q[0] - q[2] / 2, 0), min(q[0] + q[2] / 2, w)
            y0, y1 = max(q[1] - q[3] / 2, 0), min(q[1] + q[3] / 2, h)
            out += [(iid, COCO_IDS[j], x0, y0, x1 - x0, y1 - y0, p) for j, p in enumerate(q[4]) if p]
    return sorted(out)


def test_decode_matches_reference_loops():
    g = torch.Generator().manual_seed(3)
    yolo = [dict(mask=[3, 4, 5], anchors=ANCHORS[3:], classes=3, hw=(5, 5)),
            dict(mask=[0, 1, 2], anchors=ANCHORS[:3], classes=3, hw=(10, 10))]
    heads = [torch.randn(2, 24, 5, 5, generator=g) * 1.5, torch.randn(2, 24, 10, 10, generator=g) * 1.5]
    for t in heads:
        t.view(2, 3, 8, *t.shape[2:])[:, :, 4] -= 2.0
    meta = [[1, 640, 427], [2, 375, 500]]
    got = sorted((d["image_id"], d["category_id"], *d["bbox"], d["score"]) for d in decode(heads, meta, yolo))
    ref = _reference(heads, meta, yolo)
    assert len(got) == len(ref) > 50
    assert all(g[:2] == r[:2] for g, r in zip(got, ref))
    assert np.abs(np.array(got)[:, 2:] - np.array(ref)[:, 2:]).max() < 2e-4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_decode_of_mps_heads_equals_cpu():
    g = torch.Generator().manual_seed(4)
    heads = [torch.randn(2, 255, 13, 13, generator=g) * 3, torch.randn(2, 255, 26, 26, generator=g) * 3]
    meta = [[1, 640, 480], [2, 480, 640]]
    assert decode([t.to("mps") for t in heads], meta, YOLO) == decode(heads, meta, YOLO)


def test_image_id_rule():
    assert coco_image_id("/data/coco/val2017/000000000139.jpg") == 139
    assert coco_image_id("COCO_val2014_000000000042.jpg") == 42


def test_decode_rejects_swapped_heads():
    h13, h26 = _heads()
    with pytest.raises(AssertionError):
        decode([h26, h13], [[1, 640, 480]], YOLO)


def test_cfg_first_duplicate_key_and_route_geometry(tmp_path):
    """option_find returns the first of repeated keys; a route takes its sources' size, not its predecessor's."""
    (tmp_path / "t.cfg").write_text("[net]\nheight=8\nwidth=8\nchannels=3\n[convolutional]\nfilters=4\nsize=3\n"
                                    "stride=1\npad=1\nfilters=8\nactivation=leaky\n[maxpool]\nsize=2\nstride=2\n"
                                    "[route]\nlayers=-2\n")
    assert parse_cfg(str(tmp_path / "t.cfg"))[1]["filters"] == "4"
    net = DarknetNet(str(tmp_path / "t.cfg"))
    assert net.layers[0]["out_ch"] == 4 and net.layers[1]["out_hw"] == (4, 4)
    assert net.layers[2]["in_hw"] == net.layers[2]["out_hw"] == (8, 8) and net.layers[2]["out_ch"] == 4


@need(ANN)
def test_category_mapping_is_sorted_coco_ids():
    cats = json.load(open(ANN))["categories"]
    assert len(COCO_IDS) == 80 and list(COCO_IDS) == sorted(c["id"] for c in cats)
