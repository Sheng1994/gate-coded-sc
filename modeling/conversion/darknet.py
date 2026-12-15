r"""
Darknet cfg + .weights -> PyTorch, reproducing pjreddie/darknet's forward pass (the code yolov3-tiny.weights was trained
and published with).  FP32 teacher for the YOLOv3-tiny conversion.  Section semantics and the darknet source fixing them:

* [convolutional]  y = W * x with zero padding size/2 when pad=1 (parser.c parse_convolutional, im2col_cpu), no groups.
  batch_normalize=1: no conv bias, z = scale (y - mean) / (sqrt(var) + 1e-6) + bias on the rolling statistics (blas.c
  normalize_cpu via batchnorm_layer.c forward_batchnorm_layer).  The CUDA build divides by sqrt(var + 1e-5) instead
  (blas_kernels.cu normalize_kernel): bn="gpu"; on yolov3-tiny.weights the two differ by < 4e-4 relative (layer 0).
  Without BN z = y + bias.  leaky: z > 0 ? z : .1 z;  linear: z  (activations.h).
* [maxpool]  out = (n + padding - size) / stride + 1 with padding = size - 1 unless given (parser.c parse_maxpool); the
  window of output i starts at i stride - padding/2 (C division: 0 for padding 1) and taps outside the map read -FLT_MAX
  (maxpool_layer.c forward_maxpool_layer).  So size 2 stride 2 on an even map is plain 2x2 pooling and size 2 stride 1
  keeps 13x13: out[i] = max(in[i], in[i + 1]) with the tap past the last row / column ignored.
* [upsample]  nearest, out[j, i] = scale in[j / s, i / s]  (blas.c upsample_cpu).
* [route]  channel concatenation of the listed layers, negative indices relative to the route (parser.c parse_route).
* [yolo]  identity: forward returns the raw inputs of the [yolo] layers, (B, |mask| (5 + classes), H, W) in network
  order (13x13 then 26x26 for yolov3-tiny), before the logistic of yolo_layer.c forward_yolo_layer (see yolo_eval.py).
.weights (parser.c load_weights_upto, load_convolutional_weights): int32 major, minor, revision; `seen` int64 when
major * 10 + minor >= 2 and major, minor < 1000, else int32; then per conv in cfg order float32 biases[n], if BN
scales[n], rolling_mean[n], rolling_variance[n], then weights[n][c][k][k].  The file must be consumed to the last byte.

Anchor masks: the released yolov3-tiny.weights were trained with the 26x26 [yolo] on mask = 1,2,3 (pjreddie's cfg at the
release commit 481d9d9, 2018-05-06); commit f86901f (2018-08-15) changed the cfg to 0,1,2, and AlexeyAB's copy followed
(ultralytics/yolov3 issue #256).  With the cfg's masks every 26x26-head box is ~0.45x its trained size and val2017 AP50
falls from 37.1 to 19.6.  load_darknet therefore defaults to the masks a known weights file was released with
(YOLOV3_TINY_WEIGHTS_MASKS); DarknetNet(cfg) alone, or masks="cfg", keeps the cfg's.
"""
import hashlib
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

YOLOV3_TINY_WEIGHTS_MASKS = ([3, 4, 5], [1, 2, 3])
RELEASED_MASKS = {"dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c": YOLOV3_TINY_WEIGHTS_MASKS}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_cfg(path):
    """parser.c read_cfg: ' ', '\t', '\n' removed from every line (utils.c strip), '#' / ';' lines skipped, '[type]'
    opens a section, other lines are key=value options.  Returns [{"type": type, key: value (str), ...}, ...]."""
    secs = []
    with open(path) as f:
        for line in f:
            s = "".join(ch for ch in line if ch not in " \t\n\r")
            if not s or s[0] in "#;":
                continue
            if s[0] == "[":
                secs.append({"type": s.strip("[]")})
            else:
                k, v = s.split("=", 1)
                secs[-1].setdefault(k, v)                    # option_list.c option_find returns the first match
    return secs


def maxpool(x, size, stride, padding):
    """maxpool_layer.c: out = (n + padding - size) // stride + 1, window origin -(padding // 2), outside taps = -inf."""
    H, W = x.shape[-2:]
    oh, ow = (H + padding - size) // stride + 1, (W + padding - size) // stride + 1
    o = padding // 2
    pb, pr = (oh - 1) * stride + size - o - H, (ow - 1) * stride + size - o - W
    x = F.pad(x, (o, max(pr, 0), o, max(pb, 0)), value=float("-inf"))
    return F.max_pool2d(x, size, stride)[..., :oh, :ow]


def upsample(x, stride, scale=1.0):
    """blas.c upsample_cpu (forward): nearest replication by an integer stride, times scale."""
    x = x if scale == 1 else x * scale
    return x.repeat_interleave(stride, 2).repeat_interleave(stride, 3)


class Conv(nn.Module):
    """darknet [convolutional]: pre = W * x (+ bias without BN) -> z = BN(pre) -> activation."""

    def __init__(self, c, n, k, stride, pad, bn, act, bn_mode="cpu"):
        super().__init__()
        assert bn_mode in ("cpu", "gpu") and act in ("leaky", "linear"), (bn_mode, act)
        self.stride, self.pad, self.bn, self.act_name, self.bn_mode = stride, pad, bn, act, bn_mode
        self.weight = nn.Parameter(torch.zeros(n, c, k, k))
        self.bias = nn.Parameter(torch.zeros(n))                     # BN beta, or the conv bias of a layer without BN
        if bn:
            self.register_buffer("scale", torch.ones(n))
            self.register_buffer("mean", torch.zeros(n))
            self.register_buffer("var", torch.ones(n))

    def pre(self, x):
        """Linear output before BN (x unpadded; zero padding as im2col_cpu)."""
        y = F.conv2d(x, self.weight, None, self.stride, self.pad)
        return y if self.bn else y + self.bias.view(1, -1, 1, 1)

    def den(self):
        return self.var.sqrt() + 1e-6 if self.bn_mode == "cpu" else (self.var + 1e-5).sqrt()

    def z(self, y):
        if not self.bn:
            return y
        v = lambda t: t.view(1, -1, 1, 1)
        return (y - v(self.mean)) / v(self.den()) * v(self.scale) + v(self.bias)

    def fold(self):
        """(A, B) per output channel with z = A pre + B."""
        if not self.bn:
            return torch.ones_like(self.bias), torch.zeros_like(self.bias)
        A = self.scale / self.den()
        return A, self.bias - A * self.mean

    def act(self, z):
        return F.leaky_relu(z, 0.1) if self.act_name == "leaky" else z

    def forward(self, x):
        return self.act(self.z(self.pre(x)))


class DarknetNet(nn.Module):
    """Network of a darknet cfg ([net], [convolutional], [maxpool], [upsample], [route], [yolo]).  self.layers[i]
    describes darknet layer i (the i-th section after [net]): i, type, src (input layer indices; -1 = the image),
    in_ch, out_ch, in_hw, out_hw, and per type  conv: k, stride, pad, bn, act, mod (Conv; BN params mod.scale / mean /
    var / bias, mod.fold())  maxpool: size, stride, padding  upsample: stride, scale  yolo: mask, anchors (w, h) of
    the mask, classes.  self.yolo lists the [yolo] layers in order for yolo_eval.decode.  masks: per-[yolo] anchor
    masks replacing the cfg's (YOLOV3_TINY_WEIGHTS_MASKS for yolov3-tiny.weights)."""

    def __init__(self, cfg, bn="cpu", masks=None):
        super().__init__()
        secs = parse_cfg(cfg) if isinstance(cfg, str) else cfg
        assert secs[0]["type"] in ("net", "network")
        self.height, self.width = int(secs[0]["height"]), int(secs[0]["width"])
        c, h, w = int(secs[0].get("channels", 3)), self.height, self.width
        self.convs, self.layers, self.yolo = nn.ModuleList(), [], []
        for i, s in enumerate(secs[1:]):
            t = s["type"]
            e = dict(i=i, src=[i - 1], in_ch=c, in_hw=(h, w))
            if t == "convolutional":
                n, k, st = int(s.get("filters", 1)), int(s.get("size", 1)), int(s.get("stride", 1))
                pad = k // 2 if int(s.get("pad", 0)) else int(s.get("padding", 0))
                assert int(s.get("groups", 1)) == 1
                mod = Conv(c, n, k, st, pad, bool(int(s.get("batch_normalize", 0))), s.get("activation", "logistic"), bn)
                self.convs.append(mod)
                c, h, w = n, (h + 2 * pad - k) // st + 1, (w + 2 * pad - k) // st + 1
                e.update(type="conv", k=k, stride=st, pad=pad, bn=mod.bn, act=mod.act_name, mod=mod)
            elif t == "maxpool":
                st = int(s.get("stride", 1))
                size = int(s.get("size", st))
                pad = int(s.get("padding", size - 1))
                h, w = (h + pad - size) // st + 1, (w + pad - size) // st + 1
                e.update(type="maxpool", size=size, stride=st, padding=pad)
            elif t == "upsample":
                st = int(s.get("stride", 2))
                assert st > 0
                h, w = h * st, w * st
                e.update(type="upsample", stride=st, scale=float(s.get("scale", 1)))
            elif t == "route":
                src = [int(v) + i if int(v) < 0 else int(v) for v in s["layers"].split(",")]
                h, w = self.layers[src[0]]["out_hw"]
                assert all(self.layers[j]["out_hw"] == (h, w) for j in src)
                c = sum(self.layers[j]["out_ch"] for j in src)
                e.update(type="route", src=src, in_ch=c, in_hw=(h, w))
            elif t == "yolo":
                mask = [int(v) for v in s["mask"].split(",")] if masks is None else list(masks[len(self.yolo)])
                a = [float(v) for v in s["anchors"].split(",")]
                classes = int(s.get("classes", 20))
                assert int(s.get("num", 1)) * 2 == len(a) and c == len(mask) * (5 + classes)
                anchors = [(a[2 * m], a[2 * m + 1]) for m in mask]
                e.update(type="yolo", mask=mask, anchors=anchors, classes=classes)
                self.yolo.append(dict(layer=i, mask=mask, anchors=anchors, classes=classes, hw=(h, w)))
            else:
                raise ValueError(f"unsupported section [{t}]")
            e.update(out_ch=c, out_hw=(h, w))
            self.layers.append(e)
        assert masks is None or len(masks) == len(self.yolo)
        self.saved = {j for e in self.layers if e["type"] == "route" for j in e["src"]}

    def conv_layers(self):
        return [e for e in self.layers if e["type"] == "conv"]

    def forward(self, x, record=None, stop_at=None):
        """x (B, 3, H, W): RGB in [0, 1] (yolo_eval preprocessing).  Returns the list of raw [yolo] inputs.
        record: True (every conv) or an iterable of layer indices: also returns {i: {"pre": y, "out": h}}, y the conv
        output before BN (conv bias included only without BN), h the activation output.
        stop_at=i: return (input of layer i, record) as soon as it is known (a route's input: the list of sources)."""
        want = {e["i"] for e in self.conv_layers()} if record is True else set(record or ())
        outs, heads, rec = {-1: x}, [], {}
        for e in self.layers:
            i, t = e["i"], e["type"]
            inp = [outs[j] for j in e["src"]] if t == "route" else outs[i - 1]
            if stop_at == i:
                return inp, rec
            if t == "conv":
                y = e["mod"].pre(inp)
                h = e["mod"].act(e["mod"].z(y))
                if i in want:
                    rec[i] = {"pre": y, "out": h}
            elif t == "maxpool":
                h = maxpool(inp, e["size"], e["stride"], e["padding"])
            elif t == "upsample":
                h = upsample(inp, e["stride"], e["scale"])
            elif t == "route":
                h = torch.cat(inp, 1) if len(inp) > 1 else inp[0]
            else:
                h = inp
                heads.append(inp)
            outs[i] = h
            if i - 1 not in self.saved:
                del outs[i - 1]
        return (heads, rec) if record else heads


def load_weights(path, layers):
    """Fill the convs of `layers` (DarknetNet.layers, cfg order) from a darknet .weights file, byte layout of
    parser.c load_weights_upto; asserts the file is consumed exactly.  Returns the header."""
    with open(path, "rb") as f:
        buf = f.read()
    major, minor, revision = struct.unpack_from("<3i", buf, 0)
    if major * 10 + minor >= 2 and major < 1000 and minor < 1000:
        seen, off = struct.unpack_from("<q", buf, 12)[0], 20
    else:
        seen, off = struct.unpack_from("<i", buf, 12)[0], 16

    def take(t):
        nonlocal off
        n = t.numel()
        assert off + 4 * n <= len(buf), f"{path}: truncated at byte {off}"
        with torch.no_grad():
            t.copy_(torch.from_numpy(np.frombuffer(buf, "<f4", n, off).copy()).view_as(t))
        off += 4 * n

    for e in layers:
        if e["type"] != "conv":
            continue
        m = e["mod"]
        take(m.bias)
        if m.bn:
            take(m.scale), take(m.mean), take(m.var)
        take(m.weight)
    assert off == len(buf), f"{path}: {len(buf) - off} bytes left after the last conv"
    return dict(major=major, minor=minor, revision=revision, seen=seen)


def load_darknet(cfg, weights, device="cpu", bn="cpu", masks="released"):
    """Inference-ready DarknetNet (eval, no grad) with its weights.  masks: "released" = the anchor masks the weights file
    was published with when it is a known file (RELEASED_MASKS, by sha256), else the cfg's; "cfg"; or explicit lists."""
    if masks == "released":
        masks = RELEASED_MASKS.get(sha256(weights))
    elif masks == "cfg":
        masks = None
    net = DarknetNet(cfg, bn, masks)
    net.header = load_weights(weights, net.layers)
    for q in net.parameters():
        q.requires_grad_(False)
    return net.eval().to(device)
