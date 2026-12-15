r"""
darknet's COCO validation around any network that yields the raw [yolo] head tensors, so every stage (FP teacher,
17-level activations, gate network, board counts) is scored by one preprocessing / decode / NMS / COCO-json path.
Reference: pjreddie/darknet examples/detector.c validate_detector (`darknet detector valid`): LETTERBOX_DATA, batch 1,
get_network_boxes(net, w, h, thresh = .005, hier = .5 (unused by [yolo]), map = 0, relative = 0), do_nms_sort with
nms = .45, print_cocos.

Input   image.c load_image_stb: RGB bytes / 255. (decoded here by PIL / libjpeg-turbo, not stb_image: +-1 LSB).
        letterbox (data.c load_thread LETTERBOX_DATA -> image.c letterbox_image): resize_image to (net_w, h net_w / w) or
        (w net_h / h, net_h) (int division; the side with the smaller ratio net / image fills), pasted at
        ((net_w - new_w) / 2, (net_h - new_h) / 2) (int division) on a canvas of 0.5.  stretch (IMAGE_DATA): resize_image
        to net_w x net_h.  resize_image: float32 bilinear with aligned corners, columns first (output c samples
        c (W - 1) / (w - 1), the last column copies the last input column), then rows (r (H - 1) / (h - 1)); the last row
        keeps only its (1 - dy) term, so it is ~0 whenever fl(h - 1) fl((H - 1) / (h - 1)) rounds below H - 1.
Decode  yolo_layer.c forward_yolo_layer / get_yolo_detections / get_yolo_box / correct_yolo_boxes.  Head of H x W cells,
        anchor n of the mask at channels n (5 + C) + e:  x = (col + s(t0)) / W, y = (row + s(t1)) / H,
        w = exp(t2) a_w / net_w, h = exp(t3) a_h / net_h, obj = s(t4), s = logistic.  A box exists iff obj > thresh and
        prob_j = obj s(t_{5+j}) if that is > thresh else 0.  To image pixels (relative = 0):
        x <- (x - (net_w - new_w) / 2 / net_w) / (new_w / net_w), w <- w net_w / new_w, likewise y, h; then x, w times the
        image width and y, h times its height.  stretch: new_w, new_h = net_w, net_h (AlexeyAB correct_yolo_boxes with
        letter = 0; pjreddie's always assumes a letterbox).  The stretch variant keeps pjreddie's thresh .005 / nms .45:
        it is not what any darknet binary runs (AlexeyAB's `detector valid` uses IMAGE_DATA with .001 / .6).
NMS     box.c do_nms_sort: per class j, greedy by decreasing prob_j among the boxes with prob_j > 0; a box whose IoU with
        a surviving better box exceeds nms gets prob_j = 0.  IoU of the unclipped center boxes (box.c box_iou).
Output  detector.c print_cocos: [xmin, ymin, xmax - xmin, ymax - ymin] after xmin, ymin >= 0 and xmax <= w, ymax <= h
        (nothing else is clamped); one entry per class with prob_j != 0, category coco_ids[j], image_id = atoi of the
        file name after its last '_' (get_coco_image_id); values printed with %f (6 decimals).
Scalar types follow the C code: float32 storage, double where C calls exp or mixes in a double literal.
"""
import os
import re
import numpy as np
import torch
import torchvision
from PIL import Image

COCO_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33,
            34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
            62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90)
PROTOCOLS = ("letterbox", "stretch")
KEYS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
f32, f64 = np.float32, np.float64
_BYTE = (np.arange(256) / 255.).astype(f32)                  # (float)data[i] / 255.  (image.c load_image_stb)


# ------------------------------------------------------------------------------------------------------------ input
def coco_image_id(path):
    """detector.c get_coco_image_id: atoi of the text after the last '_' (else the last '/'), on the file name."""
    name = os.path.basename(path)
    return int(re.match(r"\d*", name[name.rfind("_") + 1:]).group() or 0)


def val_images(root):
    return sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith(".jpg"))


def load_image(path):
    """(3, H, W) float32 RGB in [0, 1]; grayscale replicated to 3 channels (stbi_load(..., 3))."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return np.ascontiguousarray(_BYTE[a].transpose(2, 0, 1))


def resize_image(im, w, h):
    """image.c resize_image, (C, H, W) float32 -> (C, h, w), in darknet's float32 arithmetic."""
    C, H, W = im.shape
    part = np.empty((C, H, w), f32)
    part[:, :, w - 1] = im[:, :, W - 1]
    if W == 1:
        part[:] = im[:, :, :1]
    elif w > 1:
        sx = np.arange(w - 1, dtype=f32) * (f32(W - 1) / f32(w - 1))
        ix = sx.astype(np.int64)
        dx = sx - ix.astype(f32)
        part[:, :, :w - 1] = (f32(1) - dx) * im[:, :, ix] + dx * im[:, :, ix + 1]
    sy = np.arange(h, dtype=f32) * (f32(H - 1) / f32(h - 1)) if h > 1 else np.zeros(1, f32)
    iy = sy.astype(np.int64)
    dy = (sy - iy.astype(f32))[None, :, None]
    out = (f32(1) - dy) * part[:, iy]
    if H > 1 and h > 1:                                      # the last row gets no dy term (darknet's `continue`)
        out[:, :h - 1] += dy[:, :h - 1] * part[:, iy[:h - 1] + 1]
    return out


def letterbox_size(w, h, net_w, net_h):
    """(new_w, new_h) of image.c letterbox_image and yolo_layer.c correct_yolo_boxes."""
    if f32(net_w) / f32(w) < f32(net_h) / f32(h):
        return net_w, (h * net_w) // w
    return (w * net_h) // h, net_h


def letterbox_image(im, net_w, net_h):
    C, H, W = im.shape
    nw, nh = letterbox_size(W, H, net_w, net_h)
    out = np.full((C, net_h, net_w), .5, f32)
    dx, dy = (net_w - nw) // 2, (net_h - nh) // 2
    out[:, dy:dy + nh, dx:dx + nw] = resize_image(im, nw, nh)
    return out


def preprocess(path, protocol="letterbox", net_wh=(416, 416)):
    """Network input (3, net_h, net_w) float32 RGB in [0, 1] and (image_id, w, h) for decode.  Pure: no quantisation."""
    assert protocol in PROTOCOLS, protocol
    im = load_image(path)
    x = letterbox_image(im, *net_wh) if protocol == "letterbox" else resize_image(im, *net_wh)
    return x, (coco_image_id(path), im.shape[2], im.shape[1])


class CocoImages(torch.utils.data.Dataset):
    def __init__(self, paths, protocol="letterbox", net_wh=(416, 416)):
        assert protocol in PROTOCOLS, protocol
        self.paths, self.protocol, self.net_wh = list(paths), protocol, net_wh

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x, meta = preprocess(self.paths[i], self.protocol, self.net_wh)
        return torch.from_numpy(x), torch.tensor(meta)


# ----------------------------------------------------------------------------------------------------------- decode
def _logistic(t):
    """activations.h logistic_activate: 1./(1. + exp(-x)) in double, stored as float."""
    return (1. / (1. + np.exp(-t))).astype(f32)


def yolo_boxes(heads, yolo, net_wh=(416, 416)):
    """Every candidate of a batch in darknet's order (head, cell row * W + col, anchor): x, y, w, h relative to the
    network input (get_yolo_box), obj, cls.  float32 arrays (B, N) and (B, N, C)."""
    net_w, net_h = net_wh
    cols = [[] for _ in range(6)]
    for t, y in zip(heads, yolo):
        t = torch.as_tensor(t).detach().cpu().double().numpy()   # two steps: an MPS .to("cpu", float64) is garbage
        B, ch, H, W = t.shape
        A, C = len(y["mask"]), y["classes"]
        assert ch == A * (5 + C), (ch, A, C)
        assert (H, W) == tuple(y["hw"]), f"head {H}x{W} passed for the [yolo] layer of {y['hw']}: wrong order?"
        t = t.reshape(B, A, 5 + C, H, W).transpose(0, 3, 4, 1, 2)          # (B, row, col, anchor, 5 + C)
        a = np.asarray(y["anchors"], f32).astype(f64)
        v = ((np.arange(W, dtype=f32)[:, None] + _logistic(t[..., 0])) / f32(W),
             (np.arange(H, dtype=f32)[:, None, None] + _logistic(t[..., 1])) / f32(H),
             (np.exp(t[..., 2]) * a[:, 0] / net_w).astype(f32),
             (np.exp(t[..., 3]) * a[:, 1] / net_h).astype(f32),
             _logistic(t[..., 4]), _logistic(t[..., 5:]))
        for lst, q in zip(cols, v):
            lst.append(q.reshape(B, H * W * A, *q.shape[4:]))
    return [np.concatenate(q, 1) for q in cols]


def do_nms_sort(x, y, w, h, prob, thresh):
    """box.c do_nms_sort on (N,) float32 center boxes and (N, C) probs; returns prob with suppressed entries zeroed.
    torchvision.ops.nms per class is the same greedy rule (by decreasing score, drop IoU > thresh) on the corners
    x -+ w / 2 in float32 as box.c overlap; its areas (x2 - x1)(y2 - y1) equal w h up to float32 rounding."""
    P = torch.from_numpy(np.array(prob, f32))
    x, y, w, h = (torch.from_numpy(np.asarray(v, f32)) for v in (x, y, w, h))
    xyxy = torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)
    for j in torch.nonzero((P > 0).sum(0) > 1).flatten().tolist():
        idx = torch.nonzero(P[:, j] > 0).flatten()
        drop = torch.ones(len(idx), dtype=torch.bool)
        drop[torchvision.ops.nms(xyxy[idx], P[idx, j], float(f32(thresh)))] = False
        P[idx[drop], j] = 0
    return P.numpy()


def print_cocos(image_id, x, y, w, h, prob, img_w, img_h):
    """detector.c print_cocos: clamp to the image, one record per (box, class) with prob != 0, %f values."""
    x, y, w, h = (v.astype(f64) for v in (x, y, w, h))
    xmin, xmax = (x - w / 2.).astype(f32), (x + w / 2.).astype(f32)
    ymin, ymax = (y - h / 2.).astype(f32), (y + h / 2.).astype(f32)
    xmin, ymin = np.where(xmin < 0, f32(0), xmin), np.where(ymin < 0, f32(0), ymin)
    xmax, ymax = np.where(xmax > img_w, f32(img_w), xmax), np.where(ymax > img_h, f32(img_h), ymax)
    bb = np.stack([xmin, ymin, xmax - xmin, ymax - ymin], 1)
    r = lambda v: float("%f" % v)
    ii, jj = np.nonzero(prob)
    boxes = {i: [r(v) for v in bb[i]] for i in set(ii.tolist())}
    return [{"image_id": image_id, "category_id": COCO_IDS[j], "bbox": list(boxes[i]), "score": r(prob[i, j])}
            for i, j in zip(ii.tolist(), jj.tolist())]


def decode(heads, meta, yolo, net_wh=(416, 416), thresh=.005, nms=.45, letterbox=True):
    """COCO detections of a batch.  heads: raw [yolo] inputs [(B, |mask| (5 + C), H, W)] in network order (any tensors
    holding the FP values, e.g. scaled integer counts); meta (B, 3): image_id, width, height; yolo: DarknetNet.yolo."""
    net_w, net_h = net_wh
    th = f32(thresh)
    X, Y, BW, BH, OBJ, CLS = yolo_boxes(heads, yolo, net_wh)
    dets = []
    for b, (image_id, w, h) in enumerate(np.asarray(meta, np.int64).tolist()):
        k = OBJ[b] > th
        if not k.any():
            continue
        prob = OBJ[b][k][:, None] * CLS[b][k]
        prob = np.where(prob > th, prob, f32(0))
        nw, nh = letterbox_size(w, h, net_w, net_h) if letterbox else (net_w, net_h)
        x = ((X[b, k].astype(f64) - (net_w - nw) / 2. / net_w) / f64(f32(nw) / f32(net_w))).astype(f32) * f32(w)
        y = ((Y[b, k].astype(f64) - (net_h - nh) / 2. / net_h) / f64(f32(nh) / f32(net_h))).astype(f32) * f32(h)
        bw = BW[b, k] * (f32(net_w) / f32(nw)) * f32(w)
        bh = BH[b, k] * (f32(net_h) / f32(nh)) * f32(h)
        if nms:
            prob = do_nms_sort(x, y, bw, bh, prob, nms)
        dets += print_cocos(image_id, x, y, bw, bh, prob, w, h)
    return dets


# ------------------------------------------------------------------------------------------------------- run + score
@torch.no_grad()
def predict(forward, yolo, paths, protocol="letterbox", bs=16, workers=4, device="cpu", net_wh=(416, 416),
            thresh=.005, nms=.45, log=None):
    """forward: (B, 3, net_h, net_w) float tensor on `device` -> raw heads.  Returns the COCO detections of `paths`."""
    loader = torch.utils.data.DataLoader(CocoImages(paths, protocol, net_wh), batch_size=bs, num_workers=workers)
    dets = []
    for bi, (x, meta) in enumerate(loader):
        dets += decode(forward(x.to(device)), meta.numpy(), yolo, net_wh, thresh, nms, protocol == "letterbox")
        if log and (bi + 1) % 50 == 0:
            log(f"  {min((bi + 1) * bs, len(paths))}/{len(paths)} images, {len(dets)} detections")
    return dets


def evaluate(dets, ann_file, img_ids, gt=None):
    """pycocotools COCOeval (bbox) restricted to img_ids -> AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs..."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return {k: 0.0 for k in KEYS}
    gt = gt or COCO(ann_file)
    E = COCOeval(gt, gt.loadRes([dict(d) for d in dets]), "bbox")
    E.params.imgIds = sorted(int(i) for i in img_ids)
    E.evaluate()
    E.accumulate()
    E.summarize()
    return dict(zip(KEYS, map(float, E.stats)))
