"""FP32 YOLOv3-tiny (pjreddie darknet weights, 416x416) on COCO val2017 through darknet's own validation path
(conversion/yolo_eval.py: detector.c validate_detector, LETTERBOX_DATA, thresh .005, do_nms_sort .45, print_cocos).

    ../.venv/bin/python experiments/eval_yolov3_tiny_fp.py [--n 500] [--protocol letterbox|stretch] [--bs 16]
        [--device mps|cpu] [--thresh .005] [--nms .45] [--bn cpu|gpu] [--masks 345,123|cfg] [--tag name]

--masks: anchor masks of the two [yolo] layers.  Default 345,123 = what yolov3-tiny.weights was trained with; 'cfg'
takes the cfg's 345,012 (conversion/darknet.py).  Detections (print_cocos records) -> data/yolo_runs/<tag>.json,
summary -> results/yolo/<tag>.json.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, hashlib, json, time, torch
from conversion.darknet import load_darknet
from conversion.yolo_eval import val_images, coco_image_id, predict, evaluate


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=0, help="first n val2017 images by id (0: all 5000)")
    p.add_argument("--protocol", choices=["letterbox", "stretch"], default="letterbox")
    p.add_argument("--bs", type=int, default=16); p.add_argument("--device", default="mps")
    p.add_argument("--thresh", type=float, default=.005); p.add_argument("--nms", type=float, default=.45)
    p.add_argument("--bn", choices=["cpu", "gpu"], default="cpu", help="normalize_cpu or normalize_kernel formula")
    p.add_argument("--masks", default="345,123", help="'cfg' or the [yolo] anchor masks as digit groups")
    p.add_argument("--workers", type=int, default=4); p.add_argument("--tag", default=None)
    p.add_argument("--data", default="data"); p.add_argument("--out", default="results/yolo")
    a = p.parse_args()

    cfg, weights = f"{a.data}/darknet/yolov3-tiny.cfg", f"{a.data}/darknet/yolov3-tiny.weights"
    ann = f"{a.data}/coco/annotations/instances_val2017.json"
    paths = val_images(f"{a.data}/coco/val2017")
    paths = paths[:a.n] if a.n else paths
    dev = torch.device(a.device)
    masks = "cfg" if a.masks == "cfg" else [[int(c) for c in g] for g in a.masks.split(",")]
    net = load_darknet(cfg, weights, dev, a.bn, masks)
    mtag = "-".join("".join(map(str, y["mask"])) for y in net.yolo)
    tag = a.tag or f"yolov3_tiny_fp_{a.protocol}_m{mtag}_n{len(paths)}"
    print(f"{tag}: {len(paths)} images, protocol {a.protocol}, masks {mtag}, device {dev}, bs {a.bs}, bn {a.bn}",
          flush=True)

    t0 = time.time()
    dets = predict(net, net.yolo, paths, a.protocol, a.bs, a.workers, dev, (net.width, net.height), a.thresh, a.nms,
                   log=lambda s: print(s, flush=True))
    secs = time.time() - t0
    os.makedirs(f"{a.data}/yolo_runs", exist_ok=True)
    det_file = f"{a.data}/yolo_runs/{tag}.json"
    with open(det_file, "w") as f:
        json.dump(dets, f)
    print(f"{len(dets)} detections in {secs:.1f} s -> {det_file}", flush=True)

    t1 = time.time()
    metrics = evaluate(dets, ann, [coco_image_id(q) for q in paths])
    summary = dict(tag=tag, protocol=a.protocol, n_images=len(paths), n_dets=len(dets), seconds=round(secs, 1),
                   eval_seconds=round(time.time() - t1, 1), metrics=metrics, masks=[y["mask"] for y in net.yolo],
                   thresh=a.thresh, nms=a.nms, bn=a.bn, device=str(dev), bs=a.bs, net_wh=[net.width, net.height],
                   weights_sha256=sha256(weights), cfg_sha256=sha256(cfg), weights_header=net.header,
                   detections=det_file)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/{tag}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("tag", "n_images", "n_dets", "seconds")} | metrics), flush=True)


if __name__ == "__main__":
    main()
