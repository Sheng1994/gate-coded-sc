"""FP32 YOLOv3-tiny (darknet, COCO) -> hard shared-source gate network (CPC), post-training; no FP weight is trained.

    ../.venv/bin/python experiments/convert_fp_yolov3_tiny_to_cpc.py --stage ceiling [--ks 0,1,2,3,4]
    ../.venv/bin/python experiments/convert_fp_yolov3_tiny_to_cpc.py --stage convert --k 2 [--progress_n 500]

Method and representation: conversion/yolo.py.  Every AP is COCO val2017 (--eval_n images, default all 5000) through
darknet's own validation path (conversion/yolo_eval.py: letterbox, thresh .005, nms .45), so it compares with the FP
reference AP50 37.09 / AP 17.05 (results/yolo/yolov3_tiny_fp_letterbox_m345-123_n5000.json).
ceiling  FP teacher with the 17-level input; with 17-level input and activations for every zero level k in --ks
         (per-channel ranges fitted on the calibration images' teacher activations); and with the best k per channel
         (that one needs a per-group pad table in the hardware).
convert  convs in darknet order on the converted network's own input levels: activation-aware gates and channel scale
         (Lloyd on the weight-level cost, then the output-level closed form alternated with re-assignment), layer
         reconstruction, then the output grid refitted on the converted outputs.  Finally hard_q (float simulation of
         the deployed network), exact (integer thresholds, ternary-identity runner) and their consistency.
Calibration: the first --n_cal of the 512 unlabeled test2017 images (data/coco/calib_test2017.txt order), holdout the
next --n_holdout; labels are never loaded.  A layer uses at most --max_positions output positions.
The body runs under `if __name__ == "__main__"`: the DataLoader workers are spawned (macOS) and re-import this file.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, collections, contextlib, io, json, time
import numpy as np
import torch
from models.gate_layer import GATE_NAMES
from conversion import weight_mapping as wm
from conversion import yolo as cy
from conversion import gate_dictionary as gd, lenet_streams as ls
from conversion.gate_dictionary import L
from conversion.darknet import load_darknet
from conversion.yolo_eval import preprocess, val_images, coco_image_id, predict, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ceiling", "convert"], default="convert")
    p.add_argument("--ks", default="0,1,2,3,4", help="ceiling: zero levels to try")
    p.add_argument("--range_modes", default="mse", help="ceiling: activation range rules to try (yolo.fit_range), "
                                                        "e.g. mse,p0.9999,max; convert uses the first")
    p.add_argument("--skip_ref", action="store_true", help="ceiling: skip the FP32 / 17-level-input references")
    p.add_argument("--k", type=int, default=2, help="convert: zero level of every hidden activation")
    p.add_argument("--n_cal", type=int, default=448)
    p.add_argument("--n_holdout", type=int, default=64)
    p.add_argument("--max_positions", type=int, default=1 << 21)
    p.add_argument("--scale_iters", type=int, default=3)
    p.add_argument("--recon_iters", type=int, default=3)
    p.add_argument("--recon_sweeps", type=int, default=10)
    p.add_argument("--candidate_fraction", type=float, default=0.1)
    p.add_argument("--recon_weight", choices=["none", "leaky"], default="none",
                   help="leaky: reconstruct leaky layers in h-space, SSE weighted by leaky'(z)^2 (yolo.leaky_weight)")
    p.add_argument("--streams", choices=["correlated", "db_lfsr", "lfsr_lfsr"], default="correlated",
                   help="convert: random sources of every conv (conversion/lenet_streams.py); correlated = deployed")
    p.add_argument("--stream_seed", type=int, default=0, help="seed of the per-layer independent streams")
    p.add_argument("--eval_n", type=int, default=0, help="val2017 images (0: all 5000)")
    p.add_argument("--progress_n", type=int, default=0, help="AP on the first n val images after every layer (0: off)")
    p.add_argument("--n_check", type=int, default=16, help="images for the exact vs hard_q consistency check")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="mps")
    p.add_argument("--data", default="data")
    p.add_argument("--out_dir", default="results/yolo_conversion")
    p.add_argument("--tag", default=None)
    a = p.parse_args()
    tag = a.tag or (f"yolov3_tiny_ceiling_n{a.n_cal}" if a.stage == "ceiling"
                    else f"yolov3_tiny_convert_k{a.k}_n{a.n_cal}")
    if a.stage == "convert" and a.streams != "correlated" and not a.tag:
        tag += f"_{a.streams}_s{a.stream_seed}"
    dev = torch.device(a.device)
    torch.manual_seed(0)
    t_start = time.time()
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    net = load_darknet(f"{a.data}/darknet/yolov3-tiny.cfg", f"{a.data}/darknet/yolov3-tiny.weights", dev)
    assert [y["mask"] for y in net.yolo] == [[3, 4, 5], [1, 2, 3]], "teacher must decode with the released masks"
    ann = f"{a.data}/coco/annotations/instances_val2017.json"
    paths = val_images(f"{a.data}/coco/val2017")
    paths = paths[:a.eval_n] if a.eval_n else paths
    with contextlib.redirect_stdout(io.StringIO()):
        from pycocotools.coco import COCO
        gt = COCO(ann)
    names = [q.strip() for q in open(f"{a.data}/coco/calib_test2017.txt") if q.strip()]
    X = torch.from_numpy(np.stack([preprocess(f"{a.data}/coco/calib_test2017/{q}")[0]
                                   for q in names[:a.n_cal + a.n_holdout]]))
    x_cal, x_ho = X[:a.n_cal], X[a.n_cal:]
    convs = [e["i"] for e in net.layers if e["type"] == "conv"]
    leaky = [i for i in convs if net.layers[i]["act"] == "leaky"]
    log(f"{tag}: stage {a.stage}, {len(x_cal)} calibration + {len(x_ho)} holdout test2017 images (labels not used), "
        f"{len(paths)} val2017 images, device {dev}")

    def ap(fn, name, n=0):
        ps = paths[:n] if n else paths
        t0 = time.time()
        dets = predict(fn, net.yolo, ps, "letterbox", a.bs, a.workers, dev)
        with contextlib.redirect_stdout(io.StringIO()):
            m = evaluate(dets, ann, [coco_image_id(q) for q in ps], gt=gt)
        log(f"  {name}: AP50 {100 * m['AP50']:.2f}  AP {100 * m['AP']:.2f}  AP75 {100 * m['AP75']:.2f}  "
            f"APs/m/l {100 * m['APs']:.1f}/{100 * m['APm']:.1f}/{100 * m['APl']:.1f}  "
            f"[{len(ps)} images, {len(dets)} detections, {time.time() - t0:.0f}s]")
        return m

    def n_imgs(i, n):
        h, w = net.layers[i]["out_hw"]
        return max(1, min(n, a.max_positions // (h * w)))

    @torch.no_grad()
    def collect(fn, x, bs=8):
        return torch.cat([fn(x[j:j + bs].to(dev)) for j in range(0, len(x), bs)])

    modes = a.range_modes.split(",")

    def teacher_ranges(C, ks, mode="mse"):
        """{k: {conv i: (hi, err)}} fitted on the teacher's FP activations."""
        out = {k: {} for k in ks}
        for i in leaky:
            h = collect(lambda xb: C.forward(xb, "none", record={i})[1][i], x_cal[:n_imgs(i, a.n_cal)])
            for k in ks:
                out[k][i] = cy.fit_range(h, k, mode=mode)
        return out

    res, layers, extra = {}, [], {}
    if a.stage == "ceiling":
        C = cy.ConvertedYOLO(net)
        if not a.skip_ref:
            res["fp32"] = ap(lambda x: C.forward(x, "none"), "FP32 teacher")
            res["input_q"] = ap(lambda x: C.forward(x, "input"), "17-level input")
        ks = [int(v) for v in a.ks.split(",")]
        for mi, mode in enumerate(modes):
            R = teacher_ranges(C, ks, mode)
            for k in ks:
                for i in leaky:
                    C.set_range(i, R[k][i][0], k)
                res[f"act_q_k{k}" + ("" if mode == "mse" else f"_{mode}")] = ap(
                    lambda x: C.forward(x, "all"), f"17-level input + activations, zero level k = {k}, range {mode}")
            if mi:
                continue
            hist = {}
            for i in leaky:
                best = torch.stack([R[k][i][1] for k in ks]).argmin(0)
                hi = torch.stack([R[k][i][0] for k in ks]).gather(0, best[None])[0]
                kz = torch.tensor(ks, dtype=torch.float32, device=dev)[best]
                C.set_range(i, hi, kz)
                hist[i] = dict(collections.Counter(int(v) for v in kz.tolist()))
            log(f"  per-channel best k by activation MSE, range {mode} (layer: {{k: channels}}): {hist}")
            res["act_q_kbest"] = ap(lambda x: C.forward(x, "all"), "17-level input + activations, best k per channel")
            extra["kbest_hist"] = hist
    else:
        teacher, C = cy.ConvertedYOLO(net), cy.ConvertedYOLO(net)
        R = teacher_ranges(teacher, [a.k], modes[0])
        for i in leaky:
            C.set_range(i, R[a.k][i][0], a.k)
        res["act_q"] = ap(lambda x: C.forward(x, "all"), f"FP32, 17-level input + activations (k = {a.k})")
        tables = sources = None
        if a.streams != "correlated":
            tl, sources = ls.tables_for(a.streams, a.stream_seed, len(convs))
            tables = dict(zip(convs, tl))
            log(f"streams {a.streams}, seed {a.stream_seed}: per conv r and n11(m), m = 0..16 (deployed: min(m, 8))")
            for i in convs:
                log(f"  conv {i}: r = {tables[i]['r']}, n11 = {[int(v) for v in tables[i]['n11'].tolist()]}")
        progressive = []
        for i in convs:
            e, t1 = net.layers[i], time.time()
            if tables is not None:
                ls.use(tables[i])                 # this conv's gate table for mapping and reconstruction
            step_in, kz_in = C.meta(i - 1)
            n_l = n_imgs(i, a.n_cal)
            lev = collect(lambda xb: cy.quantize(C.forward(xb, "all", stop_at=i), step_in, kz_in), x_cal[:n_l])
            Yt = collect(lambda xb: teacher.forward(xb, "none", stop_pre=i), x_cal[:n_l])
            shp = e["mod"].weight.shape
            w = e["mod"].weight.reshape(shp[0], -1)
            log(f"\n[conv {i}] {shp[1]}x{shp[2]}x{shp[3]} -> {shp[0]} ({e['act']}), {n_l} images x "
                f"{e['out_hw'][0]}x{e['out_hw'][1]}, input pad level {sorted(set(kz_in.int().tolist()))}")
            vt = (step_in[:, None] * (torch.arange(L + 1, device=dev)[None] - kz_in[:, None])).repeat_interleave(
                shp[2] * shp[3], 0)                                                               # (n_in, 17) FP values
            H = cy.level_hist(lev, kz_in, e)
            mom = wm.moments(H / H.sum(1, keepdim=True), vt)
            s, gates = wm.weight_scale(w, mom, True, "channel")
            W = cy.leaky_weight(Yt, e) if a.recon_weight == "leaky" and e["act"] == "leaky" else None
            crit = "nmse_z" if W is None else "nmse_h"
            best = None
            for it in range(a.scale_iters):
                if it:
                    gates = wm.assign(w, s, mom, True)
                Z = cy.gate_output(lev, kz_in, gates, e)
                s_new, t = cy.fit_scale(Yt, Z, W)
                s = torch.where(s_new.abs() > 1e-8, s_new, s)
                met = cy.metrics(Yt, Z * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1), e)
                log(f"    scale iter {it + 1}: " + cy.fmt(met, s))
                if best is None or met[crit] < best[0]:
                    best = (met[crit], gates, s, t)
            _, gates, s, t = best
            gates, s, t = cy.local_search(lev, kz_in, Yt, gates, s, t, e, a.candidate_fraction, a.recon_iters,
                                          a.recon_sweeps, log, W=W)
            del W
            if e["act"] == "linear":            # heads: match the decoded probabilities, not the logits (yolo.py)
                u = cy.gate_output(lev, kz_in, gates, e)
                log("    head, least-squares affine: " + cy.fmt(cy.metrics(Yt, u * s.view(1, -1, 1, 1)
                                                                          + t.view(1, -1, 1, 1), e), s))
                s, t = cy.fit_head_affine(u, Yt, cy.head_kinds(shp[0], net.yolo[C.heads.index(i)]["classes"]).to(dev))
                del u
            met = cy.metrics(Yt, cy.gate_output(lev, kz_in, gates, e) * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1), e)
            C.set_layer(i, gates, s, t)
            del lev, Yt
            n_h = min(len(x_ho), n_imgs(i, len(x_ho)))
            lev_h = collect(lambda xb: cy.quantize(C.forward(xb, "all", stop_at=i), step_in, kz_in), x_ho[:n_h])
            Y_h = collect(lambda xb: teacher.forward(xb, "none", stop_pre=i), x_ho[:n_h])
            met_h = cy.metrics(Y_h, cy.gate_output(lev_h, kz_in, gates, e) * s.view(1, -1, 1, 1)
                               + t.view(1, -1, 1, 1), e)
            del lev_h, Y_h
            log(f"  final: calib {cy.fmt(met, s)} | holdout nmse_z={met_h['nmse_z']:.4f}")
            rec = {"layer": i, "images": n_l, "positions": n_l * e["out_hw"][0] * e["out_hw"][1], **met,
                   "holdout_nmse_z": met_h["nmse_z"], "s_min": float(s.min()), "s_max": float(s.max()),
                   "gate_hist": {GATE_NAMES[k]: v for k, v in collections.Counter(gates.flatten().tolist()).most_common()}}
            if e["act"] == "leaky":
                h = collect(lambda xb: C.forward(xb, "all", record={i})[1][i], x_cal[:n_imgs(i, a.n_cal)])
                hi, err = cy.fit_range(h, a.k, mode=modes[0])
                C.set_range(i, hi, a.k)
                rec["range_mean"] = float(hi.mean())
                del h
            if a.progress_n:
                m = ap(lambda x: C.forward(x, "all"), f"convs 0..{i} converted", a.progress_n)
                progressive.append({"converted_through": i, "AP50": m["AP50"], "AP": m["AP"]})
                rec["progress_AP50"] = m["AP50"]
            rec["seconds"] = round(time.time() - t1, 1)
            log(f"  [{rec['seconds']}s]")
            layers.append(rec)
            if dev.type == "mps":
                torch.mps.empty_cache()

        gd.reset_table()
        streams = None if tables is None else {
            "kind": a.streams, "seed": a.stream_seed,
            "sources": {i: {"A": A.tolist(), "R": R.tolist()} for i, (A, R) in zip(convs, sources)},
            "tables": {i: {"r": tables[i]["r"], "cm": tables[i]["cm"].tolist(), "n11": tables[i]["n11"].tolist()}
                       for i in convs}}
        os.makedirs(f"{a.out_dir}/runs", exist_ok=True)           # saved before any evaluation can fail or stall
        torch.save({"k": a.k, "gates": {i: g.to(torch.uint8).cpu() for i, g in C.gates.items()},
                    "A": {i: v.cpu() for i, v in C.A.items()}, "B": {i: v.cpu() for i, v in C.B.items()},
                    "step": {i: v.cpu() for i, v in C.step.items()}, "kz": {i: v.cpu() for i, v in C.kz.items()},
                    "streams": streams}, f"{a.out_dir}/runs/{tag}.pt")
        log(f"  saved {a.out_dir}/runs/{tag}.pt")
        res["hard_q"] = ap(lambda x: C.forward(x, "all"), "gate network, hard_q (float simulation of the deployed net)")
        t2 = time.time()
        cfg = C.export_cfg()
        prep = cy.prepare_fast(cfg, dev, tables)
        res["exact"] = ap(lambda x: cy.head_logits(cfg, cy.run_fast(cfg, prep, cy.quantize(x, *C.meta(-1)))),
                          "gate network, exact (integer thresholds, ternary-identity runner)")
        xc = torch.from_numpy(np.stack([preprocess(q)[0] for q in paths[:a.n_check]])).to(dev)
        mm = {"levels_compared": 0, "level_mismatches": 0, "head_counts_compared": 0, "head_count_mismatches": 0}
        with torch.no_grad():
            counts, lv = cy.run_fast(cfg, prep, cy.quantize(xc, *C.meta(-1)), record=True)
            _, rh = C.forward(xc, "all", record=set(leaky))
            for i in leaky:
                q = cy.quantize(rh[i], *C.meta(i))
                mm["levels_compared"] += q.numel()
                mm["level_mismatches"] += int((q != lv[i]).sum())
            for c, hi in zip(counts, C.heads):
                u = C.forward(xc, "all", stop_pre=hi)
                n_in = cfg["layers"][hi]["n_in"]
                mm["head_counts_compared"] += c.numel()
                mm["head_count_mismatches"] += int((((u + n_in) * L / 2).round().long() != c).sum())
        extra.update(consistency=mm, progressive=progressive, streams=streams)
        log(f"  consistency on {a.n_check} val images: {mm}   [integer path {time.time() - t2:.0f}s]")
        use = collections.Counter(k for d in cfg["layers"] if d["type"] == "conv" for k in d["gates"].flatten().tolist())
        n_syn = sum(use.values())
        log(f"  {n_syn} gate configurations; usage " + " ".join(f"{GATE_NAMES[k]} {100 * v / n_syn:.1f}%"
                                                                  for k, v in use.most_common()))
        extra["gate_usage"] = {GATE_NAMES[k]: v / n_syn for k, v in use.most_common()}

    log(f"\n{tag}: " + "  ".join(f"{k} AP50 {100 * v['AP50']:.2f} / AP {100 * v['AP']:.2f}" for k, v in res.items()))
    log(f"  total {time.time() - t_start:.0f}s")
    os.makedirs(f"{a.out_dir}/runs", exist_ok=True)
    meta = {"tag": tag, "args": vars(a), "calibration_images": len(x_cal), "labels_used": False, "gradient_steps": 0,
            "ap": res, "layers": layers, **extra, "seconds": round(time.time() - t_start, 1)}
    json.dump(meta, open(f"{a.out_dir}/runs/{tag}.json", "w"), indent=1)
    open(f"{a.out_dir}/runs/{tag}.log", "w").write("\n".join(lines) + "\n")
    print(f"saved {a.out_dir}/runs/{tag}.json/.log")


if __name__ == "__main__":
    main()
