"""Collect results/lenet_conversion/runs/*.json into
    results/lenet_conversion_summary.{csv,json}          the method matrix (+ progressive and ablation in the json)
    results/lenet_conversion_calib_ablation.csv          accuracy vs number of calibration images
    results/lenet_conversion/summary.md                  all tables
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, csv, glob, json, statistics

p = argparse.ArgumentParser()
p.add_argument("--runs", default="results/lenet_conversion/runs")
p.add_argument("--out", default="results")
a = p.parse_args()
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.runs, "*.json")))}
MAIN = [("B0", "nearest, s = 1", "B0_nearest_s1"), ("B", "nearest, per-layer scale", "B_nearest"),
        ("C", "activation-aware", "C_activation_aware"), ("D", "+ channel scale", "D_aa_channel_scale"),
        ("E", "layer reconstruction", "E_layer_recon"), ("F", "+ activation calibration", "F_layer_recon_act_calib"),
        ("G", "soft recon 100 steps, lr 1e-3", "G_soft_recon_100"), ("H", "soft recon 300 steps, lr 1e-3", "H_soft_recon_300"),
        ("G2", "soft recon 100 steps, lr 5e-2", "G2_soft_recon_100_lr5e-2"),
        ("H2", "soft recon 300 steps, lr 5e-2", "H2_soft_recon_300_lr5e-2")]
ACC = ["mapped_soft", "cpc_hard", "cpc_hard_q", "exact", "deploy"]
pc = lambda v: "" if v is None else f"{100 * v:.2f}"

any_run = next(iter(runs.values()))
fp32, fp32q = any_run["accuracy"]["fp32"], any_run["accuracy"]["fp32_act_q"]
rows = [{"key": "A", "method": "FP32 teacher", "calibration_images": "-", "labels": "-", "gradient_steps_per_layer": "-",
         "fp32_act_q": fp32q, **{k: None for k in ACC}, "accuracy": fp32}]
for key, name, tag in MAIN:
    if tag not in runs:
        continue
    r = runs[tag]
    acc = r["accuracy"]
    row = {"key": key, "method": name, "calibration_images": r["calibration_images_used"], "labels": "No",
           "gradient_steps_per_layer": r["args"]["recon_steps"] if r["args"]["method"] == "soft_recon" else 0,
           "fp32_act_q": acc["fp32_act_q"], **{k: acc.get(k) for k in ACC}, "accuracy": acc["deploy"] or acc["exact"],
           "exact_vs_deploy_mismatches": r["consistency"]["exact_vs_deploy_values"],
           "values_compared": r["consistency"]["values_compared"],
           "hardq_vs_exact_prediction_mismatches": r["consistency"]["hardq_vs_exact_predictions"],
           "hardq_vs_exact_level_mismatches": r["consistency"]["hardq_vs_exact_levels"]}
    for L in r["layers"]:
        row[f"nmse_z_{L['layer']}"] = L["nmse_z"]
    rows.append(row)

abl = {}
for tag, r in runs.items():
    if tag.startswith("abl_"):
        _, m, n, s = tag.split("_")
        abl.setdefault(m, {}).setdefault(int(n[1:]), []).append(r["accuracy"]["exact"])
abl_rows = []
for m, name in (("C", "activation-aware"), ("D", "+ channel scale"), ("E", "layer reconstruction")):
    for n in sorted(abl.get(m, {})):
        v = abl[m][n]
        abl_rows.append({"method": name, "calibration_images": n, "seeds": len(v), "mean": statistics.mean(v),
                         "std": statistics.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)})

prog = {k: runs[t]["progressive"] for k, _, t in MAIN if t in runs and runs[t].get("progressive")}

os.makedirs(os.path.join(a.out, "lenet_conversion"), exist_ok=True)
cols = ["key", "method", "calibration_images", "labels", "gradient_steps_per_layer", "fp32_act_q", *ACC, "accuracy",
        "exact_vs_deploy_mismatches", "values_compared", "hardq_vs_exact_prediction_mismatches",
        "hardq_vs_exact_level_mismatches", *[f"nmse_z_{n}" for n in ("C1", "C3", "C5", "F6", "OUT")]]
with open(os.path.join(a.out, "lenet_conversion_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(a.out, "lenet_conversion_calib_ablation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, ["method", "calibration_images", "seeds", "mean", "std", "min", "max"])
    w.writeheader()
    w.writerows(abl_rows)
json.dump({"fp32": fp32, "fp32_act_q": fp32q, "matrix": rows, "progressive": prog, "calibration_ablation": abl_rows,
           "act_scale": {t: runs[t]["act_scale"] for _, _, t in MAIN if t in runs}},
          open(os.path.join(a.out, "lenet_conversion_summary.json"), "w"), indent=1)

md = ["# FP32 LeNet-5 -> hard CPC LeNet-5, post-training conversion (MNIST test, 10,000 images)", "",
      "`accuracy` = deploy (clock-by-clock hardware, de Bruijn sequence) where run, else exact integer inference.", "",
      "| | Method | Calib. images | Labels | Grad. steps / layer | mapped-soft | hard | hard-q | exact | deploy | exact vs deploy mismatches |",
      "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
for r in rows:
    md.append(f"| {r['key']} | {r['method']} | {r['calibration_images']} | {r['labels']} | {r['gradient_steps_per_layer']} | "
              f"{pc(r['mapped_soft'])} | {pc(r['cpc_hard'])} | {pc(r['cpc_hard_q'])} | {pc(r['exact'])} | "
              f"{pc(r['deploy']) if r['key'] != 'A' else pc(r['accuracy'])} | "
              f"{r.get('exact_vs_deploy_mismatches', '')}{' / ' + format(r['values_compared'], ',') if r.get('values_compared') else ''} |")
md += ["", f"FP32 with its input and activations on the 17 levels (weights untouched): {pc(fp32q)}%", "",
       "## Layer reconstruction error (z-space nMSE, calibration images)", "",
       "| | " + " | ".join(("C1", "C3", "C5", "F6", "OUT")) + " |", "|---|--:|--:|--:|--:|--:|"]
for r in rows[1:]:
    md.append(f"| {r['key']} | " + " | ".join(f"{r.get(f'nmse_z_{n}', float('nan')):.4f}" for n in ("C1", "C3", "C5", "F6", "OUT")) + " |")
for k, pr in prog.items():
    md += ["", f"## Progressive conversion, method {k}", "", "| Converted layers | Accuracy | layer nMSE_z |", "|---|--:|--:|"]
    base = pr[0]["accuracy"]
    for e in pr:
        md.append(f"| {e['converted']} | {pc(e['accuracy'])} ({100 * (e['accuracy'] - base):+.2f}) | "
                  f"{'' if 'nmse_z' not in e else format(e['nmse_z'], '.4f')} |")
if abl_rows:
    md += ["", "## Calibration images (exact integer accuracy, mean ± std over seeds)", "",
           "| Calibration images | " + " | ".join(dict.fromkeys(r["method"] for r in abl_rows)) + " |",
           "|--:|" + "--:|" * len(dict.fromkeys(r["method"] for r in abl_rows))]
    for n in sorted({r["calibration_images"] for r in abl_rows}):
        cells = [f"{100 * r['mean']:.2f} ± {100 * r['std']:.2f}" for r in abl_rows if r["calibration_images"] == n]
        md.append(f"| {n} | " + " | ".join(cells) + " |")
open(os.path.join(a.out, "lenet_conversion", "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
