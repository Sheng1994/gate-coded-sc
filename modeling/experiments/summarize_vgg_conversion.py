"""Collect results/vgg_conversion/runs/*.json into results/vgg_conversion_summary.{csv,json} and
results/vgg_conversion/summary.md."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, csv, glob, json

p = argparse.ArgumentParser()
p.add_argument("--runs", default="results/vgg_conversion/runs")
p.add_argument("--out", default="results")
a = p.parse_args()
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.runs, "*.json")))}
if not runs:
    sys.exit("no runs")
ACC = ["fp32_native", "fp32", "fp32_input_q", "fp32_act_q", "cpc_hard", "cpc_hard_q", "exact"]
rows = []
for tag, r in runs.items():
    row = {"tag": tag, "method": r["args"]["method"], "calibration_images": r["calibration_images_used"], "labels": "No",
           "gradient_steps": 0, **{k: r["accuracy"].get(k) for k in ACC}, **r["consistency"]}
    for L in r["layers"]:
        row[f"nmse_{L['layer']}"] = L["nmse_z"]
        row[f"holdout_{L['layer']}"] = L["holdout_nmse_z"]
    rows.append(row)
cols = list(dict.fromkeys(k for r in rows for k in r))
os.makedirs(os.path.join(a.out, "vgg_conversion"), exist_ok=True)
with open(os.path.join(a.out, "vgg_conversion_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    w.writerows(rows)
json.dump({"runs": rows, "progressive": {t: r["progressive"] for t, r in runs.items() if r.get("progressive")}},
          open(os.path.join(a.out, "vgg_conversion_summary.json"), "w"), indent=1)
pc = lambda v: "" if v is None else f"{100 * v:.2f}"
md = ["# FP32 VGG16-BN -> hard CPC VGG16 (CIFAR-10 test, 10,000 images)", "",
      "| Run | Calib. images | FP32 | FP32 act-q | hard | hard-q | exact | hard-q vs exact pred. mismatches |",
      "|---|--:|--:|--:|--:|--:|--:|--:|"]
for r in rows:
    md.append(f"| {r['tag']} | {r['calibration_images']} | {pc(r['fp32'])} | {pc(r['fp32_act_q'])} | {pc(r['cpc_hard'])} | "
              f"{pc(r['cpc_hard_q'])} | {pc(r['exact'])} | {r.get('hardq_vs_exact_predictions')} |")
for t, pr in ((t, r["progressive"]) for t, r in runs.items() if r.get("progressive")):
    md += ["", f"## Progressive conversion, {t}", "", "| Converted | Accuracy | layer nMSE_z |", "|---|--:|--:|"]
    for e in pr:
        md.append(f"| {e['converted']} | {pc(e['accuracy'])} | {'' if 'nmse_z' not in e else format(e['nmse_z'], '.4f')} |")
open(os.path.join(a.out, "vgg_conversion", "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
