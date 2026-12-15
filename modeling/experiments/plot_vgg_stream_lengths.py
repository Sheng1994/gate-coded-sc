"""Accuracy vs throughput of the per-layer stream-length choices: the ceiling path of scan_vgg_stream_lengths.py and
the converted networks in results/vgg_stream_lengths/runs (exact accuracy on test_b, the half the search never saw).
Throughput from experiments/vgg_stream_length_cost.py on the hardware the scan used (W = T = 4, B = 2).

    ../.venv/bin/python experiments/plot_vgg_stream_lengths.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from experiments.vgg_stream_length_cost import model as cost, MHZ  # noqa: E402

D = "results/vgg_stream_lengths"
SC, UNI, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#898781"


def main():
    scan = json.load(open(os.path.join(D, "scan.json")))
    hw = dict(B=scan["args"]["B"], W=scan["args"]["W"], T=scan["args"]["T"])
    ips = lambda Ls: MHZ * 1e6 / cost(Ls, **hw)["cycles"]
    runs = []
    for f in sorted(glob.glob(os.path.join(D, "runs", "*.json"))):
        m = json.load(open(f))
        Ls = m.get("stream_lengths") or [16] * 16
        runs.append(dict(Ls=Ls, ips=ips(Ls), a=100 * m["accuracy"]["exact_test_a"], b=100 * m["accuracy"]["exact_test_b"],
                         ceil=100 * m["accuracy"]["fp32_act_q"], v7b=MHZ * 1e6 / cost(Ls)["cycles"]))
    runs.sort(key=lambda r: r["ips"])

    print(f"{'Ls (inputs of conv0..OUT)':52s} {'img/s':>6s} {'v7b':>6s} {'ceiling':>7s} {'test_a':>7s} {'test_b':>7s}")
    for r in runs:
        print(f"{'-'.join(map(str, r['Ls'])):52s} {r['ips']:6.1f} {r['v7b']:6.1f} {r['ceil']:7.2f} {r['a']:7.2f} {r['b']:7.2f}")

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    path = scan["path"]
    ax.plot([ips(p["Ls"]) for p in path], [p["ceiling"] for p in path], "--", color=MUTED, lw=1.2, marker="o", ms=2.5,
            label="FP32 ceiling on the chosen levels (test_a, search)")
    per = [r for r in runs if len(set(r["Ls"][1:])) > 1 or set(r["Ls"]) == {16}]
    uni = [r for r in runs if r not in per]
    ax.plot([r["ips"] for r in per], [r["b"] for r in per], "-", color=SC, lw=1.5, marker="o", ms=4,
            label="Converted, per-layer lengths (test_b)")
    if uni:
        ax.plot([r["ips"] for r in uni], [r["b"] for r in uni], "s", color=UNI, ms=5,
                label="Converted, input 16 / all others 8 (test_b)")
    ax.set_xlabel("throughput (img/s, 142.857 MHz, 4 gate words + 4 thresholds / clock)")
    ax.set_ylabel("CIFAR-10 accuracy (%)")
    ax.set_title("VGG16: stream length per layer", fontsize=8, color=INK, loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(D, f"pareto.{ext}"), dpi=200)
    print("wrote", os.path.join(D, "pareto.pdf"))


if __name__ == "__main__":
    main()
