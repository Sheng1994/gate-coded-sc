"""Gate-set size sweep on VGG16 (results/vgg_gate_sets/runs, from experiments/run_vgg_gate_sets.sh): accuracy, stored bits
per gate (fixed-width code and the entropy of the gate histogram), DDR gate traffic and throughput from
experiments/vgg_stream_length_cost.py (v7b, and the widened RTL with input 16 / other streams 8).

    ../.venv/bin/python experiments/summarize_vgg_gate_sets.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from experiments.vgg_stream_length_cost import model as cost, MHZ  # noqa: E402

D = "results/vgg_gate_sets"
NAMES = {"L16_regression": ("all 16", 16), "Gc9": ("c9: all 9 classes", 9), "Gc7": ("c7: no XOR/XNOR", 7),
         "Gc5x": ("c5x: 0, +-x, +-ReLU(x)", 5), "Gc5": ("c5: 0, +-ReLU(+-x)", 5), "Gt3": ("t3: 0, +-x (ternary)", 3),
         "Gr3": ("r3: 0, +-ReLU(x)", 3), "Gb2": ("b2: +-x (binary)", 2)}
LS8 = [16] + [8] * 15


def main():
    files = ["results/vgg_stream_lengths/runs/L16_regression.json"] + sorted(glob.glob(os.path.join(D, "runs", "G*.json")))
    rows = []
    for f in files:
        m = json.load(open(f))
        name, n = NAMES[m["tag"]]
        bits = math.ceil(math.log2(n)) if n > 1 else 0
        H = -sum(p * math.log2(p) for p in m["gate_usage"].values() if p > 0)
        a = m["accuracy"]
        rows.append(dict(tag=m["tag"], name=name, n=n, bits=bits, entropy=H, exact=100 * a["exact"],
                         test_b=100 * a["exact_test_b"], v7b=MHZ * 1e6 / cost([16] * 16, gate_bits=bits)["cycles"],
                         wide=MHZ * 1e6 / cost(LS8, W=4, T=4, gate_bits=bits)["cycles"],
                         ddr=cost([16] * 16, gate_bits=bits)["ddr_mb"]))
    rows.sort(key=lambda r: (-r["n"], -r["exact"]))
    print(f"{'set':26s} {'gates':>5s} {'bits':>4s} {'H':>5s} {'exact':>6s} {'test_b':>6s} {'DDR MB/img':>10s} {'v7b img/s':>9s} {'16/8 W=T=4':>10s}")
    for r in rows:
        print(f"{r['name']:26s} {r['n']:5d} {r['bits']:4d} {r['entropy']:5.2f} {r['exact']:6.2f} {r['test_b']:6.2f} "
              f"{r['ddr']:10.2f} {r['v7b']:9.1f} {r['wide']:10.1f}")
    json.dump(rows, open(os.path.join(D, "summary.json"), "w"), indent=1)

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#898781", "xtick.color": "#898781", "ytick.color": "#898781",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ok = [r for r in rows if r["exact"] > 50]
    ax.scatter([r["bits"] for r in ok], [r["exact"] for r in ok], color="#2a78d6", s=18, zorder=3)
    for r in ok:
        ax.annotate(r["name"].split(":")[0], (r["bits"], r["exact"]), textcoords="offset points", xytext=(5, 3 if r["tag"] == "Gc9" else -6),
                    fontsize=6.5, color="#52514e")
    front = sorted({r["bits"]: max(x["exact"] for x in ok if x["bits"] == r["bits"]) for r in ok}.items())
    ax.plot([b for b, _ in front], [v for _, v in front], color="#2a78d6", lw=1.2)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("bits per stored gate (fixed-width code)")
    ax.set_ylabel("CIFAR-10 accuracy (%, 10k test)")
    ax.set_title("VGG16: gate-set size (r3 collapses to 10%, not shown)", fontsize=8, color="#0b0b0b", loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(D, f"gate_sets.{ext}"), dpi=200)
    print("wrote", os.path.join(D, "gate_sets.pdf"))


if __name__ == "__main__":
    main()
