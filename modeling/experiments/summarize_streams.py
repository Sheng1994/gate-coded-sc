"""Random-source arrangement sweep, LeNet-5 and VGG16: accuracy (exact integer model, 10k test) and mean per-layer
reconstruction error nMSE_z of every run in results/{lenet,vgg}_conversion/streams (conversion/lenet_streams.py kinds),
plus the deployed correlated baseline.  Hardware cost of R per layer: correlated = NOT s[3], tapK = s[K] (a wire),
db_lfsr / lfsr_lfsr = one more 4-bit LFSR and a comparator.

    ../.venv/bin/python experiments/summarize_streams.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, json, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NETS = {"LeNet-5 / MNIST": ("results/lenet_conversion/streams", "layer_recon_n1024"),
        "VGG16 / CIFAR-10": ("results/vgg_conversion/streams", "layer_recon_n4096")}
BASE_VGG = "results/vgg_stream_lengths/runs/L16_regression.json"      # correlated, same code as the stream runs
COST = {"correlated": "NOT s[3] (deployed)", "tap0": "s[0] (wire)", "tap1": "s[1] (wire)", "tap2": "s[2] (wire)",
        "db_lfsr": "+4-bit LFSR / layer", "lfsr_lfsr": "+4-bit LFSR / layer, A = LFSR", "ideal": "limit (float only)"}
ORDER = ["correlated", "tap2", "tap1", "tap0", "db_lfsr", "lfsr_lfsr", "ideal"]


def kind_of(m):
    return (m.get("streams") or {}).get("kind") or m["args"].get("streams", "correlated")


def main():
    table = {}
    for net, (d, prefix) in NETS.items():
        files = sorted(glob.glob(os.path.join(d, f"{prefix}*.json")))
        if net.startswith("VGG") and os.path.exists(BASE_VGG):
            files.append(BASE_VGG)
        runs = collections.defaultdict(list)
        for f in files:
            m = json.load(open(f))
            k = kind_of(m)
            acc = m["accuracy"].get("exact") or m["accuracy"]["cpc_hard_q"]          # ideal: float only
            nm = [l["nmse_z"] for l in m["layers"]]
            runs[k].append(dict(acc=100 * acc, nmse=sum(nm) / len(nm), seed=m["args"].get("stream_seed", 0)))
        table[net] = runs
        print(f"\n{net}")
        print(f"  {'arrangement':11s} {'R hardware':30s} {'runs':>4s} {'acc mean':>8s} {'min-max':>13s} {'mean nMSE_z':>11s}")
        for k in ORDER:
            if k not in runs:
                continue
            a = [r["acc"] for r in runs[k]]
            n = sum(r["nmse"] for r in runs[k]) / len(runs[k])
            print(f"  {k:11s} {COST[k]:30s} {len(a):4d} {sum(a) / len(a):8.2f} {min(a):6.2f}-{max(a):6.2f} {n:11.4f}")
    json.dump({n: dict(r) for n, r in table.items()}, open("results/streams_summary.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#898781", "xtick.color": "#898781", "ytick.color": "#898781",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, (net, runs) in zip(axes, table.items()):
        ks = [k for k in ORDER if k in runs]
        for i, k in enumerate(ks):
            a = [r["acc"] for r in runs[k]]
            color = "#2a78d6" if k.startswith("tap") else "#eb6834" if k.endswith("lfsr") else "#898781"
            ax.scatter([i] * len(a), a, color=color, s=14, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [sum(a) / len(a)] * 2, color=color, lw=1.5)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks, rotation=30, fontsize=7)
        ax.set_title(net, fontsize=8, color="#0b0b0b", loc="left")
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    axes[0].set_ylabel("test accuracy (%, exact integer model)")
    fig.tight_layout()
    fig.savefig("results/streams_sweep.pdf")
    fig.savefig("results/streams_sweep.png", dpi=200)
    print("wrote results/streams_sweep.pdf")


if __name__ == "__main__":
    main()
