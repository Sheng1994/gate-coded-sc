"""Accuracy vs bit-flip rate, one panel per fault site, from fault_injection.py's sweep.json.

    ../.venv/bin/python experiments/plot_fault_injection.py results/fault_injection/vgg
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC, BIN, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#898781"
AQUA, VIOLET, YELLOW = "#1baf7a", "#4a3aa7", "#eda100"
PROTECT = [("sc", "param", "Gate memory, unprotected", SC, "-"),
           ("sc", "param_raw+mean", "+ known-p threshold offset", SC, "--"),
           ("sc", "param_parity", "Parity, erase to FALSE (+25%)", YELLOW, "-"),
           ("sc", "param_secded", "SEC-DED (72,64) (+12.5%)", AQUA, "-"),
           ("sc", "param_secded+mean", "SEC-DED + threshold offset", AQUA, "--"),
           ("sc", "param_h74", "Hamming (7,4) (+75%)", VIOLET, "-"),
           ("int8", "param", "INT8 weights, unprotected", BIN, "-")]
PANELS = [
    ("(a) Datapath: synapse output", [("sc", "stream", "SC stream (16 b/syn)", SC, "-"),
                                      ("sc", "stream_comp", "SC stream, thresholds shifted", SC, "--"),
                                      ("tern", "pp", "Binary partial product (6 b/syn)", BIN, "-")]),
    ("(b) Datapath: operand read", [("sc", "b2s", "SC operand stream (16 b)", SC, "-"),
                                    ("tern", "read", "Binary level word (5 b)", BIN, "-")]),
    ("(c) Activation memory", [("sc", "act", "CPSNN level word (5 b)", SC, "-"),
                               ("int8", "act", "INT8 activation (8 b)", BIN, "-")]),
    ("(d) Parameter memory (static)", [("sc", "param", "Gate number (4 b)", SC, "-"),
                                       ("int8", "param", "INT8 weight (8 b)", BIN, "-")]),
]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/fault_injection/lenet")
    d = json.load(open(os.path.join(out, "sweep.json")))
    rows, clean = d["rows"], d["meta"]["clean"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    for ax, (title, series) in zip(axes, PANELS):
        for design, site, label, color, ls in series:
            r = sorted((r for r in rows if r["design"] == design and r["site"] == site), key=lambda r: r["p"])
            if not r:
                continue
            ax.plot([x["p"] for x in r], [100 * x["mean"] for x in r], ls, color=color, lw=1.5, marker="o", ms=3,
                    label=label)
        for design in {s[0] for s in series}:
            ax.axhline(100 * clean[design], color=MUTED, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("bit-flip probability p")
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
        ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0, 0.42))
    dataset = {"lenet": "MNIST", "vgg": "CIFAR-10"}.get(d["meta"].get("model", "lenet"), "")
    axes[0].set_ylabel(f"{dataset} accuracy (%)")
    axes[0].set_ylim(0, 100)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fault_sweep.{ext}"), dpi=200)
    print("wrote", os.path.join(out, "fault_sweep.pdf"))

    if not any(r["site"] == "param_h74" for r in rows):
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for design, site, label, color, ls in PROTECT:
        r = sorted((r for r in rows if r["design"] == design and r["site"] == site), key=lambda r: r["p"])
        if r:
            ax.plot([x["p"] for x in r], [100 * x["mean"] for x in r], ls, color=color, lw=1.5, marker="o", ms=3,
                    label=label)
    for design in ("sc", "int8"):
        ax.axhline(100 * clean[design], color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(left=8e-5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("bit-flip probability p (per stored bit, check bits included)")
    ax.set_ylabel(f"{dataset} accuracy (%)")
    ax.set_title("Gate-memory protection (static faults)", fontsize=8, color=INK, loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fault_param_protect.{ext}"), dpi=200)
    print("wrote", os.path.join(out, "fault_param_protect.pdf"))


if __name__ == "__main__":
    main()
