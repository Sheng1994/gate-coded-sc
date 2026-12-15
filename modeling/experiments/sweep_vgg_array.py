"""Array-size sweep of the VGG16 engine on the XC7Z020: rows P (output channels per tile; the 256 lanes are fixed by the
16-channel activation word), batch B, bits per stored gate, and the stream-length / RTL mode.  Throughput from the
board-calibrated cycle model (experiments/vgg_stream_length_cost.py); resources from the linear model below;
accuracy from the converted networks (results/vgg_gate_sets, results/vgg_stream_lengths).

Resource model: a straight line through the post-route OOC runs of cpsnn_vgg_axil_top at P = 16 and 32
(vgg_hardware/eval/run_array_ooc.sh, artifacts/reports/ooc_array_P*_20260925_004738, 142.857 MHz, both met timing):
  LUT 14,828 / 27,302, LUTRAM 3,065 / 6,009, FF 17,996 / 29,256, BRAM36 92 / 124  ->  per row 779.6 LUT (of which
  184 LUTRAM), 703.8 FF, 2 BRAM36 of gate buffer (x bits / 4); fixed 2,354 LUT, 121 LUTRAM, 6,736 FF; activations
  30 BRAM36 per image of the batch.  The P = 64 synthesis (BRAM full, part of the gate buffer spilled to LUTRAM) has
  an engine of 49,854 LUT against 25,221 at P = 32, the same slope.  The part has 140 BRAM36, 53,200 LUT
  (17,400 SLICEM), 106,400 FF; 'fits' asks BRAM <= 140, LUT <= 85% and LUTRAM <= 17,400.  The widened RTL's extra
  gate-write and threshold logic is not in the line.

    ../.venv/bin/python experiments/sweep_vgg_array.py          # table + results/vgg_array/{sweep.json,pareto.pdf}
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from experiments.vgg_stream_length_cost import model as cost, MHZ  # noqa: E402

ROW = dict(lut=779.6, lutram=184, ff=703.75)
FIXED = dict(lut=2354, lutram=121, ff=6736)
CHIP = dict(lut=53200, lutram=17400, ff=106400, bram=140)
# test-set accuracy (10k) of the converted networks; 'wide' = input 16, other streams 8
ACC = {("v7b", 4): 91.35, ("v7b", 3): 91.55, ("v7b", 2): 91.02, ("wide", 4): 90.90}
MODES = {"v7b": dict(Ls=[16] * 16, W=1, T=1), "wide": dict(Ls=[16] + [8] * 15, W=4, T=4)}


def resources(P, B, bits):
    r = {k: round(FIXED[k] + ROW[k] * P) for k in ROW}
    r["bram"] = 2 * P * bits / 4 + 30 * B
    return r


def main():
    rows = []
    for mode, m in MODES.items():
        for P in (16, 32, 64):
            for B in (1, 2, 4):
                for bits in (4, 3, 2):
                    r = cost(m["Ls"], B=B, W=m["W"], T=m["T"], gate_bits=bits, P=P)
                    res = resources(P, B, bits)
                    fits = "yes" if (res["bram"] <= CHIP["bram"] and res["lutram"] <= CHIP["lutram"]
                                     and res["lut"] <= 0.85 * CHIP["lut"]) else "no"
                    ddr_layers = sum(x["bound"] == "DDR" for x in r["rows"])
                    rows.append(dict(mode=mode, P=P, B=B, bits=bits, img_s=r["img_s"], ddr_bound_layers=ddr_layers,
                                     acc=ACC.get((mode, bits)), fits=fits, **res))
    os.makedirs("results/vgg_array", exist_ok=True)
    json.dump(rows, open("results/vgg_array/sweep.json", "w"), indent=1)
    print(f"{'mode':5s} {'P':>3s} {'B':>2s} {'bits':>4s} {'img/s':>6s} {'DDRlyr':>6s} {'LUT':>7s} {'LUTRAM':>6s} "
          f"{'FF':>6s} {'BRAM':>5s} {'fits':>4s} {'acc':>6s}")
    for r in rows:
        acc = f"{r['acc']:.2f}" if r["acc"] else "  est."
        print(f"{r['mode']:5s} {r['P']:3d} {r['B']:2d} {r['bits']:4d} {r['img_s']:6.1f} {r['ddr_bound_layers']:6d} "
              f"{r['lut']:7,d} {r['lutram']:6,d} {r['ff']:6,d} {r['bram']:5.0f} "
              f"{r['fits']:>4s} {acc:>6s}")

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#898781", "xtick.color": "#898781", "ytick.color": "#898781",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    style = {("v7b", 4): ("#2a78d6", "o"), ("v7b", 2): ("#1baf7a", "o"), ("wide", 4): ("#eb6834", "s"),
             ("wide", 2): ("#4a3aa7", "s")}
    labels = {("v7b", 4): "v7b RTL, 4-bit gates", ("v7b", 2): "v7b RTL, 2-bit (ternary) gates",
              ("wide", 4): "widened RTL, L 16/8, 4-bit gates", ("wide", 2): "widened RTL, L 16/8, 2-bit gates"}
    for key, (color, mk) in style.items():
        pts = sorted((r for r in rows if (r["mode"], r["bits"]) == key and r["B"] == 2), key=lambda r: r["P"])
        ax.plot([r["lut"] / 1000 for r in pts], [r["img_s"] for r in pts], "-", color=color, lw=1.2)
        for r in pts:
            ax.plot(r["lut"] / 1000, r["img_s"], mk, color=color, ms=5,
                    mfc=color if r["fits"] == "yes" else "white")
            if key == ("v7b", 4):
                ax.annotate(f"P={r['P']}", (r["lut"] / 1000, r["img_s"]), textcoords="offset points",
                            xytext=(4, -9), fontsize=6.5, color="#52514e")
        ax.plot([], [], "-" + mk, color=color, ms=5, label=labels[key])
    ax.axvline(0.85 * CHIP["lut"] / 1000, color="#898781", lw=0.6, ls=":")
    ax.set_xlabel("LUTs (k, fit to post-route P = 16 / 32; dotted: 85% of XC7Z020)")
    ax.set_ylabel("throughput (img/s, B = 2, 142.857 MHz)")
    ax.set_title("VGG16 engine: array rows P (hollow = does not fit the XC7Z020)", fontsize=8, color="#0b0b0b", loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"results/vgg_array/pareto.{ext}", dpi=200)
    print("wrote results/vgg_array/pareto.pdf")


if __name__ == "__main__":
    main()
