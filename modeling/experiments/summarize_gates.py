"""One table: deployed accuracy and bitstream curves of the gate networks vs Baseline B (faithful two-RNG)."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = "results/gates"
rows = [
    ("B: 8-bit weights, 2-RNG SC", "results/mnist_B_h256_s0.json", "results/mnist_B_h256_s0_frasser_streams.json", "acc"),
    ("gates, independent source", f"{R}/mnist_Gind_h256_s0_hft3_is0.3_lr0.02.json", f"{R}/mnist_Gind_h256_s0_hft3_is0.3_lr0.02_streams.json", "hard"),
    ("gates, shared source", f"{R}/mnist_Gshr_h256_s0_hft3_is0.3_lr0.02.json", f"{R}/mnist_Gshr_h256_s0_hft3_is0.3_lr0.02_streams.json", "hard"),
    ("gates, mix", f"{R}/mnist_Gmix_h256_s0_hft3_is0.3_lr0.02.json", f"{R}/mnist_Gmix_h256_s0_hft3_is0.3_lr0.02_streams.json", "hard"),
]
Ls = ["16", "64", "256", "1024"]
for rng in ["iid", "lds", "lfsr"]:
    print(f"\n=== rng = {rng}   (accuracy on the same 2000 test images; 'full' = full 10k test set, analytic)")
    print(f"{'model':30s} {'full':>7s} {'2k-an':>6s} " + " ".join(f"L={L:>4s}" for L in Ls))
    for name, tj, sj, key in rows:
        try:
            t, s = json.load(open(tj)), json.load(open(sj))
        except FileNotFoundError as e:
            print(f"{name:30s}  missing {e.filename}"); continue
        full = t["epochs"][-1]["val_acc_hard" if key == "hard" else "val_acc"] * 100
        an = s.get("analytic_hard_acc", s.get("analytic_acc")) * 100
        c = s["curves"].get(rng, {})
        print(f"{name:30s} {full:6.2f}% {an:5.1f}% " + " ".join(f"{c[L]['acc']*100:6.1f}" if L in c else "     -" for L in Ls))
