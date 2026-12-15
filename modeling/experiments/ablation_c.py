"""Ablations 1-4 (Stage 16) as a batch driver.  Each entry = extra CLI args for train_mnist.py.
Prints the commands; pass --run to execute sequentially."""
import argparse, subprocess, sys
ABLATIONS = {
    "abl1_W_only":        "--model B",
    "abl1_W_plus_C":      "--model D",
    "abl2_continuous_C":  "--model D",
    "abl2_ternary_C":     "--model E",
    "abl2_ternary_reg":   "--model D --reg_ternary 1e-4",
    "abl3_positive_only": "--model D --positive",
    "abl3_full_range":    "--model D",
    "abl4_xnor_only":     "--model D",
    "abl4_multi_gate":    "--model F",
    "baseline_A":         "--model A",
    "model_C_similarity": "--model C",
}
p = argparse.ArgumentParser(); p.add_argument("--run", action="store_true"); p.add_argument("--extra", default="--epochs 10")
a = p.parse_args()
for name, flags in ABLATIONS.items():
    cmd = f"{sys.executable} experiments/train_mnist.py {flags} {a.extra}"
    print(name, "::", cmd)
    if a.run:
        subprocess.run(cmd, shell=True, check=True)
