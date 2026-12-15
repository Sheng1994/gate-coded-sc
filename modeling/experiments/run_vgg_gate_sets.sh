#!/bin/sh
# Gate-set size sweep on the converted VGG16 (all streams 16): one layer_recon conversion per set (conversion script's
# GATE_SETS).  About 13 min each on the M4 GPU.  The all-16-gate reference is results/vgg_stream_lengths/runs/L16_regression.
#   sh experiments/run_vgg_gate_sets.sh
cd "$(dirname "$0")/.." || exit 1
OUT=results/vgg_gate_sets/runs
mkdir -p $OUT
for G in c9 c7 c5 c5x t3 r3 b2; do
  [ -f $OUT/G$G.json ] && { echo "skip $G"; continue; }
  ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method layer_recon --gate_set $G --tag G$G \
    --out_dir $OUT > $OUT/G$G.stdout 2>&1
  echo "$G: $(tail -5 $OUT/G$G.stdout | head -1)"
done
