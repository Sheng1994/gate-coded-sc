#!/bin/sh
# Real conversions of the per-layer stream-length candidates picked from results/vgg_stream_lengths/scan.log
# (greedy path on test_a; exact_test_b is the unbiased number).  About 25 min each on the M4 GPU (MPS).
#   sh experiments/run_vgg_stream_lengths.sh
cd "$(dirname "$0")/.." || exit 1
OUT=results/vgg_stream_lengths/runs
mkdir -p $OUT
for Ls in \
  16,16,16,8,16,8,8,8,8,8,16,16,16,16,16,16 \
  16,4,8,8,16,4,8,8,8,8,16,16,16,16,16,16 \
  16,4,8,4,8,4,4,8,8,8,16,16,16,16,16,16 \
  16,4,4,4,4,4,4,8,8,8,16,16,16,16,16,16 \
  16,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8
do
  tag=L$(echo $Ls | tr , -)
  [ -f $OUT/$tag.json ] && { echo "skip $tag"; continue; }
  ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method layer_recon --stream_lengths $Ls --tag $tag \
    --out_dir $OUT > $OUT/$tag.stdout 2>&1
  tail -4 $OUT/$tag.stdout | head -2
done
