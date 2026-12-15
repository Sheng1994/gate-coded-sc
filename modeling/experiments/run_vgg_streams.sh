#!/bin/sh
# Random-source arrangements on the converted VGG16 (conversion/lenet_streams.py kinds): same conversion as
# results/vgg_conversion/runs/E_layer_recon, only each layer's gate table changes.  15-25 min each on the M4 GPU.
#   sh experiments/run_vgg_streams.sh
cd "$(dirname "$0")/.." || exit 1
OUT=results/vgg_conversion/streams
for run in tap0:0 tap1:0 tap2:0 db_lfsr:1 db_lfsr:2 lfsr_lfsr:0; do
  k=${run%%:*}; s=${run##*:}
  tag=layer_recon_n4096_${k}_s${s}
  [ -f $OUT/$tag.json ] && { echo "skip $tag"; continue; }
  ../.venv/bin/python experiments/convert_fp_vgg16_to_cpc.py --method layer_recon --calib_samples 4096 \
    --streams $k --stream_seed $s --tag $tag --out_dir $OUT > $OUT/_stdout_${k}_s${s}.txt 2>&1
  echo "$tag: $(grep -E '^  fp32_native' $OUT/_stdout_${k}_s${s}.txt)"
done
