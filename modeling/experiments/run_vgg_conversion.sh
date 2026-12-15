#!/usr/bin/env bash
# FP32 VGG16-BN (CIFAR-10) -> hard CPC VGG16: method matrix and calibration-size ablation.
#   cd cpsnn/modeling && bash experiments/run_vgg_conversion.sh [matrix|ablation|all]
# M4 MPS: matrix ~30 min (layer_recon ~10 min a row), ablation ~30 min.  No FP weight is trained; no labels are loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
OUT=${OUT:-results/vgg_conversion/runs}
what=${1:-all}
run() { $PY experiments/convert_fp_vgg16_to_cpc.py --out_dir "$OUT" "$@" | grep -v "scale iter\|recon iter"; }

if [[ $what == matrix || $what == all ]]; then
  run --tag B_nearest --method nearest
  run --tag C_activation_aware --method activation_aware
  run --tag D_aa_channel_scale --method activation_aware --channel_scale --progressive_conversion
  run --tag E_layer_recon --method layer_recon --progressive_conversion
  run --tag E2_layer_recon_layer_range --method layer_recon --act_range layer
fi
if [[ $what == ablation || $what == all ]]; then
  for n in 256 512 1024 2048; do
    run --tag abl_E_n$n --method layer_recon --calib_samples $n --n_bit 0
  done
fi
