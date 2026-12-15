#!/usr/bin/env bash
# FP32 LeNet-5 -> hard CPC LeNet-5: the experiment matrix (A-H) and the calibration-size ablation.
#   cd cpsnn/modeling && bash experiments/run_lenet_conversion.sh [matrix|ablation|all]
# Cost on an M-series Mac (CPU): matrix ~15 min (deploy = clock-by-clock hardware on all 10k test images, ~90 s a row),
# ablation ~35 min (63 conversions, exact integer inference only).  No FP weight is trained; labels are never loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
OUT=${OUT:-results/lenet_conversion/runs}
what=${1:-all}
run() { $PY experiments/convert_fp_lenet_to_cpc.py --out_dir "$OUT" "$@" | grep -v "hist%"; }

if [[ $what == matrix || $what == all ]]; then
  run --tag B0_nearest_s1 --method nearest --nearest_scale one
  run --tag B_nearest --method nearest --nearest_scale layer
  run --tag C_activation_aware --method activation_aware --progressive_conversion
  run --tag D_aa_channel_scale --method activation_aware --channel_scale --progressive_conversion
  run --tag E_layer_recon --method layer_recon --progressive_conversion
  run --tag F_layer_recon_act_calib --method layer_recon --act_calib --progressive_conversion
  # soft reconstruction with the planned lr 1e-3, and with 5e-2 (1e-3 cannot move a logit margin of ln 15 in 300 steps)
  run --tag G_soft_recon_100 --method soft_recon --recon_steps 100
  run --tag H_soft_recon_300 --method soft_recon --recon_steps 300
  run --tag G2_soft_recon_100_lr5e-2 --method soft_recon --recon_steps 100 --recon_lr 5e-2
  run --tag H2_soft_recon_300_lr5e-2 --method soft_recon --recon_steps 300 --recon_lr 5e-2
fi
if [[ $what == ablation || $what == all ]]; then
  for n in 32 64 128 256 512 1024 5000; do
    for s in 0 1 2; do
      run --tag abl_C_n${n}_s$s --method activation_aware --calib_samples $n --calib_seed $s --no_deploy
      run --tag abl_D_n${n}_s$s --method activation_aware --channel_scale --calib_samples $n --calib_seed $s --no_deploy
      run --tag abl_E_n${n}_s$s --method layer_recon --calib_samples $n --calib_seed $s --no_deploy
    done
  done
fi
$PY experiments/summarize_lenet_conversion.py --runs "$OUT"
