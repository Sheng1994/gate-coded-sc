#!/bin/bash
# Rebuttal (2026-11-23): VGG16 accuracy versus stream length, gate conversion and numeric-weight PTQ at the SAME
# per-layer input lengths.  Lane "conv": convert_fp_vgg16_to_cpc.py (deployed settings, layer_recon);
# lane "ptq": ptq_vgg16_L.py, int4/int3 x rtn+affine/gptq+affine.  Resumable: a finished json is skipped.
#   bash experiments/run_rebuttal_L.sh conv|ptq
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-../.venv/bin/python}
OUT=results/rebuttal_L
mkdir -p $OUT/conv $OUT/ptq
rep() { local v=$1 n=$2 s=""; for i in $(seq $n); do s="$s,$v"; done; echo "${s#,}"; }
CONFIGS="U16:$(rep 16 16) I16_8:16,$(rep 8 15) U8:$(rep 8 16) I16_4:16,$(rep 4 15) U32:$(rep 32 16) I16_2:16,$(rep 2 15) I16_12:16,$(rep 12 15) U20:$(rep 20 16) U24:$(rep 24 16) U28:$(rep 28 16)"
for c in $CONFIGS; do
  tag=${c%%:*}; Ls=${c#*:}
  if [ "$1" = conv ]; then
    [ -f $OUT/conv/$tag.json ] && { echo "skip conv $tag"; continue; }
    $PY experiments/convert_fp_vgg16_to_cpc.py --method layer_recon --stream_lengths $Ls --tag $tag --out_dir $OUT/conv \
      > $OUT/conv/$tag.stdout 2>&1
    echo "conv $tag: $(grep -o "exact [0-9.]*%  exact_test_a [0-9.]*%  exact_test_b [0-9.]*%" $OUT/conv/$tag.log 2>/dev/null || echo FAILED)"
  else
    [ -f $OUT/ptq/$tag/ptq.json ] && grep -q gptq $OUT/ptq/$tag/ptq.json && { echo "skip ptq $tag"; continue; }
    $PY experiments/ptq_vgg16_L.py --grids int4,int3 --methods rtn+affine,gptq+affine --stream_lengths $Ls --out $OUT/ptq/$tag \
      > $OUT/ptq/$tag.stdout 2>&1
    echo "ptq $tag:"; grep -E "^FP32|^int" $OUT/ptq/$tag.stdout || echo "  FAILED"
  fi
done
echo "LANE $1 DONE"
