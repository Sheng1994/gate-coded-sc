#!/bin/bash
# Deployable (level-domain, integer-threshold) INT4 / INT3 VGG16 accuracy at the stream-length configurations of
# experiments/stream_length_sw (the same per-layer input lengths as the gate conversion).  Accuracy only.
#   bash scripts/run_acc_L.sh        (from int_engine/; 3 jobs at a time on the GPU)
PY=${PY:-python3}
rep() { local v=$1 n=$2 s=""; for i in $(seq $n); do s="$s,$v"; done; echo "${s#,}"; }
CONFIGS="I16_4:16,$(rep 4 15) I16_8:16,$(rep 8 15) I16_12:16,$(rep 12 15) U20:$(rep 20 16) U24:$(rep 24 16) U28:$(rep 28 16) U32:$(rep 32 16)"
mkdir -p models/acc_L logs/acc_L
jobs=()
for c in $CONFIGS; do for b in 4 3; do
  tag=${c%%:*}; Ls=${c#*:}; out=models/acc_L/int${b}_$tag
  [ -f $out/results/build_report.json ] && continue
  rm -rf $out
  $PY -I scripts/build_int_vgg16.py --wbits $b --stream_lengths $Ls --no_export --out $out > logs/acc_L/int${b}_$tag.log 2>&1 &
  jobs+=($!)
  if [ ${#jobs[@]} -ge 3 ]; then wait ${jobs[0]}; jobs=("${jobs[@]:1}"); fi
done; done
wait
grep -h "exact integer accuracy" logs/acc_L/*.log
echo "ACC_L DONE"
