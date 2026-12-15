#!/bin/sh
# Evaluation only: out-of-context synthesis (+ place and route) of cpsnn_vgg_axil_top at several array sizes P on the
# remote Vivado host, in parallel, then fetch the reports (artifacts/reports/ooc_array_P<P>_<stamp>/).
# P = 64 overflows the part's BRAM with 4-bit gates (gate buffer 128 + activations 60 > 140), so it is synthesised only.
#
#   eval/run_array_ooc.sh                 RUNS="16:1 32:1 64:0"  (P:impl)   PERIOD=7.0   ENGINE=0 (1: level domain)
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
PERIOD="${PERIOD:-7.0}"
RUNS="${RUNS:-16:1 32:1 64:0}"
ENGINE="${ENGINE:-0}"
TAG=$([ "$ENGINE" = 1 ] && echo ld_ || echo "")
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p artifacts/reports
sh fpga/sync.sh
for run in $RUNS; do
  P=${run%%:*}; IMPL=${run##*:}
  out=artifacts/reports/ooc_array_${TAG}P${P}_${STAMP}
  ssh "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
    vivado -mode batch -nojournal -notrace -source fpga/microzed/synth_ooc.tcl \
      -tclargs -period $PERIOD -generic \"P=$P ENGINE=$ENGINE\" -impl $IMPL -threads 6 -outdir $out" \
    > "artifacts/reports/ooc_array_${TAG}P${P}_${STAMP}.log" 2>&1 &
done
wait
sh fpga/fetch.sh
for run in $RUNS; do
  P=${run%%:*}
  echo "== P=$P"
  grep -E "SUMMARY|SANITY|^ERROR|CRITICAL WARNING" "artifacts/reports/ooc_array_${TAG}P${P}_${STAMP}.log" || echo "(no summary: see the log)"
done
