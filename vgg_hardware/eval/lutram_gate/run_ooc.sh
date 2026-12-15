#!/bin/sh
# Evaluation only: OOC synthesis + place + route of the three gate stores (lg_rows.v) on the remote Vivado host, the
# three in parallel, then fetch the reports.  Logs: artifacts/reports/eval_<top>_<stamp>.log
#
#   eval/lutram_gate/run_ooc.sh            (PERIOD=7.0 by default: the engine's 142.857 MHz)
#   TOPS=lg_top_ram32m2 eval/lutram_gate/run_ooc.sh
set -eu
cd "$(dirname "$0")/../.."
. fpga/remote.env
PERIOD="${PERIOD:-7.0}"
TOPS="${TOPS:-lg_top_ff lg_top_lutram lg_top_ram32m lg_top_ram32m2}"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p artifacts/reports
sh fpga/sync.sh
for top in $TOPS; do
  ssh "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
    vivado -mode batch -nojournal -notrace -source eval/lutram_gate/ooc_eval.tcl \
      -tclargs -top $top -period $PERIOD -outdir artifacts/reports/eval_${top}_${STAMP}" \
    > "artifacts/reports/eval_${top}_${STAMP}.log" 2>&1 &
done
wait
sh fpga/fetch.sh
for top in $TOPS; do
  echo "== $top"
  grep -E "SUMMARY|SANITY|^ERROR|CRITICAL WARNING" "artifacts/reports/eval_${top}_${STAMP}.log" || echo "(no summary: see the log)"
done
