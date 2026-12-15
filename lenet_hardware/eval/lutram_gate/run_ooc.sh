#!/bin/sh
# Evaluation only: OOC synthesis + place + route of the LeNet gate-array variants (lg_lenet.v) on the remote Vivado
# host, all in parallel.  Logs (with the SUMMARY lines): artifacts/reports/eval_<top>_<stamp>.log; the reports stay on
# the remote host under artifacts/reports/eval_<top>_<stamp>/.
#
#   eval/lutram_gate/run_ooc.sh            (PERIOD=7.0 by default: 142.857 MHz)
#   TOPS="lg_fc_lut" eval/lutram_gate/run_ooc.sh
set -eu
cd "$(dirname "$0")/../.."
. fpga/remote.env
PERIOD="${PERIOD:-7.0}"
TOPS="${TOPS:-lg_fc_ff lg_fc_lut lg_c3_ff lg_c3_lut}"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p artifacts/reports
sh fpga/sync.sh
for top in $TOPS; do
  case $top in
    lg_fc_*) MINZ=2048 ;;
    lg_c3_*) MINZ=4800 ;;
    *)       MINZ=1 ;;
  esac
  ssh "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
    vivado -mode batch -nojournal -notrace -source eval/lutram_gate/ooc_eval.tcl \
      -tclargs -top $top -min_z $MINZ -period $PERIOD -outdir artifacts/reports/eval_${top}_${STAMP}" \
    > "artifacts/reports/eval_${top}_${STAMP}.log" 2>&1 &
done
wait
for top in $TOPS; do
  echo "== $top"
  grep -E "SUMMARY|SANITY|^ERROR|CRITICAL WARNING" "artifacts/reports/eval_${top}_${STAMP}.log" || echo "(no summary: see the log)"
done
