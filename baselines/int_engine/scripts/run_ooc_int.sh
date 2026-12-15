#!/bin/bash
# Out-of-context synthesis + place and route of the whole accelerator (cpsnn_vgg_axil_top, P = 32, 7.0 ns) with the
# project's own fpga/microzed/synth_ooc.tcl, for the INT4 / INT3 engines and, as same-day controls with identical
# settings, the level-domain (ENGINE 1) and gate-stream (ENGINE 0) engines.  Each run in its own memory-capped scope.
#   bash scripts/run_ooc_int.sh            (from int_engine/; RUNS="int4:2:4 int3:2:3 ld:1:4 gate:0:4")
cd "$(dirname "$0")/../hw" || exit 1
. /opt/AMD/2026.1/Vivado/settings64.sh > /dev/null
RUNS=${RUNS:-"int4:2:4 int3:2:3 ld:1:4 gate:0:4"}
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p ../reports
for r in $RUNS; do
  IFS=: read -r name eng wb <<< "$r"
  out=../reports/ooc_${name}_P32_$STAMP
  systemd-run --user --scope --unit=ooc_${name}_$STAMP -p MemoryMax=12G -p MemorySwapMax=0 \
    vivado -mode batch -nojournal -notrace -log ../reports/ooc_${name}_P32_$STAMP.log -source fpga/microzed/synth_ooc.tcl \
      -tclargs -period 7.0 -generic "P=32 ENGINE=$eng WB=$wb" -impl 1 -threads 4 -outdir $out > /dev/null 2>&1 &
done
wait
for r in $RUNS; do
  name=${r%%:*}; echo "== $name"; grep -E "SUMMARY|SANITY|^ERROR" ../reports/ooc_${name}_P32_$STAMP.log || echo "(no summary)"
done
echo "OOC DONE $STAMP"
