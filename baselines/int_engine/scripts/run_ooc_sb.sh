#!/bin/bash
# OOC synthesis + place and route (P = 32, 7.0 ns, project synth_ooc.tcl) of the shared-B2S gate engine (ENGINE 3).
#   RUNS="c1_p2_z0:1:2:0 ..." bash scripts/run_ooc_sb.sh       (from int_engine/; name:NCOPY:PCK:ZREG)
cd "$(dirname "$0")/../hw" || exit 1
. /opt/AMD/2026.1/Vivado/settings64.sh > /dev/null
RUNS=${RUNS:-"c1_p0_z1:1:0:1 c16_p2_z0:16:2:0 c4_p2_z0:4:2:0 c1_p2_z0:1:2:0"}
STAMP=$(date +%Y%m%d_%H%M%S)
for r in $RUNS; do
  IFS=: read -r name nc pk zr <<< "$r"
  systemd-run --user --scope --unit=ooc_sb_${name}_$STAMP -p MemoryMax=9G -p MemorySwapMax=0 \
    vivado -mode batch -nojournal -notrace -log ../reports/ooc_sb_${name}_$STAMP.log -source fpga/microzed/synth_ooc.tcl \
      -tclargs -period 7.0 -generic "P=32 ENGINE=3 NCOPY=$nc PCK=$pk ZREG=$zr" -impl 1 -threads 4 -outdir ../reports/ooc_sb_${name}_$STAMP > /dev/null 2>&1 &
done
wait
for r in $RUNS; do name=${r%%:*}; echo "== $name"; grep -E "SUMMARY (lut|lutram|ff|wns|fmax)|SANITY|^ERROR" ../reports/ooc_sb_${name}_$STAMP.log; done
echo "OOC_SB DONE $STAMP"
