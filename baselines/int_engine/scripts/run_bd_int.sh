#!/bin/bash
# Full MicroZed implementation (PS7 block design + accelerator, bitstream) with the project's bd_vgg.tcl, at 142.857 MHz,
# for the INT4 and INT3 engines.  Not for the board yet: it gives the post-implementation full-accelerator resources
# of the paper's Table "Two VGG16 Engines" and a bitstream ready if a board run is decided.
#   STRATEGY=Performance_ExplorePostRoutePhysOpt bash scripts/run_bd_int.sh   (from int_engine/; default: Vivado default)
cd "$(dirname "$0")/../hw" || exit 1
. /opt/AMD/2026.1/Vivado/settings64.sh > /dev/null
export MICROZED_BOARD_REPO=/mnt/data/Projects/Work/rsicvacc/references/avnet-bdf
STRAT=${STRATEGY:+-impl_strategy $STRATEGY}
SUF=${STRATEGY:+_explore}
for wb in ${WBS:-4 3}; do
  tag=v9int${wb}${SUF}_$(date +%Y%m%d)
  systemd-run --user --scope --unit=bd_int${wb}${SUF} -p MemoryMax=14G -p MemorySwapMax=0 \
    vivado -mode batch -nojournal -notrace -log ../reports/bd_int${wb}${SUF}.log -source fpga/microzed/bd_vgg.tcl \
      -tclargs -freq 142.857143 -engine 2 -wb $wb -jobs 4 -tag $tag $STRAT > /dev/null 2>&1 &
done
wait
grep -h "SUMMARY\|SANITY\|CPSNN_BUILD_STATUS\|^ERROR" ../reports/bd_int*${SUF}.log
