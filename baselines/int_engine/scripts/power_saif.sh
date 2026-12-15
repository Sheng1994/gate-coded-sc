#!/bin/bash
# Vivado power estimate of a routed OOC accelerator from simulated switching activity, the project's method
# (eval/power: Verilator --trace-saif of tb_vgg_top over one batch of 2 images, fix_saif.py, power_saif.tcl):
#   bash scripts/power_saif.sh <name> <fixture dir> <post_route.dcp>      (from int_engine/)
set -e
NAME=$1; FIX=$2; DCP=$3
R=$(pwd); HW=$R/hw; OUT=$R/reports/power_$NAME
mkdir -p build/vls_$NAME $OUT
V=${VERILATOR:-/mnt/data/Projects/tools/oss-cad-suite/bin/verilator}
(cd build/vls_$NAME && $V --binary --timing --trace-saif -j 8 -Wno-fatal -Wno-lint -Wno-style $VDEFS \
    -DSAIF=\"$R/build/vls_$NAME/raw.saif\" -I$HW/rtl -I$FIX --top-module tb_vgg_top \
    $HW/sim/tb_vgg_top.v $HW/sim/axi4_ram_model.v $HW/sim/primitives/RAM32M.v $HW/sim/primitives_x/*.v $HW/rtl/*.v -o Vtb --Mdir . > build.log 2>&1) \
  || { tail -n 20 build/vls_$NAME/build.log; exit 1; }
./build/vls_$NAME/Vtb > $OUT/sim.log 2>&1 || true
grep -E '^(images|checked|PASS|FAIL)' $OUT/sim.log
python3 $HW/eval/power/fix_saif.py build/vls_$NAME/raw.saif build/vls_$NAME/fixed.saif --scale 0.7
. /opt/AMD/2026.1/Vivado/settings64.sh > /dev/null
vivado -mode batch -nojournal -notrace -log $OUT/vivado.log -source $HW/eval/power/power_saif.tcl \
  -tclargs $DCP build/vls_$NAME/fixed.saif $OUT > /dev/null 2>&1
grep POWER $OUT/vivado.log; grep -iE "matched|annotat" $OUT/read_saif.log | head -3
rm -f build/vls_$NAME/raw.saif
