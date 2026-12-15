#!/bin/bash
# Verilator end-to-end regression of the shared-B2S gate engine (ENGINE 3) on the converted gate model gate_U16:
#   bash scripts/sim_sb.sh <NCOPY> <PCK> <ZREG> <N>      (from int_engine/)
set -e
NC=$1; PK=$2; ZR=$3; N=${4:-4}; NAME=sb_c${NC}_p${PK}_z${ZR}_n$N
PY=${PY:-python3}; R=$(pwd); HW=$R/hw
FIX=$R/build/fixture_gate_n$N
[ -f $FIX/fixture.vh ] || (cd $HW && $PY -I sim/gen_fixture.py --model $R/models/gate_U16 --n $N --batch 2 --engine stream --out $FIX | head -1)
mkdir -p build/vl_$NAME
(cd build/vl_$NAME && verilator --binary --timing -j 8 -Wno-fatal -Wno-lint -Wno-style -DSB_ENGINE -DSB_NCOPY=$NC -DSB_PCK=$PK -DSB_ZREG=$ZR \
    -I$HW/rtl -I$FIX --top-module tb_vgg_top $HW/sim/tb_vgg_top.v $HW/sim/axi4_ram_model.v $HW/sim/primitives/RAM32M.v \
    $HW/sim/primitives_x/*.v $HW/rtl/*.v -o Vtb --Mdir . > build.log 2>&1) || { tail -n 20 build/vl_$NAME/build.log; exit 1; }
./build/vl_$NAME/Vtb > logs/sim_$NAME.log 2>&1 || true
grep -E '^(images|checked|PASS|FAIL)' logs/sim_$NAME.log
