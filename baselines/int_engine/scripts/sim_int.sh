#!/bin/bash
# Verilator end-to-end regression of the INT engine accelerator (cpsnn_vgg_axil_top, ENGINE = 2) on an INT model:
# fixture of N images (batch 2), every layer output word, OUT count and prediction checked against the golden.
#   bash scripts/sim_int.sh <wbits> <N>     (run from int_engine/)
set -e
WB=$1; N=${2:-20}; NAME=int${WB}_n$N
PY=${PY:-python3}
ROOT=$(pwd); HW=$ROOT/hw
$PY -I scripts/gen_fixture_int.py --hw $HW --model $ROOT/models/int${WB}_gptq --wbits $WB --n $N --batch 2 --out $ROOT/build/fixture_$NAME
mkdir -p build/vl_$NAME
(cd build/vl_$NAME && verilator --binary --timing -j 8 -Wno-fatal -Wno-lint -Wno-style \
    -I$HW/rtl -I$ROOT/build/fixture_$NAME --top-module tb_vgg_top \
    $HW/sim/tb_vgg_top.v $HW/sim/axi4_ram_model.v $HW/sim/primitives/RAM32M.v $HW/rtl/*.v -o Vtb --Mdir . > build.log 2>&1) \
  || { tail -n 30 build/vl_$NAME/build.log; exit 1; }
./build/vl_$NAME/Vtb > logs/sim_$NAME.log 2>&1 || true
grep -E '^(images|ddr beats|checked|PASS|FAIL)|mismatch' logs/sim_$NAME.log | head -20
