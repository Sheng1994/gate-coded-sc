#!/bin/sh
# Deploy a trained gate VGG16 checkpoint end to end, on the bitstream already built:
#   1. export the model and its goldens (modeling/experiments/build_completed_vgg16.py: BN re-estimated
#      under the hard gates, thresholds folded, closed form on all 10,000 test images)
#   2. Verilator, N_SIM images through the RTL, every layer word checked; stops here unless PASS
#   3. the board bundle (N_BOARD images), synced to the build host
#   4. fpga/board_run.sh: reboot, program, upload what changed, run, compare with the goldens
#
#   tools/deploy_model.sh <checkpoint.pt> <export name under modeling/> <bitstream on the remote host> [N_SIM] [N_BOARD]
set -eu
cd "$(dirname "$0")/.."
CKPT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
NAME="$2"; BIT="$3"; NSIM="${4:-20}"; NBOARD="${5:-1000}"
PY="$(pwd)/../.venv/bin/python"
MODEL="../modeling/$NAME"

echo "=== 1 export $CKPT -> $MODEL"
(cd ../modeling && "$PY" experiments/build_completed_vgg16.py --ckpt "$CKPT" --out "$NAME" 2>&1 | tr '\r' '\n' | grep -v '^ closed form')

echo "=== 2 Verilator, $NSIM images"
"$PY" sim/gen_fixture.py --model "$MODEL" --n "$NSIM" --batch 2 --out "build/fixture_$NAME" | head -1
mkdir -p "build/vl_$NAME"
(cd "build/vl_$NAME" && verilator --binary --timing -j 8 -Wno-fatal -Wno-lint -Wno-style \
    -I../../rtl -I"../fixture_$NAME" --top-module tb_vgg_top \
    ../../sim/tb_vgg_top.v ../../sim/axi4_ram_model.v ../../sim/primitives/RAM32M.v ../../rtl/*.v -o Vtb --Mdir . > build.log 2>&1)
"./build/vl_$NAME/Vtb" > "build/sim_$NAME.log" 2>&1 || true
grep -E '^(images|ddr beats|checked|PASS|FAIL)' "build/sim_$NAME.log"
grep -q '^PASS' "build/sim_$NAME.log" || { echo "simulation did not pass: not deploying"; exit 1; }

echo "=== 3 board bundle, $NBOARD images"
rm -rf build/board
"$PY" sim/gen_fixture.py --model "$MODEL" --n 4 --batch 2 --out build/fixture_board --board build/board --board_n "$NBOARD" | tail -1
sh fpga/sync_board.sh

echo "=== 4 board"
sh fpga/board_run.sh "$BIT" "$NBOARD"
