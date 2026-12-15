#!/bin/sh
# Run CIFAR-10 images through the VGG16 accelerator on the MicroZed: reboot, log in, program the PL over
# JTAG (always after a fresh boot: the PL's DDR master only works on the first configuration after a
# boot, see hardware/docs/REMOTE_BUILD.md), bring the SD card's bundle up to date, run the driver.
#
#   fpga/board_run.sh <cpsnn_vgg.bit path on the remote host> [n_images, a multiple of the batch]
#   SKIP_PROGRAM=1 fpga/board_run.sh - 1000     # board freshly programmed and the driver not yet run
#   FCLK_DIV=8 fpga/board_run.sh <bit> 1000       # PL clock 1000 MHz IO PLL / 8 = 125 MHz for this run
#
# The FSBL sets FCLK0 to 100 MHz (IO PLL 1000 MHz / 10) at every boot, whatever the bitstream was built for.
# FCLK_DIV rewrites FPGA0_CLK_CTRL (0xF8000170, SLCR unlocked for the write) just before the driver starts, while
# the accelerator is idle; use it only with a bitstream whose timing closes at that frequency.
#
# The bundle on the host is artifacts/board (fpga/build_arm.sh + fpga/sync_board.sh).  Only files whose
# sha256 differs from the board's copy are uploaded (fpga/microzed/bundle_sync.sh): a new model costs
# gates.bin + golden.bin, about 12 minutes; an unchanged bundle costs nothing.
#
# Every run pulses the PL resets and the HP port (AFI) resets together: FPGA_RST_CTRL (0xF8000240) bits 3:0
# FCLK_RESET and bits 23:20 AXDS0-3 (as in lenet_hardware/fpga/board_run.sh).  Programming the PL over JTAG while
# Linux runs keeps the PL->PS level shifters on, and a half-configured fabric can leave read data stranded in an HP
# AFI read FIFO; the first packet fetch then takes an AXI error and never completes (v7b's first run: 994/1,024
# beats, both AFI FIFOs at 10).  A PL-only reset does not clear the AFI.
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
BIT="${1:?bitstream path on the remote host, or - with SKIP_PROGRAM=1}"
N="${2:-1000}"
U="python3 /home/sheng/Work/scnn_microzed/tools/microzed_uart.py --device $BOARD_UART --baud 115200"
D="${SD_DIR:-/mnt/sdboot/cpsnn_vgg}"            # SD_DIR=/mnt/sdboot/cpsnn_vgg_ld BUNDLE=artifacts/board_ld: level engine
BUNDLE="${BUNDLE:-artifacts/board}"
RST="devmem 0xF8000240 32 0x00F0000F; devmem 0xF8000240 32 0x0"
FCLK="devmem 0xF8000008 32 0xDF0D; $RST; devmem 0xF8000004 32 0x767B; echo FCLK0 left as booted, PL and AFI reset"
if [ -n "${FCLK_DIV:-}" ]; then
    V=$(printf '0x%08X' $((0x00100000 | (FCLK_DIV << 8))))
    FCLK="devmem 0xF8000008 32 0xDF0D; devmem 0xF8000170 32 $V; $RST; devmem 0xF8000004 32 0x767B; echo FCLK0_CTRL; devmem 0xF8000170; echo PL and AFI reset"
fi
sh fpga/sync.sh >/dev/null

if [ -z "${SKIP_PROGRAM:-}" ]; then
ssh "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
  echo '=== reboot' && ($U --command 'reboot' --timeout 10 || true) && sleep 75 && \
  echo '=== login' && python3 fpga/microzed/board_login.py $BOARD_UART && \
  echo '=== program PL' && \
  vivado -mode batch -nojournal -notrace -source fpga/microzed/program_microzed.tcl -tclargs '$BIT' | grep -E 'DONE_STATUS|programmed|ERROR'"
fi

ssh "$REMOTE" "cd '$REMOTE_DIR' && \
  echo '=== bundle' && \
  BUNDLE=$BUNDLE sh fpga/microzed/bundle_sync.sh $D desc.bin labels.bin golden.bin gates.bin images.bin cpsnn_vgg_run_arm && \
  echo '=== run' && \
  printf '%s\n' '#!/bin/sh' 'cd $D || exit 1' '$FCLK' 'chmod +x cpsnn_vgg_run_arm' \
    './cpsnn_vgg_run_arm --dir $D --n $N --ctrl 0x43c00000 --ddr 0x30000000' > run_vgg.sh && \
  $U --upload run_vgg.sh --destination /run/run_vgg.sh --timeout 120 >/dev/null && \
  $U --command 'sh /run/run_vgg.sh' --timeout 900"
