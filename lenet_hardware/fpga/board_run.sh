#!/bin/sh
# Run the MNIST test set on the MicroZed: reboot, log in, program the PL over
# JTAG (always after a fresh boot - see hardware/docs/REMOTE_BUILD.md), put the
# bundle on the SD card's FAT partition the first time, then run the driver.
#
#   fpga/board_run.sh <cpsnn_lenet.bit path on the remote host> [n_images]
#   SKIP_PROGRAM=1 fpga/board_run.sh - 10000      # board already programmed and logged in
#
# Assumes artifacts/board on the remote host holds cpsnn_run_arm (fpga/build_arm.sh)
# and the bundle (fpga/sync_board.sh).  The bundle upload is over the 115200
# baud console (about 12 minutes for the 10,000 images) and is skipped when
# /mnt/sdboot/cpsnn/images.bin already exists on the board.  Long commands go
# over as script files: the console's line discipline wraps and mangles them,
# and it echoes the command, so a marker grep must not match its own command.
#
#   FCLK_DIV=7 fpga/board_run.sh <bit> 10000      # PL clock 1000 MHz IO PLL / 7 = 142.857 MHz for this run
#
# The FSBL sets FCLK0 to 100 MHz at every boot.  FCLK_DIV rewrites FPGA0_CLK_CTRL (0xF8000170) just before the
# driver starts.  Use it only with a bitstream whose timing closes at that frequency.
#
# Every run then pulses the PL resets and the HP port (AFI) resets together: FPGA_RST_CTRL (0xF8000240) bits 3:0
# FCLK_RESET and bits 23:20 AXDS0-3.  Programming the PL over JTAG while Linux runs keeps the PL->PS level shifters
# on, and the half-configured fabric left read data stranded in the HP0 AFI (AFI_RDDATAFIFO_LEVEL 10): the first
# batch read then took an error and never completed.  A PL-only reset does not clear the AFI.
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
BIT="${1:?bitstream path on the remote host, or - with SKIP_PROGRAM=1}"
N="${2:-10000}"
U="python3 /home/sheng/Work/scnn_microzed/tools/microzed_uart.py --device $BOARD_UART --baud 115200"
RST="devmem 0xF8000240 32 0x00F0000F; devmem 0xF8000240 32 0x0"
FCLK="devmem 0xF8000008 32 0xDF0D; $RST; devmem 0xF8000004 32 0x767B; echo FCLK0 left as booted"
MHZ=100
if [ -n "${FCLK_DIV:-}" ]; then
    V=$(printf '0x%08X' $((0x00100000 | (FCLK_DIV << 8))))
    FCLK="devmem 0xF8000008 32 0xDF0D; devmem 0xF8000170 32 $V; $RST; devmem 0xF8000004 32 0x767B; echo FCLK0_CTRL \$(devmem 0xF8000170)"
    MHZ=$(awk "BEGIN { printf \"%.3f\", 1000 / $FCLK_DIV }")
fi

if [ -z "${SKIP_PROGRAM:-}" ]; then
ssh "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
  echo '=== reboot' && ($U --command 'reboot' --timeout 10 || true) && sleep 75 && \
  echo '=== login' && python3 fpga/microzed/board_login.py $BOARD_UART && \
  echo '=== program PL' && \
  vivado -mode batch -nojournal -notrace -source fpga/microzed/program_microzed.tcl -tclargs '$BIT' | grep -E 'DONE_STATUS|programmed|ERROR'"
fi

ssh "$REMOTE" "cd '$REMOTE_DIR' && \
  echo '=== bundle' && \
  printf '%s\n' '#!/bin/sh' 'mkdir -p /mnt/sdboot; mount -t vfat /dev/mmcblk0p1 /mnt/sdboot 2>/dev/null' \
    'mkdir -p /mnt/sdboot/cpsnn; cd /mnt/sdboot/cpsnn && ls -la' \
    'if [ -s images.bin ]; then echo BUNDLE_PRES\"\"ENT; else echo BUNDLE_MISS\"\"ING; fi' > chk.sh && \
  $U --upload chk.sh --destination /run/chk.sh --timeout 60 >/dev/null && \
  if ! $U --command 'sh /run/chk.sh' --timeout 30 | grep -q '^BUNDLE_PRESENT'; then \
    for f in model.bin labels.bin golden.bin images.bin; do echo \"upload \$f\"; \
      $U --upload artifacts/board/\$f --destination /mnt/sdboot/cpsnn/\$f --timeout 1500 >/dev/null; done; fi && \
  echo 'upload driver and model' && $U --upload artifacts/board/cpsnn_run_arm --destination /mnt/sdboot/cpsnn/cpsnn_run_arm --timeout 300 >/dev/null && \
  $U --upload artifacts/board/model.bin --destination /mnt/sdboot/cpsnn/model.bin --timeout 300 >/dev/null && \
  printf '%s\n' '#!/bin/sh' 'sync; cd /mnt/sdboot/cpsnn && ls -la && sha256sum *.bin cpsnn_run_arm' > lst.sh && \
  $U --upload lst.sh --destination /run/lst.sh --timeout 60 >/dev/null && \
  ($U --command 'sh /run/lst.sh' --timeout 300 || true) && \
  echo '=== run' && \
  printf '%s\n' '#!/bin/sh' 'cd /mnt/sdboot/cpsnn || exit 1' '$FCLK' 'chmod +x cpsnn_run_arm' \
    './cpsnn_run_arm --dir /mnt/sdboot/cpsnn --n $N --ctrl 0x43c00000 --ddr 0x30000000 --mhz $MHZ' > run_lenet.sh && \
  $U --upload run_lenet.sh --destination /run/run_lenet.sh --timeout 120 >/dev/null && \
  $U --command 'sh /run/run_lenet.sh' --timeout 900"
