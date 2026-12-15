#!/bin/sh
# Read the accelerator's status and debug registers on the MicroZed over the console (devmem), e.g. after a hung run:
# stops a console tool still waiting on the board, sends Ctrl-C to the driver, then prints
#   STATUS CYCLES IMAGES FETCH_BEATS WAIT_CYCLES AXI_ERROR BEATS0 BEATS1 AXI_ERR_DBG FETCH_DBG (rtl/cpsnn_vgg_regs.vh)
# and the read-data FIFO level / debug words of AFI0 (HP0) and AFI2 (HP2).
#
#   fpga/read_debug.sh
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
ssh -o BatchMode=yes "$REMOTE" '
pkill -f "^python3 /home/sheng/Work/scnn_microzed/tools/microzed_uart.py" || true
sleep 1
stty -F '"$BOARD_UART"' 115200 raw -echo
printf "\003\n" > '"$BOARD_UART"'
sleep 2
python3 /home/sheng/Work/scnn_microzed/tools/microzed_uart.py --device '"$BOARD_UART"' --baud 115200 --timeout 30 --command \
  "for r in STATUS:0x43c00004 CYCLES:0x43c00008 IMAGES:0x43c0000c FETCH_BEATS:0x43c00050 WAIT_CYCLES:0x43c00054 AXI_ERROR:0x43c00058 BEATS0:0x43c0005c BEATS1:0x43c00060 AXI_ERR_DBG:0x43c00064 FETCH_DBG:0x43c00068 AFI0_FIFO:0xF800800C AFI0_DBG:0xF8008014 AFI2_FIFO:0xF800A00C AFI2_DBG:0xF800A014; do echo REG \${r%%:*} \$(devmem \${r#*:}); done" 2>&1 | grep "^REG "
'
