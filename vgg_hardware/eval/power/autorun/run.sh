#!/bin/sh
# Power measurement sequence, started at boot by /etc/init.d/autorun-sd while /mnt/sdboot/autorun/enable exists.
# Repeats forever (one cycle is about 9 minutes; times are after the ~40 s Linux boot):
#
#   phase                                 duration   user LED D3 (MIO47)
#   0  boot bitstream, Linux idle         60 s       off
#   1  LeNet-5 v4 loaded, idle            30 s       1 blink, then off
#      LeNet-5 v4 running (batch loop)    120 s      on
#   2  VGG16 stream (v7b) loaded, idle    30 s       2 blinks, then off
#      VGG16 stream running               120 s      on   (the first ~15 s read the bundle from SD)
#   3  VGG16 level (v8ld) loaded, idle    30 s       3 blinks, then off
#      VGG16 level running                120 s      on   (the first ~15 s read the bundle from SD)
#
# Each design is loaded through /dev/xdevcfg, then the PL clock is set to 1000 MHz / 7 = 142.857 MHz and the PL and HP
# (AFI) resets are pulsed, as fpga/board_run.sh does after JTAG programming.  Log: /run/autorun.log (RAM only).
A=/mnt/sdboot/autorun
T_BOOT=60; T_IDLE=30; T_RUN=120
led() { echo "$1" > /sys/class/gpio/gpio185/value 2>/dev/null; }
blink() { i=0; while [ $i -lt $1 ]; do led 1; sleep 0.4; led 0; sleep 0.4; i=$((i + 1)); done; }
stamp() { echo "$(cut -d' ' -f1 /proc/uptime) s: $*"; }
load() {
    cat "$A/$1" > /dev/xdevcfg
    devmem 0xF8000008 32 0xDF0D                   # SLCR unlock
    devmem 0xF8000170 32 0x00100700               # FCLK0 = IO PLL / 7 = 142.857 MHz
    devmem 0xF8000240 32 0x00F0000F               # PL resets and AFI 0-3 resets
    devmem 0xF8000240 32 0x0
    devmem 0xF8000004 32 0x767B                   # SLCR lock
    stamp "loaded $1, FCLK0_CTRL $(devmem 0xF8000170), PL done $(cat /sys/class/xdevcfg/xdevcfg/device/prog_done 2>/dev/null)"
}
echo 185 > /sys/class/gpio/export 2>/dev/null
echo out > /sys/class/gpio/gpio185/direction 2>/dev/null
led 0
cycle=0
while true; do
    cycle=$((cycle + 1))
    stamp "cycle $cycle: phase 0, boot bitstream idle"; sleep $T_BOOT
    blink 1; load lenet_v4.bit.bin; stamp "phase 1 LeNet-5 idle"; sleep $T_IDLE
    led 1; stamp "phase 1 LeNet-5 run"
    $A/cpsnn_run_arm --dir /mnt/sdboot/cpsnn --n 10000 --mhz 142.857 --loop $T_RUN
    led 0
    blink 2; load vgg_v7b.bit.bin; stamp "phase 2 VGG16 stream idle"; sleep $T_IDLE
    led 1; stamp "phase 2 VGG16 stream run"
    $A/cpsnn_vgg_run_arm --dir /mnt/sdboot/cpsnn_vgg --n 10000 --mhz 142.857 --loop $T_RUN
    led 0
    blink 3; load vgg_v8ld.bit.bin; stamp "phase 3 VGG16 level idle"; sleep $T_IDLE
    led 1; stamp "phase 3 VGG16 level run"
    $A/cpsnn_vgg_run_arm --dir /mnt/sdboot/cpsnn_vgg_ld --n 10000 --mhz 142.857 --loop $T_RUN
    led 0
done
