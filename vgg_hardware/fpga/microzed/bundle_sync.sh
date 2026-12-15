#!/bin/sh
# Runs on the build host.  Brings the board's copy of the bundle up to date with artifacts/board:
# only files whose sha256 differs are uploaded over the 115200 baud console (about 1.4 min per MB),
# then every file is checked again and the script fails if any still differs.
#
#   sh fpga/microzed/bundle_sync.sh <directory on the board> <file in artifacts/board>...
#
# The console echoes each command, so the marker is written as NEED""_ in the script and only the
# script's output carries the literal NEED_ that is grepped for.
set -eu
cd "$(dirname "$0")/../.."
. fpga/remote.env
U="python3 /home/sheng/Work/scnn_microzed/tools/microzed_uart.py --device $BOARD_UART --baud 115200"
DIR="$1"; shift
B="${BUNDLE:-artifacts/board}"                  # host bundle directory (BUNDLE=artifacts/board_ld for the level engine)

{
    echo '#!/bin/sh'
    echo 'mkdir -p /mnt/sdboot; mount -t vfat /dev/mmcblk0p1 /mnt/sdboot 2>/dev/null'
    echo "mkdir -p $DIR; cd $DIR || exit 1"
    for f in "$@"; do
        h=$(sha256sum "$B/$f" | cut -d' ' -f1)
        echo "[ \"\$(sha256sum $f 2>/dev/null | cut -d' ' -f1)\" = $h ] || echo NEED\"\"_$f"
    done
    echo 'sync'
} > chk.sh
$U --upload chk.sh --destination /run/chk.sh --timeout 60 >/dev/null

need() { $U --command 'sh /run/chk.sh' --timeout 300 | tr -d '\r' | sed -n 's/^NEED_//p'; }
NEED=$(need)
echo "bundle: files to upload: ${NEED:-none}"
for f in $NEED; do
    echo "upload $f ($(wc -c < "$B/$f") bytes)"
    $U --upload "$B/$f" --destination "$DIR/$f" --timeout 6000 >/dev/null
done
LEFT=$(need)
if [ -n "$LEFT" ]; then echo "bundle: still differs after upload: $LEFT"; exit 1; fi
echo "bundle: all $# files match the host (sha256)"
