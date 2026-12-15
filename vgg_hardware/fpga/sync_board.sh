#!/bin/sh
# Push the board bundle (make board: model.bin, images.bin, labels.bin, golden.bin)
# to the remote host's artifacts/board, next to the ARM driver.  From there it
# goes onto the SD card's FAT partition (/mnt/sdboot/cpsnn on the board).
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
[ -f build/board/gates.bin ] || { echo "run 'make board' first" >&2; exit 1; }
ssh "$REMOTE" "mkdir -p '$REMOTE_DIR/artifacts/board'"
rsync -az build/board/ "$REMOTE:$REMOTE_DIR/artifacts/board/"
echo "synced -> $REMOTE:$REMOTE_DIR/artifacts/board"
