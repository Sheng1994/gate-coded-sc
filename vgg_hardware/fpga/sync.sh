#!/bin/sh
# Push rtl/, fpga/, sw/, tools/ (and eval/ when present) to the remote Vivado host (deletes stale files there).
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
ssh "$REMOTE" "mkdir -p '$REMOTE_DIR'"
rsync -az --delete --exclude '.DS_Store' --exclude '__pycache__' \
  rtl fpga sw tools $( [ -d eval ] && echo eval ) "$REMOTE:$REMOTE_DIR/"
echo "synced -> $REMOTE:$REMOTE_DIR"
