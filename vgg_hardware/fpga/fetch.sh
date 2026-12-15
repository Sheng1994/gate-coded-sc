#!/bin/sh
# Pull the remote build artifacts (reports, checkpoints, bitstreams) back.
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env

mkdir -p artifacts
rsync -az "$REMOTE:$REMOTE_DIR/artifacts/" artifacts/
echo "fetched -> $(pwd)/artifacts"
