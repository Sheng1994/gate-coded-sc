#!/bin/sh
# Cross-compile the PS-side driver on the remote host (static: the board's
# PetaLinux 2014.4 runtime predates the toolchain's) and bring the ELF back.
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
sh fpga/sync.sh
ssh "$REMOTE" "cd '$REMOTE_DIR' && mkdir -p artifacts/board && \
  arm-linux-gnueabihf-gcc -O2 -static -std=c11 -Wall -Wextra sw/cpsnn_vgg_run.c -o artifacts/board/cpsnn_vgg_run_arm && \
  file artifacts/board/cpsnn_vgg_run_arm && sha256sum artifacts/board/cpsnn_vgg_run_arm"
mkdir -p artifacts/board
rsync -az "$REMOTE:$REMOTE_DIR/artifacts/board/cpsnn_vgg_run_arm" artifacts/board/
echo "fetched -> artifacts/board/cpsnn_vgg_run_arm"
