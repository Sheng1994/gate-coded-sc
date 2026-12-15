#!/bin/sh
# Sync, then run one Vivado batch script on the remote host and stream its log.
#
#   fpga/run_remote.sh fpga/microzed/synth_ooc.tcl [-tclargs ...]
#   fpga/run_remote.sh fpga/microzed/bd_lenet.tcl  [-tclargs -tag <name>]
#
# Reports land in $REMOTE_DIR/artifacts; pull them with fpga/fetch.sh.
set -eu
cd "$(dirname "$0")/.."
. fpga/remote.env
[ $# -ge 1 ] || { echo "usage: $0 <tcl> [-tclargs ...]" >&2; exit 2; }
TCL="$1"; shift
sh fpga/sync.sh
ssh -t "$REMOTE" "cd '$REMOTE_DIR' && . '$VIVADO_SETTINGS' >/dev/null && \
  vivado -mode batch -nojournal -notrace -source '$TCL' $*"
