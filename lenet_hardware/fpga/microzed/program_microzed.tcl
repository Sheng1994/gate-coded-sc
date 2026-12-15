# Configure the PL over JTAG with a bitstream built by bd_lenet.tcl.
#
#   vivado -mode batch -source fpga/microzed/program_microzed.tcl -tclargs \
#     artifacts/reports/microzed_lenet_<tag>/cpsnn_lenet.bit
#
# PL configuration is volatile: this has to be repeated after every power cycle
# and after anything that resets the PL.  The board must be in JTAG boot mode
# with the Platform Cable USB II attached (03fd:0013 on the build host).

set bit [lindex $argv 0]
if {$bit eq "" || ![file exists $bit]} {
    puts "ERROR: pass an existing .bit as the first tclarg (got '$bit')"
    exit 1
}

open_hw_manager
connect_hw_server
open_hw_target

set devs [get_hw_devices]
puts "hw devices: $devs"
set dev [lindex [get_hw_devices xc7z020*] 0]
if {$dev eq ""} {
    puts "ERROR: no xc7z020 on the JTAG chain; is the board powered and cabled?"
    exit 1
}

current_hw_device $dev
refresh_hw_device -update_hw_probes false $dev
set_property PROGRAM.FILE [file normalize $bit] $dev
program_hw_devices $dev
refresh_hw_device $dev

puts "DONE_STATUS [get_property REGISTER.IR.BIT5_DONE $dev]"
puts "programmed $bit"
close_hw_manager
