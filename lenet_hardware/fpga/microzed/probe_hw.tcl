# Report what the JTAG chain sees, without touching the PL configuration.
# Use this first when programming fails: it separates "no cable" from
# "no board power" from "wrong boot mode".
open_hw_manager
connect_hw_server
puts "targets: [get_hw_targets]"
open_hw_target
foreach d [get_hw_devices] {
    puts "device $d  IDCODE [get_property IDCODE $d]  part [get_property PART $d]"
}
close_hw_manager
