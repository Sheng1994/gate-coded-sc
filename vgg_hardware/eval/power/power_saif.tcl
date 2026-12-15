# Evaluation only: estimated power of a routed out-of-context accelerator (cpsnn_vgg_axil_top) with switching activity
# from an RTL simulation (Verilator --trace-saif of tb_vgg_top over one batch of converted-VGG16 images).
#
#   vivado -mode batch -source eval/power/power_saif.tcl -tclargs <post_route.dcp> <file.saif> <outdir> [strip_path]
#   (strip_path default tb_vgg_top/dut; a full-system checkpoint with a --wrap'ed SAIF uses the testbench name alone)
#
# The SAIF's top is tb_vgg_top with the accelerator instance dut; -strip_path maps dut onto the checkpoint's top.  Nets
# the SAIF does not cover (names changed by synthesis) get Vivado's vectorless propagation from the annotated ones;
# the match rate is reported.  Clock 7.0 ns (142.857 MHz) from the OOC constraints.  This is an estimate, not a
# measurement: no PS, no board, no DDR.
set dcp  [lindex $argv 0]
set saif [lindex $argv 1]
set out  [lindex $argv 2]
set strip [expr {[llength $argv] > 3 ? [lindex $argv 3] : "tb_vgg_top/dut"}]
file mkdir $out
open_checkpoint $dcp
set_operating_conditions -process typical -ambient_temp 25
read_saif -strip_path $strip -file $saif -out_file [file join $out read_saif.log]
report_power -file [file join $out power.rpt] -hierarchical_depth 6
report_power -format xml -file [file join $out power.xml]
set pw [report_power -return_string]
foreach key {"Total On-Chip Power" "Dynamic (W)" "Device Static" "Confidence Level"} {
    foreach line [split $pw \n] { if {[string first $key $line] >= 0} { puts "POWER $line"; break } }
}
