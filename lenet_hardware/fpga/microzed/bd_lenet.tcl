# Full MicroZed 7020 implementation: PS7 + the LeNet gate accelerator on
# M_AXI_GP0 (AXI4-Lite, 128 KB at 0x43c00000), bitstream at the end.  No HP
# port: the model is on chip and images go through the register window.
#
#   fpga/run_remote.sh fpga/microzed/bd_lenet.tcl -tclargs -tag first
#
# Every build gets its own artifact directory and refuses to overwrite one that
# already holds a bitstream (a previous project lost its only board-verified
# bitstream that way).  The board's FSBL fixes FCLK0 at 100 MHz whatever the
# block design says, so the constraint is 100 MHz.
set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize [file join $script_dir ../..]]
set part      xc7z020clg400-1
set flist     [file join $root_dir fpga/lenet_axil_top.f]
set freq_mhz  100
set jobs      4
set flatten   none
set directive Default
set impl_strategy ""
set tag       ""
set ctrl_base 0x43c00000

for {set i 0} {$i < [llength $argv]} {incr i 2} {
    set opt [lindex $argv $i]
    set val [lindex $argv [expr {$i + 1}]]
    switch -- $opt {
        -f       -
        -filelist  { set flist     $val }
        -part      { set part      $val }
        -freq      { set freq_mhz  $val }
        -jobs      { set jobs      $val }
        -flatten   { set flatten   $val }
        -tag       { set tag       $val }
        -directive { set directive $val }
        -impl_strategy { set impl_strategy $val }
        -ctrl      { set ctrl_base $val }
        default    { puts "ERROR: unknown option $opt"; exit 1 }
    }
}
if {$tag eq ""} { set tag [clock format [clock seconds] -format %Y%m%d_%H%M%S] }
set build_dir  [file join $root_dir build cpsnn_lenet_$tag]
set report_dir [file join $root_dir artifacts reports microzed_lenet_f${freq_mhz}_$tag]
if {[file exists [file join $report_dir cpsnn_lenet.bit]]} {
    puts "ERROR: $report_dir already holds a bitstream; pass a different -tag"
    exit 1
}
file mkdir $build_dir $report_dir

if {![file exists $flist]} { puts "ERROR: no such file list: $flist"; exit 1 }
set sources {}
set top ""
set fh [open $flist r]
foreach line [split [read $fh] \n] {
    set line [string trim $line]
    if {$line eq ""} { continue }
    if {[string index $line 0] eq "#"} {
        if {$top eq "" && [regexp {Vivado file list:\s*(\S+)} $line -> name]} { set top $name }
        continue
    }
    set path [file join $root_dir $line]
    if {![file exists $path]} { puts "ERROR: $flist lists a missing file: $line"; exit 1 }
    lappend sources $path
}
close $fh
if {$top eq ""} { puts "ERROR: $flist names no top"; exit 1 }
puts "BD build: top=$top ([llength $sources] files) freq=$freq_mhz tag=$tag"

if {[info exists ::env(MICROZED_BOARD_REPO)]} {
    set board_repo $::env(MICROZED_BOARD_REPO)
} elseif {[file isdirectory /home/sheng/Work/rsicvacc/references/avnet-bdf]} {
    set board_repo /home/sheng/Work/rsicvacc/references/avnet-bdf
} else {
    error "Set MICROZED_BOARD_REPO to the directory holding microzed_7020/1.4/board.xml"
}
set_param board.repoPaths [list $board_repo]

create_project -force cpsnn_lenet $build_dir -part $part
set_property BOARD_PART avnet-tria:microzed_7020:part0:1.4 [current_project]
set_property target_language Verilog [current_project]
add_files -norecurse $sources
set header [file join $root_dir rtl/cpsnn_lenet_regs.vh]
add_files -norecurse $header
set_property file_type {Verilog Header} [get_files $header]
set_property is_global_include true [get_files $header]
set_property include_dirs [list [file join $root_dir rtl]] [get_filesets sources_1]
update_compile_order -fileset sources_1

create_bd_design system
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {apply_board_preset "1" make_external "FIXED_IO, DDR"} $ps7
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $freq_mhz \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {1} \
    CONFIG.PCW_IRQ_F2P_INTR {1}] $ps7

set acc [create_bd_cell -type module -reference $top accel]
# the frequency the PS7 actually derives (e.g. 1000 MHz / 7 for -freq 142.857143), so the interfaces match FCLK0
set fclk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins ps7/FCLK_CLK0]]
puts "FCLK0 as configured: $fclk_hz Hz"
foreach ifc {accel/s_axi accel/m_axi} { set_property CONFIG.FREQ_HZ $fclk_hz [get_bd_intf_pins $ifc] }

set gp  [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 gp_ic]
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] $gp
set hp  [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 hp_ic]
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] $hp
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst0]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins gp_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins gp_ic/M00_AXI] [get_bd_intf_pins accel/s_axi]
connect_bd_intf_net [get_bd_intf_pins accel/m_axi] [get_bd_intf_pins hp_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins hp_ic/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
foreach pin {ACLK S00_ACLK M00_ACLK} {
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins gp_ic/$pin]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins hp_ic/$pin]
}
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins rst0/slowest_sync_clk]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins accel/s_axi_aclk]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst0/ext_reset_in]
foreach pin {ARESETN S00_ARESETN M00_ARESETN} {
    connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins gp_ic/$pin]
    connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins hp_ic/$pin]
}
connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins accel/s_axi_aresetn]
connect_bd_net [get_bd_pins accel/irq] [get_bd_pins ps7/IRQ_F2P]

assign_bd_address
set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data] -filter {NAME =~ "*accel*"}]
if {[llength $seg] != 1} { error "expected one accelerator segment, got: $seg" }
set_property offset $ctrl_base [lindex $seg 0]
set_property range 128K [lindex $seg 0]
puts "CPSNN_CTRL_SEGMENT=[lindex $seg 0] offset=$ctrl_base"
puts "CPSNN_HP0_SEGMENTS=[get_bd_addr_segs -of_objects [get_bd_addr_spaces accel/m_axi]]"
validate_bd_design
save_bd_design

set bd_file [get_files system.bd]
set_property synth_checkpoint_mode None $bd_file
generate_target all $bd_file
make_wrapper -files $bd_file -top
add_files -norecurse [file join $build_dir cpsnn_lenet.gen sources_1 bd system hdl system_wrapper.v]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

set_property STEPS.SYNTH_DESIGN.TCL.PRE [file join $script_dir pre_synth_threads.tcl] [get_runs synth_1]
if {$flatten ne ""} { set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY $flatten [get_runs synth_1] }
if {$directive ne ""} { set_property STEPS.SYNTH_DESIGN.ARGS.DIRECTIVE $directive [get_runs synth_1] }
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed: [get_property STATUS [get_runs synth_1]]" }
# e.g. -impl_strategy Performance_ExplorePostRoutePhysOpt when a nearly full device leaves a few paths short
if {$impl_strategy ne ""} { set_property strategy $impl_strategy [get_runs impl_1] }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
open_run impl_1

# the gate arrays are row pairs on RAM32M (cpsnn_gate_pair): every lane's z register and every primitive must survive
set fc_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_fc*u_pair*z_reg*}]]
set c3_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_c3*u_pair*z_reg*}]]
set fc_m [llength [get_cells -quiet -hierarchical -filter {REF_NAME == RAM32M && NAME =~ *u_fc*}]]
set c3_m [llength [get_cells -quiet -hierarchical -filter {REF_NAME == RAM32M && NAME =~ *u_c3*}]]
puts "SANITY fc_lane_ffs $fc_z  c3_lane_ffs $c3_z  fc_ram32m $fc_m  c3_ram32m $c3_m"
if {$fc_z < 2048 || $c3_z < 4800 || $fc_m < 344 || $c3_m < 800} {
    error "the gate arrays did not survive synthesis (fc z $fc_z, c3 z $c3_z, RAM32M fc $fc_m c3 $c3_m); this bitstream would be hollow"
}

report_utilization    -file [file join $report_dir utilization.rpt]
report_timing_summary -file [file join $report_dir timing_summary.rpt] -max_paths 20
report_timing -sort_by group -max_paths 20 -path_type full -file [file join $report_dir timing_paths.rpt]
report_drc            -file [file join $report_dir drc.rpt]
write_hw_platform -fixed -include_bit -force [file join $report_dir cpsnn_lenet.xsa]
set bit [file join $build_dir cpsnn_lenet.runs impl_1 system_wrapper.bit]
if {![file exists $bit]} { error "no bitstream produced: $bit" }
file copy -force $bit [file join $report_dir cpsnn_lenet.bit]

proc util_row {text name} {
    foreach line [split $text \n] {
        set cells [split $line |]
        if {[llength $cells] < 3} { continue }
        if {[string trim [lindex $cells 1]] eq $name} { return [string trim [lindex $cells 2]] }
    }
    return "?"
}
set util [report_utilization -return_string]
set fh [open [file join $report_dir summary.txt] w]
foreach {k v} [list part $part top $top freq_mhz $freq_mhz tag $tag impl_strategy [get_property strategy [get_runs impl_1]] \
    lut [util_row $util "Slice LUTs"] lutram [util_row $util "LUT as Memory"] \
    ff [util_row $util "Slice Registers"] dsp [util_row $util "DSPs"] bram36 [util_row $util "Block RAM Tile"] \
    wns_ns [get_property STATS.WNS [get_runs impl_1]] whs_ns [get_property STATS.WHS [get_runs impl_1]] \
    tns_ns [get_property STATS.TNS [get_runs impl_1]] status [get_property STATUS [get_runs impl_1]]] {
    puts $fh "$k $v"
    puts "SUMMARY $k $v"
}
close $fh
puts "CPSNN_BUILD_STATUS=[get_property STATUS [get_runs impl_1]]"
puts "bitstream -> [file join $report_dir cpsnn_lenet.bit]"
