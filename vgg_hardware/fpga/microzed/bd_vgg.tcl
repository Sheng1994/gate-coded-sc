# Full MicroZed 7020 implementation: PS7 + the VGG16 gate accelerator on
# M_AXI_GP0 (AXI4-Lite, 64 KB at 0x43c00000) and S_AXI_HP0 (the gate packet
# stream from DDR), bitstream at the end.
#
#   fpga/run_remote.sh fpga/microzed/bd_vgg.tcl -tclargs -tag first [-batch 2]
#
# Every build gets its own artifact directory and refuses to overwrite one that
# already holds a bitstream (a previous project lost its only board-verified
# bitstream that way).  The board's FSBL fixes FCLK0 at 100 MHz whatever the
# block design says, so the constraint is 100 MHz.
set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize [file join $script_dir ../..]]
set part      xc7z020clg400-1
set flist     [file join $root_dir fpga/vgg_axil_top.f]
set freq_mhz  100
set jobs      4
set flatten   none
set directive Default
set impl_strategy ""        ;# e.g. Performance_ExplorePostRoutePhysOpt (default: Vivado's default strategy)
set tag       ""
set ctrl_base 0x43c00000
set batch     2
set engine    0            ;# 0: gate streams (cpsnn_vgg_engine), 1: level domain (cpsnn_vgg_engine_ld)
set m1_port   hp2          ;# the second read master: hp2 (own AFI + DDR port) or hp0 (shares HP0 through a 2:1 interconnect)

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
        -batch     { set batch     $val }
        -m1        { set m1_port   $val }
        -engine    { set engine    $val }
        default    { puts "ERROR: unknown option $opt"; exit 1 }
    }
}
if {$tag eq ""} { set tag [clock format [clock seconds] -format %Y%m%d_%H%M%S] }
set build_dir  [file join $root_dir build cpsnn_vgg_$tag]
set report_dir [file join $root_dir artifacts reports microzed_vgg_f${freq_mhz}_$tag]
if {[file exists [file join $report_dir cpsnn_vgg.bit]]} {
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
puts "BD build: engine=$engine top=$top ([llength $sources] files) freq=$freq_mhz tag=$tag"

if {[info exists ::env(MICROZED_BOARD_REPO)]} {
    set board_repo $::env(MICROZED_BOARD_REPO)
} elseif {[file isdirectory /home/sheng/Work/rsicvacc/references/avnet-bdf]} {
    set board_repo /home/sheng/Work/rsicvacc/references/avnet-bdf
} else {
    error "Set MICROZED_BOARD_REPO to the directory holding microzed_7020/1.4/board.xml"
}
set_param board.repoPaths [list $board_repo]

create_project -force cpsnn_vgg $build_dir -part $part
set_property BOARD_PART avnet-tria:microzed_7020:part0:1.4 [current_project]
set_property target_language Verilog [current_project]
add_files -norecurse $sources
set header [file join $root_dir rtl/cpsnn_vgg_regs.vh]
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
if {$m1_port eq "hp2"} {
    set_property -dict [list CONFIG.PCW_USE_S_AXI_HP2 {1} CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64}] $ps7
} elseif {$m1_port ne "hp0"} {
    error "-m1 must be hp2 or hp0, got $m1_port"
}

set acc [create_bd_cell -type module -reference $top accel]
set_property CONFIG.BATCH $batch $acc
set_property CONFIG.ENGINE $engine $acc
# the frequency the PS7 actually derives (e.g. 1000 MHz / 7 for -freq 142.857143), so the interfaces match FCLK0
set fclk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins ps7/FCLK_CLK0]]
puts "FCLK0 as configured: $fclk_hz Hz"
foreach ifc {accel/s_axi accel/m_axi accel/m1_axi} {
    set_property CONFIG.FREQ_HZ $fclk_hz [get_bd_intf_pins $ifc]
}

# the two packet halves: -m1 hp2 puts the second reader on HP2 (its own AFI and DDR controller port; HP0/HP1 share
# one), -m1 hp0 merges both readers into HP0 through a 2:1 interconnect (no extra bandwidth; a control experiment)
set gp  [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 gp_ic]
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] $gp
set hp  [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 hp_ic]
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI [expr {$m1_port eq "hp0" ? 2 : 1}]] $hp
set ics {gp_ic hp_ic}
if {$m1_port eq "hp2"} {
    set hp2 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 hp2_ic]
    set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] $hp2
    lappend ics hp2_ic
}
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst0]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins gp_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins gp_ic/M00_AXI] [get_bd_intf_pins accel/s_axi]
connect_bd_intf_net [get_bd_intf_pins accel/m_axi] [get_bd_intf_pins hp_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins hp_ic/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
if {$m1_port eq "hp2"} {
    connect_bd_intf_net [get_bd_intf_pins accel/m1_axi] [get_bd_intf_pins hp2_ic/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins hp2_ic/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP2]
} else {
    connect_bd_intf_net [get_bd_intf_pins accel/m1_axi] [get_bd_intf_pins hp_ic/S01_AXI]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins hp_ic/S01_ACLK]
}
foreach pin {ACLK S00_ACLK M00_ACLK} {
    foreach ic $ics { connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins $ic/$pin] }
}
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/S_AXI_HP0_ACLK]
if {$m1_port eq "hp2"} { connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/S_AXI_HP2_ACLK] }
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins rst0/slowest_sync_clk]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins accel/s_axi_aclk]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst0/ext_reset_in]
foreach pin {ARESETN S00_ARESETN M00_ARESETN} {
    foreach ic $ics { connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins $ic/$pin] }
}
if {$m1_port eq "hp0"} { connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins hp_ic/S01_ARESETN] }
connect_bd_net [get_bd_pins rst0/peripheral_aresetn] [get_bd_pins accel/s_axi_aresetn]
connect_bd_net [get_bd_pins accel/irq] [get_bd_pins ps7/IRQ_F2P]

assign_bd_address
set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data] -filter {NAME =~ "*accel*"}]
if {[llength $seg] != 1} { error "expected one accelerator segment, got: $seg" }
set_property offset $ctrl_base [lindex $seg 0]
set_property range 64K [lindex $seg 0]
puts "CPSNN_CTRL_SEGMENT=[lindex $seg 0] offset=$ctrl_base"
puts "CPSNN_HP0_SEGMENTS=[get_bd_addr_segs -of_objects [get_bd_addr_spaces accel/m_axi]]"
puts "CPSNN_M1_SEGMENTS ($m1_port)=[get_bd_addr_segs -of_objects [get_bd_addr_spaces accel/m1_axi]]"
validate_bd_design
save_bd_design

set bd_file [get_files system.bd]
set_property synth_checkpoint_mode None $bd_file
generate_target all $bd_file
make_wrapper -files $bd_file -top
add_files -norecurse [file join $build_dir cpsnn_vgg.gen sources_1 bd system hdl system_wrapper.v]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

set_property STEPS.SYNTH_DESIGN.TCL.PRE [file join $script_dir pre_synth_threads.tcl] [get_runs synth_1]
if {$flatten ne ""} { set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY $flatten [get_runs synth_1] }
if {$directive ne ""} { set_property STEPS.SYNTH_DESIGN.ARGS.DIRECTIVE $directive [get_runs synth_1] }
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed: [get_property STATUS [get_runs synth_1]]" }
if {$impl_strategy ne ""} { set_property strategy $impl_strategy [get_runs impl_1] }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
open_run impl_1

if {$engine == 1} {
    # level domain: every one of the 32 rows keeps its 9-bit clock sum (row[*].c3)
    set eng_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_eng*row*c3_reg*}]]
    puts "SANITY engine_row_sum_ffs $eng_z"
    if {$eng_z < 288} { error "the level array did not survive synthesis ($eng_z / 288 row-sum FFs); this bitstream would be hollow" }
} else {
    set eng_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_eng*u_pair*z_reg*}]]
    set eng_ram [llength [get_cells -quiet -hierarchical -filter {REF_NAME == RAM32M && NAME =~ *u_eng*u_pair*}]]
    puts "SANITY engine_lane_ffs $eng_z engine_ram32m $eng_ram"
    if {$eng_z < 8192} { error "the gate array did not survive synthesis ($eng_z / 8192 lane FFs); this bitstream would be hollow" }
}

report_utilization    -file [file join $report_dir utilization.rpt]
report_timing_summary -file [file join $report_dir timing_summary.rpt] -max_paths 20
report_timing -sort_by group -max_paths 20 -path_type full -file [file join $report_dir timing_paths.rpt]
report_timing -max_paths 200 -nworst 1 -unique_pins -path_type summary -file [file join $report_dir timing_top200.rpt]
report_drc            -file [file join $report_dir drc.rpt]
write_hw_platform -fixed -include_bit -force [file join $report_dir cpsnn_vgg.xsa]
set bit [file join $build_dir cpsnn_vgg.runs impl_1 system_wrapper.bit]
if {![file exists $bit]} { error "no bitstream produced: $bit" }
file copy -force $bit [file join $report_dir cpsnn_vgg.bit]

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
foreach {k v} [list part $part top $top freq_mhz $freq_mhz tag $tag \
    lut [util_row $util "Slice LUTs"] lutram [util_row $util "LUT as Memory"] \
    ff [util_row $util "Slice Registers"] dsp [util_row $util "DSPs"] bram36 [util_row $util "Block RAM Tile"] \
    wns_ns [get_property STATS.WNS [get_runs impl_1]] whs_ns [get_property STATS.WHS [get_runs impl_1]] \
    tns_ns [get_property STATS.TNS [get_runs impl_1]] status [get_property STATUS [get_runs impl_1]]] {
    puts $fh "$k $v"
    puts "SUMMARY $k $v"
}
close $fh
puts "CPSNN_BUILD_STATUS=[get_property STATUS [get_runs impl_1]]"
puts "bitstream -> [file join $report_dir cpsnn_vgg.bit]"
