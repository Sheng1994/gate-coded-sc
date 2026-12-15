# Out-of-context synthesis of the LeNet gate accelerator: real LUT/FF/BRAM and fmax.
#
#   fpga/run_remote.sh fpga/microzed/synth_ooc.tcl -tclargs -period 10.0
#
# Sources come from fpga/lenet_axil_top.f; the top is read from its header.
set part      xc7z020clg400-1
set period    10.0
set flist     fpga/lenet_axil_top.f
set top       ""
set outdir    ""
set threads   16
set flatten   none
set directive Default

for {set i 0} {$i < [llength $argv]} {incr i 2} {
    set opt [lindex $argv $i]
    set val [lindex $argv [expr {$i + 1}]]
    switch -- $opt {
        -f        -
        -filelist  { set flist  $val }
        -part      { set part   $val }
        -period    { set period $val }
        -top       { set top    $val }
        -outdir    { set outdir $val }
        -threads   { set threads $val }
        -flatten   { set flatten $val }
        -directive { set directive $val }
        default    { puts "ERROR: unknown option $opt"; exit 1 }
    }
}

if {![file exists $flist]} { puts "ERROR: no such file list: $flist"; exit 1 }
set sources {}
set fh [open $flist r]
foreach line [split [read $fh] \n] {
    set line [string trim $line]
    if {$line eq ""} { continue }
    if {[string index $line 0] eq "#"} {
        if {$top eq "" && [regexp {Vivado file list:\s*(\S+)} $line -> name]} { set top $name }
        continue
    }
    if {![file exists $line]} { puts "ERROR: $flist lists a missing file: $line"; exit 1 }
    lappend sources $line
}
close $fh
if {$top eq ""} { puts "ERROR: $flist names no top; pass -top"; exit 1 }
if {$outdir eq ""} {
    set outdir "artifacts/reports/ooc_${top}_[clock format [clock seconds] -format %Y%m%d_%H%M%S]"
}
# Never overwrite a finished run: its checkpoint and reports are the only record.
if {[file exists [file join $outdir post_synth.dcp]]} {
    puts "ERROR: $outdir already holds post_synth.dcp; pass a different -outdir"
    exit 1
}
file mkdir $outdir
puts "OOC synth: top=$top list=$flist ([llength $sources] files) part=$part period=${period}ns"

read_verilog $sources
set xdc "$outdir/ooc.xdc"
set fh [open $xdc w]
puts $fh "set clk \[get_ports -quiet {clk s_axi_aclk}\]"
puts $fh "create_clock -name aclk -period $period \$clk"
puts $fh "set_input_delay  -clock aclk 1.0 \[filter \[all_inputs\] {NAME !~ *clk*}\]"
puts $fh "set_output_delay -clock aclk 1.0 \[all_outputs\]"
close $fh
read_xdc -mode out_of_context $xdc
if {$threads > 0} { set_param general.maxThreads $threads }
set_msg_config -id {Synth 8-6859} -new_severity ERROR
set_msg_config -id {Synth 8-6858} -new_severity ERROR
set cmd [list synth_design -top $top -part $part -mode out_of_context -include_dirs [list [file normalize rtl]]]
if {$flatten ne ""} { lappend cmd -flatten_hierarchy $flatten }
if {$directive ne ""} { lappend cmd -directive $directive }
eval $cmd
write_checkpoint -force "$outdir/post_synth.dcp"

# The gate arrays must survive: 2,048 FC lanes (z registers) and the 9,600-bit C3 gate register.
set fc_z  [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_fc*u_row*z_reg*}]]
set c3_g  [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_c3*gates_reg*}]]
set c1_z  [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_c1*u_row*z_reg*}]]
puts "SANITY fc_lane_ffs $fc_z  c3_gate_ffs $c3_g  c1_lane_ffs $c1_z"
if {$fc_z < 2048 || $c3_g < 9600 || $c1_z < 1200} {
    puts "ERROR: the gate arrays did not survive synthesis (fc z $fc_z / 2048, c3 gates $c3_g / 9600, c1 z $c1_z / 1200)"
    exit 1
}
report_utilization    -file "$outdir/utilization.rpt"
report_timing_summary -file "$outdir/timing_summary.rpt" -max_paths 10
report_timing -sort_by group -max_paths 10 -path_type full -file "$outdir/timing_paths.rpt"

proc util_row {text name} {
    foreach line [split $text \n] {
        set cells [split $line |]
        if {[llength $cells] < 3} { continue }
        if {[string trim [lindex $cells 1]] eq $name} { return [string trim [lindex $cells 2]] }
    }
    return "?"
}
set util [report_utilization -return_string]
set path [get_timing_paths -delay_type max -max_paths 1]
set wns  [expr {[llength $path] ? [get_property SLACK $path] : ""}]
set fmax [expr {$wns eq "" ? 0.0 : 1000.0 / ($period - $wns)}]
set fh [open "$outdir/summary.txt" w]
foreach {k v} [list part $part top $top period_ns $period \
    lut [util_row $util "Slice LUTs*"] lutram [util_row $util "LUT as Memory"] \
    ff [util_row $util "Slice Registers"] dsp [util_row $util "DSPs"] bram36 [util_row $util "Block RAM Tile"] \
    wns_ns $wns fmax_mhz [format %.3f $fmax]] {
    puts $fh "$k $v"
    puts "SUMMARY $k $v"
}
close $fh
puts "OOC synth done -> $outdir"
