# Out-of-context synthesis of the LeNet gate accelerator: real LUT/FF/BRAM and fmax.
#
#   fpga/run_remote.sh fpga/microzed/synth_ooc.tcl -tclargs -period 10.0
#   ... -tclargs -period 7.0 -generic P=64 -impl 1      top generics ("K=V K=V"), then OOC place + route
#
# Sources come from fpga/vgg_axil_top.f; the top is read from its header.
set part      xc7z020clg400-1
set period    10.0
set flist     fpga/vgg_axil_top.f
set top       ""
set outdir    ""
set threads   16
set flatten   none
set directive Default
set generic   ""
set impl      0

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
        -generic   { set generic $val }
        -impl      { set impl $val }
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
foreach g $generic { lappend cmd -generic $g }
eval $cmd
write_checkpoint -force "$outdir/post_synth.dcp"

# The gate array must survive: P x 256 lane registers (P from -generic, default 32).
set rows 32
foreach g $generic { if {[regexp {^P=(\d+)$} $g -> v]} { set rows $v } }
set engine 0
foreach g $generic { if {[regexp {^ENGINE=(\d+)$} $g -> v]} { set engine $v } }
if {$engine == 1} {
    # level domain: every row keeps its 9-bit clock sum (row[*].c3)
    set need [expr {$rows * 9}]
    set eng_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_eng*row*c3_reg*}]]
} else {
    set need [expr {$rows * 256}]
    set eng_z [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *u_eng*u_pair*z_reg*}]]
}
puts "SANITY engine_array_ffs $eng_z"
if {$eng_z < $need} { puts "ERROR: the array did not survive synthesis ($eng_z / $need FFs)"; exit 1 }
if {$impl} {
    opt_design
    place_design
    phys_opt_design
    route_design
    write_checkpoint -force "$outdir/post_route.dcp"
}
report_utilization    -file "$outdir/utilization.rpt"
report_utilization -hierarchical -hierarchical_depth 3 -file "$outdir/utilization_hier.rpt"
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
foreach {k v} [list part $part top $top period_ns $period generic [join $generic ,] stage [expr {$impl ? "route" : "synth"}] \
    lut [util_row $util "Slice LUTs*"] lutram [util_row $util "LUT as Memory"] \
    ff [util_row $util "Slice Registers"] dsp [util_row $util "DSPs"] bram36 [util_row $util "Block RAM Tile"] \
    wns_ns $wns fmax_mhz [format %.3f $fmax]] {
    puts $fh "$k $v"
    puts "SUMMARY $k $v"
}
close $fh
puts "OOC synth done -> $outdir"
