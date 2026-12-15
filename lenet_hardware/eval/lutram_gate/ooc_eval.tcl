# Out-of-context synthesis, placement and routing of one LeNet gate-array variant (eval/lutram_gate/lg_lenet.v) on the
# xc7z020: LUT / LUTRAM / FF / Slice use and post-route slack.  Evaluation only; eval/lutram_gate/run_ooc.sh drives it.
#
#   vivado -mode batch -source eval/lutram_gate/ooc_eval.tcl -tclargs -top lg_fc_lut -min_z 2048 [-period 7.0] [-outdir <dir>]
set part    xc7z020clg400-1
set period  7.0
set top     ""
set min_z   1
set outdir  ""
set threads 4
for {set i 0} {$i < [llength $argv]} {incr i 2} {
    set opt [lindex $argv $i]
    set val [lindex $argv [expr {$i + 1}]]
    switch -- $opt {
        -top     { set top $val }
        -min_z   { set min_z $val }
        -period  { set period $val }
        -outdir  { set outdir $val }
        -part    { set part $val }
        -threads { set threads $val }
        default  { puts "ERROR: unknown option $opt"; exit 1 }
    }
}
if {$top eq ""} { puts "ERROR: pass -top lg_fc_ff | lg_fc_lut | lg_c3_ff | lg_c3_lut"; exit 1 }
if {$outdir eq ""} { set outdir "artifacts/reports/eval_${top}_[clock format [clock seconds] -format %Y%m%d_%H%M%S]" }
# Never overwrite a finished run.
if {[file exists [file join $outdir post_route.dcp]]} { puts "ERROR: $outdir already holds post_route.dcp"; exit 1 }
file mkdir $outdir
set_param general.maxThreads $threads

read_verilog [list rtl/cpsnn_popcount.v rtl/cpsnn_gate_row.v rtl/debruijn4.v \
    eval/lutram_gate/lg_gate_pair.v eval/lutram_gate/lg_lenet.v]
set xdc "$outdir/ooc.xdc"
set fh [open $xdc w]
puts $fh "create_clock -name clk -period $period \[get_ports clk\]"
puts $fh "set_input_delay  -clock clk 1.0 \[filter \[all_inputs\] {NAME != clk}\]"
puts $fh "set_output_delay -clock clk 1.0 \[all_outputs\]"
close $fh
read_xdc -mode out_of_context $xdc
synth_design -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -file "$outdir/utilization_synth.rpt"
set lanes [llength [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ *z_reg*}]]
puts "SANITY lane_z_ffs $lanes (expected >= $min_z)"
if {$lanes < $min_z} { puts "ERROR: the array did not survive synthesis ($lanes / $min_z lane FFs)"; exit 1 }
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force "$outdir/post_route.dcp"
report_utilization -file "$outdir/utilization.rpt"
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
set refs {}
foreach c [get_cells -quiet -hierarchical -filter {PRIMITIVE_GROUP == DMEM}] { dict incr refs [get_property REF_NAME $c] }
set fh [open "$outdir/summary.txt" w]
foreach {k v} [list part $part top $top period_ns $period \
    lut [util_row $util "Slice LUTs"] lut_logic [util_row $util "LUT as Logic"] lutram [util_row $util "LUT as Memory"] \
    ff [util_row $util "Slice Registers"] f7mux [util_row $util "F7 Muxes"] bram36 [util_row $util "Block RAM Tile"] \
    slices [util_row $util "Slice"] dmem_cells $refs wns_ns $wns fmax_mhz [format %.1f $fmax]] {
    puts $fh "$k $v"
    puts "SUMMARY $k $v"
}
close $fh
puts "OOC implementation done -> $outdir"
