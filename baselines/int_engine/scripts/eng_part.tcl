# Area partition of the engine instance inside a routed OOC accelerator checkpoint (same method as
# neuron_unit_compare/scripts/ooc_part.tcl: every LUT site split evenly between the cells it holds, FFs and CARRY4s
# counted per cell), by hierarchical cell name.  Usage: vivado -mode batch -source eng_part.tcl -tclargs <dcp> <out.csv>
set dcp [lindex $argv 0]; set out [lindex $argv 1]
open_checkpoint $dcp
# first match wins (patterns on the cell name below the engine instance)
set rules {
  {syn_lutram   {u_pair/.*(RAM32M|ram|mem)}}
  {reduction    {u_pair/}}
  {b2s_window   {(^|[/.])(b2s|u_seq|l_sh|lact|sh_we|seq_state|xb|rslot|gw_slot|gw_grp|gw_j)([\[._/]|$)}}
  {syn_lane     {row\[\d+\]\.(lane|c1)}}
  {reduction    {row\[\d+\]\.(c2|c3)}}
  {accumulator  {(^|[/.])(acc|tile_count|v_pipe|f_pipe|l_pipe)([\[._/]|$)}}
  {threshold    {neuron\[\d+\]|(^|[/.])(u_n|thr_k|thr_act|thr_beat|thr_start|t_raddr|thr_b|thr_yo|thr_xo|thr_s|thr_b_d|thr_yo_d|thr_xo_d|thr_s_d)([\[._/]|$)}}
  {input_regs   {(^|[/.])(e_act|e_gate)([\[._/]|$)}}
  {pool_write   {(^|[/.])(pmax|wq|wq_act|wq_k|wq_addr|act_wdata|act_waddr|act_we|wr_base|wr_base_d)([\[._/]|$)}}
  {readout      {(^|[/.])(am_act|am_v|am_i|am_si|am_best|am_sc|rb|rb_v|res_valid|res_pred|res_counts)([\[._/]|$)}}
  {addr_control {.}}
}
proc classify {nm rules} { foreach r $rules { if {[regexp -- [lindex $r 1] $nm]} { return [lindex $r 0] } }; return other }
set eng [get_cells -hier -filter {NAME =~ *u_eng && !IS_PRIMITIVE}]
puts "engine instance: $eng"
set pre "$eng/"
set luts [get_cells -hier -filter "IS_PRIMITIVE && PRIMITIVE_GROUP == LUT && NAME =~ ${pre}*"]
set lram [get_cells -hier -filter "IS_PRIMITIVE && PRIMITIVE_GROUP == DMEM && NAME =~ ${pre}*"]
array set site_n {}; array set lut {}; array set ff {}; array set cy {}
foreach c [concat $luts $lram] {
  set k "[get_property SITE $c]/[string index [lindex [split [get_property BEL $c] .] end] 0]"
  if {[info exists site_n($k)]} { incr site_n($k) } else { set site_n($k) 1 }
}
foreach c [concat $luts $lram] {
  set k "[get_property SITE $c]/[string index [lindex [split [get_property BEL $c] .] end] 0]"
  set cl [classify [string range $c [string length $pre] end] $rules]
  if {![info exists lut($cl)]} { set lut($cl) 0.0 }
  set lut($cl) [expr {$lut($cl) + 1.0 / $site_n($k)}]
}
foreach c [get_cells -hier -filter "IS_PRIMITIVE && PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ ${pre}*"] {
  set cl [classify [string range $c [string length $pre] end] $rules]
  if {[info exists ff($cl)]} { incr ff($cl) } else { set ff($cl) 1 }
}
foreach c [get_cells -hier -filter "IS_PRIMITIVE && PRIMITIVE_GROUP == CARRY && NAME =~ ${pre}*"] {
  set cl [classify [string range $c [string length $pre] end] $rules]
  if {[info exists cy($cl)]} { incr cy($cl) } else { set cy($cl) 1 }
}
set fh [open $out w]
puts $fh "part,lut_sites,ff,carry4"
foreach cl [lsort -unique [concat [array names lut] [array names ff] [array names cy]]] {
  set l [expr {[info exists lut($cl)] ? $lut($cl) : 0}]; set f [expr {[info exists ff($cl)] ? $ff($cl) : 0}]
  set y [expr {[info exists cy($cl)] ? $cy($cl) : 0}]
  puts $fh "$cl,[format %.1f $l],$f,$y"; puts "PART $cl lut=[format %.1f $l] ff=$f carry=$y"
}
close $fh
# a sample of the catch-all class, to check the rules
set fh [open "[file rootname $out]_addr_control_names.txt" w]
array set hist {}
foreach c [concat $luts [get_cells -hier -filter "IS_PRIMITIVE && PRIMITIVE_GROUP == FLOP_LATCH && NAME =~ ${pre}*"]] {
  set nm [string range $c [string length $pre] end]
  if {[classify $nm $rules] ne "addr_control"} continue
  regsub -all {\[\d+\]} $nm {[]} k; regsub {_i_\d+.*$} $k {} k; regsub {_reg.*$} $k {} k
  if {[info exists hist($k)]} { incr hist($k) } else { set hist($k) 1 }
}
foreach k [lsort [array names hist]] { puts $fh "$hist($k) $k" }
close $fh
puts "LUT cells [llength $luts] LUTRAM cells [llength $lram]"
