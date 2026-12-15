# Runs before synth_design inside the project run (bd_lenet.tcl).
set n 16
if {[info exists ::env(CPSNN_SYNTH_THREADS)]} { set n $::env(CPSNN_SYNTH_THREADS) }
set_param general.maxThreads $n
puts "pre-synth hook: general.maxThreads = $n"
# A multi-driven register is how the previous design lost its datapath quietly.
set_msg_config -id {Synth 8-6859} -new_severity ERROR
set_msg_config -id {Synth 8-6858} -new_severity ERROR
