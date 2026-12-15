set clk [get_ports -quiet {clk s_axi_aclk}]
create_clock -name aclk -period 10.0 $clk
set_input_delay  -clock aclk 1.0 [filter [all_inputs] {NAME !~ *clk*}]
set_output_delay -clock aclk 1.0 [all_outputs]
