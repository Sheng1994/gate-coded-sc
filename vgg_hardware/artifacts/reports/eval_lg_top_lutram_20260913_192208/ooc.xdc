create_clock -name clk -period 7.0 [get_ports clk]
set_input_delay  -clock clk 1.0 [filter [all_inputs] {NAME != clk}]
set_output_delay -clock clk 1.0 [all_outputs]
