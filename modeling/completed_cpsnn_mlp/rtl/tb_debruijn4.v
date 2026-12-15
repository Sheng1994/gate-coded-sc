`timescale 1ns/1ps
// Self-checking testbench: two full periods must reproduce the expected 16-state sequence, every state must
// appear exactly once per period, and r_bit must equal (state < 8).
module tb_debruijn4;
    reg clk = 0, rst = 1, en = 0;
    wire [3:0] state;
    wire r_bit;
    debruijn4 #(.START(4'd1)) dut (.clk(clk), .rst(rst), .en(en), .state(state), .r_bit(r_bit));
    always #5 clk = ~clk;

    reg [3:0] expected [0:15];
    reg [15:0] seen;
    integer t, errors;
    initial begin
        expected[0]=1;  expected[1]=3;  expected[2]=7;   expected[3]=15;
        expected[4]=14; expected[5]=13; expected[6]=10;  expected[7]=5;
        expected[8]=11; expected[9]=6;  expected[10]=12; expected[11]=9;
        expected[12]=2; expected[13]=4; expected[14]=8;  expected[15]=0;
        errors = 0;
        @(posedge clk); #1 rst = 0; en = 1;
        for (t = 0; t < 32; t = t + 1) begin
            if (t % 16 == 0) seen = 16'd0;
            if (state !== expected[t % 16]) begin
                $display("FAIL clock %0d: state %0d, expected %0d", t, state, expected[t % 16]);
                errors = errors + 1;
            end
            if (r_bit !== (state < 4'd8)) begin
                $display("FAIL clock %0d: r_bit %0b for state %0d", t, r_bit, state);
                errors = errors + 1;
            end
            seen[state] = 1'b1;
            if (t % 16 == 15 && seen !== 16'hFFFF) begin
                $display("FAIL period ending at clock %0d did not visit every state: %h", t, seen);
                errors = errors + 1;
            end
            $display("clock %2d  state %2d (%b)  R %0b", t, state, state, r_bit);
            @(posedge clk); #1;
        end
        if (errors == 0) $display("PASS: 32 clocks, period 16, all 16 states each period, R = (state < 8)");
        else             $display("FAILED with %0d errors", errors);
        $finish;
    end
endmodule
