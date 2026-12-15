// One row of the bit-serial gate array: Q synapses sharing one accumulator.
// A synapse is its 4-bit gate number read as a truth table, g = {f00,f01,f10,f11},
// so z = g[3 - (2X + R)]: no decoding, one LUT6 per lane.  The row's popcount
// follows.  Latency from x to count is 4 clocks.
// The select is written as an explicit 4:1 mux on constant bit indices: the equivalent computed part-select
// gate[4*i + 3 - {x, r}] was synthesised as a wide mux (a fanout-35 decode plus a MUXF7/F8 chain) that set the
// VGG engine's clock.
module cpsnn_gate_row #(
    parameter Q = 128,
    parameter W = 8
) (
    input  wire           clk,
    input  wire [Q-1:0]   x,       // activation bits X_i(t)
    input  wire           r,       // the layer's shared source bit R(t)
    input  wire [4*Q-1:0] gate,    // gate number of every lane
    output wire [W-1:0]   count    // number of lanes whose z(t) was 1
);
    reg [Q-1:0] z;
    integer i;
    always @(posedge clk)
        for (i = 0; i < Q; i = i + 1)
            z[i] <= x[i] ? (r ? gate[4*i] : gate[4*i + 1]) : (r ? gate[4*i + 2] : gate[4*i + 3]);
    cpsnn_popcount #(.N(Q), .W(W)) u_pc (.clk(clk), .bits(z), .count(count));
endmodule
