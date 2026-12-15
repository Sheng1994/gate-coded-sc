// Pipelined population count, three register stages:
//   1. groups of 6 bits -> 3-bit sums (one LUT6 per output bit)
//   2. groups of 4 of those -> 5-bit sums
//   3. the remaining sums added in a chain (at most 7 terms for N = 150)
// Latency 3.  W must hold N.
module cpsnn_popcount #(
    parameter N = 128,
    parameter W = 8
) (
    input  wire         clk,
    input  wire [N-1:0] bits,
    output reg  [W-1:0] count
);
    localparam G1 = (N + 5) / 6;
    localparam G2 = (G1 + 3) / 4;
    wire [6*G1-1:0] pb = {{(6*G1-N){1'b0}}, bits};
    reg  [2:0] s1 [0:4*G2-1];
    reg  [4:0] s2 [0:G2-1];
    reg  [W-1:0] acc;
    integer i, j;
    always @(posedge clk) begin
        for (i = 0; i < 4*G2; i = i + 1)
            s1[i] <= (i < G1) ? (pb[6*i] + pb[6*i+1] + pb[6*i+2] + pb[6*i+3] + pb[6*i+4] + pb[6*i+5]) : 3'd0;
        for (j = 0; j < G2; j = j + 1)
            s2[j] <= s1[4*j] + s1[4*j+1] + s1[4*j+2] + s1[4*j+3];
        acc = {W{1'b0}};
        for (j = 0; j < G2; j = j + 1) acc = acc + s2[j];
        count <= acc;
    end
endmodule
