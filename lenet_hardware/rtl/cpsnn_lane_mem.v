// Lane-sliced memory: WORDS words of LANES x LANE_BITS, one write port with a
// per-lane enable and one synchronous read port that returns the whole word.
// Every lane is its own array so Vivado can give each one its own write enable
// (distributed RAM for the small buffers, block RAM for the FC gate store).
// The initial loop matters: levels past a layer's fan-in are read by the FC
// engine and must be a defined value, not X, even though their gates are FALSE.
module cpsnn_lane_mem #(
    parameter WORDS     = 64,
    parameter LANES     = 8,
    parameter LANE_BITS = 5,
    parameter ADDR_W    = $clog2(WORDS)
) (
    input  wire                       clk,
    input  wire                       we,
    input  wire [ADDR_W-1:0]          waddr,
    input  wire [LANES-1:0]           wlane,
    input  wire [LANES*LANE_BITS-1:0] wdata,
    input  wire [ADDR_W-1:0]          raddr,
    output wire [LANES*LANE_BITS-1:0] rdata
);
    genvar l;
    generate
        for (l = 0; l < LANES; l = l + 1) begin : lane
            reg [LANE_BITS-1:0] mem [0:WORDS-1];
            reg [LANE_BITS-1:0] q;
            integer i;
            initial for (i = 0; i < WORDS; i = i + 1) mem[i] = {LANE_BITS{1'b0}};
            always @(posedge clk) begin
                if (we && wlane[l]) mem[waddr] <= wdata[l*LANE_BITS +: LANE_BITS];
                q <= mem[raddr];
            end
            assign rdata[l*LANE_BITS +: LANE_BITS] = q;
        end
    endgenerate
endmodule
