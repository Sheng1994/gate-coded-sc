// Lane-sliced memory: WORDS words of LANES x LANE_BITS, one write port with a
// per-lane enable and one synchronous read port that returns the whole word.
// Every lane is its own array so Vivado can give each one its own write enable
// (distributed RAM for the small buffers, block RAM for the FC gate store).
// The initial loop matters: levels past a layer's fan-in are read by the FC
// engine and must be a defined value, not X, even though their gates are FALSE.
// REG_ADDR = 1: raddr is the read address one clock early and every lane registers its own copy (dont_touch keeps
// them apart), so no single register drives every block RAM; the read then answers one clock later than with 0.
module cpsnn_lane_mem #(
    parameter WORDS     = 64,
    parameter LANES     = 8,
    parameter LANE_BITS = 5,
    parameter ADDR_W    = $clog2(WORDS),
    parameter REG_ADDR  = 0,
    // REG_WRITE = 1: the write (enable, address, data) passes one per-lane register, so the write lands a clock later
    parameter REG_WRITE = 0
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
            wire [ADDR_W-1:0] ra;
            if (REG_ADDR) begin : ra_reg
                (* dont_touch = "true" *) reg [ADDR_W-1:0] r;
                always @(posedge clk) r <= raddr;
                assign ra = r;
            end else begin : ra_wire
                assign ra = raddr;
            end
            wire                 we_l;
            wire [ADDR_W-1:0]    wa_l;
            wire [LANE_BITS-1:0] wd_l;
            if (REG_WRITE) begin : wr_reg
                reg w;
                (* dont_touch = "true" *) reg [ADDR_W-1:0] a;
                (* dont_touch = "true" *) reg [LANE_BITS-1:0] d;
                always @(posedge clk) begin w <= we && wlane[l]; a <= waddr; d <= wdata[l*LANE_BITS +: LANE_BITS]; end
                assign we_l = w; assign wa_l = a; assign wd_l = d;
            end else begin : wr_wire
                assign we_l = we && wlane[l]; assign wa_l = waddr; assign wd_l = wdata[l*LANE_BITS +: LANE_BITS];
            end
            integer i;
            initial for (i = 0; i < WORDS; i = i + 1) mem[i] = {LANE_BITS{1'b0}};
            always @(posedge clk) begin
                if (we_l) mem[wa_l] <= wd_l;
                q <= mem[ra];
            end
            assign rdata[l*LANE_BITS +: LANE_BITS] = q;
        end
    endgenerate
endmodule
