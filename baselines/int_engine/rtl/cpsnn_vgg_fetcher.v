// Packet fetcher: walks the gate packet stream in DDR in (layer, output block)
// order and fills whichever half of the gate buffer is free.  Each packet is
// read through two AXI4 readers at once (two PS HP ports): half 0 holds 64-bit
// lanes 0 .. P/2-1 of every gate word and threshold rows 0 .. P/2-1, half 1
// lanes and rows P/2 .. P-1 (tools/pack_model.py).  Within a half: n_ib x 16
// gate words of P/2 beats (beat i -> word i / (P/2), lane i % (P/2)), then
// P/2 x 16 thresholds, one per beat ({dir at bit 31, T[16:0]}; beat j -> row
// j / 16, k = j % 16).  The packet is complete when both halves are.  Layers
// wrap around, so the next batch's first packets are prefetched during the
// current batch's last layers.
module cpsnn_vgg_fetcher #(
    parameter ADDR_WIDTH = 32,
    parameter P          = 32,
    parameter TW         = 18          // threshold lane {dir, T[TW-2:0]}
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  enable,          // model loaded, descriptors valid
    input  wire [ADDR_WIDTH-1:0] gate_base,
    input  wire [3:0]            n_layers,
    // descriptor lookup of the layer being fetched
    output reg  [3:0]            f_layer,
    input  wire [7:0]            f_n_ob,
    input  wire [7:0]            f_n_ib,
    input  wire [23:0]           f_pkt_bytes,
    // half handshake with the engine
    output reg  [1:0]            half_full,
    input  wire                  half_release,
    input  wire                  half_release_idx,
    // buffer writes, one port per packet half (lanes / threshold rows 0 .. P/2-1 and P/2 .. P-1)
    output reg                   g_we0, g_we1,
    output reg  [9:0]            g_waddr0, g_waddr1,
    output reg  [P/2-1:0]        g_wlane0, g_wlane1,
    output reg  [63:0]           g_wdata0, g_wdata1,
    output reg                   t_we0, t_we1,
    output reg  [4:0]            t_waddr0, t_waddr1,          // {half, k}
    output reg  [P/2-1:0]        t_wlane0, t_wlane1,
    output reg  [TW-1:0]         t_wdata0, t_wdata1,
    // the two AXI stream readers (one request each: the packet's two halves)
    output reg                   req_valid,
    output reg  [ADDR_WIDTH-1:0] req_addr0, req_addr1,
    output reg  [23:0]           req_bytes,
    input  wire                  beat_valid0, beat_valid1,
    input  wire [63:0]           beat_data0, beat_data1,
    input  wire                  stream_done0, stream_done1,
    output wire                  busy,
    output wire [31:0]           dbg               // {layer, ob, half_full, half, done1, done0, state} for the host
);
    localparam H  = P / 2;                     // lanes (beats per gate word) of one half
    localparam LH = $clog2(H);
    localparam S_IDLE = 2'd0, S_REQ = 2'd1, S_STREAM = 2'd2;
    reg [1:0]  state;
    reg        half;
    reg [7:0]  ob;
    reg [ADDR_WIDTH-1:0] addr;
    reg [20:0] i0, i1;                         // beat index inside each half
    reg        done0, done1;
    // n_ib * 16 * P/2, the packet size and n_ob of the packet being streamed, latched with the request: f_layer only
    // changes when the packet completes, so these equal the descriptor lookup, without it in the per-beat path
    reg [20:0] gate_beats;
    reg [23:0] pkt_bytes;
    reg [7:0]  n_ob_r;
    assign busy = state != S_IDLE;
    assign dbg = {12'd0, f_layer, ob, 1'b0, half_full, half, done1, done0, state};
    wire both_done = (done0 || stream_done0) && (done1 || stream_done1);

    always @(posedge clk) begin
        g_we0 <= 1'b0; g_we1 <= 1'b0; t_we0 <= 1'b0; t_we1 <= 1'b0; req_valid <= 1'b0;
        if (rst) begin
            state <= S_IDLE; half <= 1'b0; ob <= 8'd0; f_layer <= 4'd0; half_full <= 2'b00; addr <= gate_base;
        end else begin
            if (half_release) half_full[half_release_idx] <= 1'b0;
            case (state)
                S_IDLE: if (enable && !half_full[half] && !(half_release && half_release_idx == half)) begin
                    req_valid <= 1'b1; req_addr0 <= addr; req_addr1 <= addr + {1'b0, f_pkt_bytes[23:1]};
                    req_bytes <= {1'b0, f_pkt_bytes[23:1]}; pkt_bytes <= f_pkt_bytes;
                    i0 <= 21'd0; i1 <= 21'd0; done0 <= 1'b0; done1 <= 1'b0; state <= S_REQ;
                    gate_beats <= {9'd0, f_n_ib, 4'd0} << LH; n_ob_r <= f_n_ob;
                end
                S_REQ: state <= S_STREAM;             // the readers are idle whenever we are, so they took it
                S_STREAM: begin
                    // gate_beats is a multiple of 16 H, so a threshold beat's (row, k) are the index's low bits
                    if (beat_valid0) begin
                        i0 <= i0 + 21'd1;
                        if (i0 < gate_beats) begin
                            g_we0 <= 1'b1; g_waddr0 <= {half, i0[LH +: 9]}; g_wlane0 <= {{(H-1){1'b0}}, 1'b1} << i0[LH-1:0];
                            g_wdata0 <= beat_data0;
                        end else begin
                            t_we0 <= 1'b1; t_waddr0 <= {half, i0[3:0]}; t_wlane0 <= {{(H-1){1'b0}}, 1'b1} << i0[4 +: LH];
                            t_wdata0 <= {beat_data0[31], beat_data0[TW-2:0]};
                        end
                    end
                    if (beat_valid1) begin
                        i1 <= i1 + 21'd1;
                        if (i1 < gate_beats) begin
                            g_we1 <= 1'b1; g_waddr1 <= {half, i1[LH +: 9]}; g_wlane1 <= {{(H-1){1'b0}}, 1'b1} << i1[LH-1:0];
                            g_wdata1 <= beat_data1;
                        end else begin
                            t_we1 <= 1'b1; t_waddr1 <= {half, i1[3:0]}; t_wlane1 <= {{(H-1){1'b0}}, 1'b1} << i1[4 +: LH];
                            t_wdata1 <= {beat_data1[31], beat_data1[TW-2:0]};
                        end
                    end
                    if (stream_done0) done0 <= 1'b1;
                    if (stream_done1) done1 <= 1'b1;
                    if (both_done) begin
                        half_full[half] <= 1'b1; half <= ~half; addr <= addr + pkt_bytes;
                        if (ob == n_ob_r - 8'd1) begin
                            ob <= 8'd0;
                            if (f_layer == n_layers - 4'd1) begin f_layer <= 4'd0; addr <= gate_base; end
                            else f_layer <= f_layer + 4'd1;
                        end else ob <= ob + 8'd1;
                        state <= S_IDLE;
                    end
                end
                default: state <= S_IDLE;
            endcase
            if (!enable) begin addr <= gate_base; f_layer <= 4'd0; ob <= 8'd0; end
        end
    end
endmodule
