// Sequential AXI4 read master: one request = a contiguous byte range (a
// multiple of 128 B at a 128 B-aligned address), delivered as a stream of
// 64-bit beats in order.  Bursts are 16 beats; up to MAX_OUTSTANDING address
// requests are kept in flight.  RREADY is held high: the consumer (the gate
// buffer) always accepts, so nothing downstream can stall the bus.
module cpsnn_axi4_reader #(
    parameter ADDR_WIDTH      = 32,
    parameter MAX_OUTSTANDING = 4
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  req_valid,
    input  wire [ADDR_WIDTH-1:0] req_addr,
    input  wire [23:0]           req_bytes,       // multiple of 128
    output wire                  req_ready,
    output reg                   beat_valid,
    output reg  [63:0]           beat_data,
    output reg                   stream_done,     // one clock after the last beat
    output reg  [31:0]           beats_total,     // counter for the host
    output reg                   slave_error,
    output reg  [1:0]            error_resp,      // RRESP of the first beat that had an error (debug)
    output reg  [ADDR_WIDTH-1:0] m_axi_araddr,
    output wire [7:0]            m_axi_arlen,
    output wire [2:0]            m_axi_arsize,
    output wire [1:0]            m_axi_arburst,
    output wire [3:0]            m_axi_arcache,
    output wire [2:0]            m_axi_arprot,
    output reg                   m_axi_arvalid,
    input  wire                  m_axi_arready,
    input  wire [63:0]           m_axi_rdata,
    input  wire [1:0]            m_axi_rresp,
    input  wire                  m_axi_rlast,
    input  wire                  m_axi_rvalid,
    output wire                  m_axi_rready
);
    assign m_axi_arlen   = 8'd15;
    assign m_axi_arsize  = 3'd3;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_rready  = 1'b1;

    reg        busy;
    reg [16:0] bursts_left;                    // address requests still to issue
    reg [20:0] beats_left;                     // data beats still to receive
    reg [3:0]  inflight;                       // bursts issued and not yet ended
    assign req_ready = !busy;
    wire ar_fire = m_axi_arvalid && m_axi_arready;
    wire r_fire  = m_axi_rvalid;
    wire burst_end = r_fire && m_axi_rlast;

    always @(posedge clk) begin
        beat_valid <= 1'b0; stream_done <= 1'b0;
        if (rst) begin
            busy <= 1'b0; m_axi_arvalid <= 1'b0; inflight <= 4'd0; beats_total <= 32'd0;
            slave_error <= 1'b0; error_resp <= 2'b00; bursts_left <= 17'd0; beats_left <= 21'd0;
        end else begin
            if (req_valid && !busy) begin
                busy <= 1'b1; m_axi_araddr <= req_addr;
                bursts_left <= req_bytes[23:7]; beats_left <= req_bytes[23:3];
            end
            // address channel
            if (ar_fire) begin
                m_axi_arvalid <= 1'b0; m_axi_araddr <= m_axi_araddr + 128;
                bursts_left <= bursts_left - 17'd1;
            end
            if (busy && !m_axi_arvalid && bursts_left != 0 && !(ar_fire) &&
                inflight + (m_axi_arvalid ? 1 : 0) < MAX_OUTSTANDING)
                m_axi_arvalid <= 1'b1;
            inflight <= inflight + (ar_fire ? 4'd1 : 4'd0) - (burst_end ? 4'd1 : 4'd0);
            // data channel
            if (r_fire) begin
                beat_valid <= 1'b1; beat_data <= m_axi_rdata; beats_total <= beats_total + 32'd1;
                if (m_axi_rresp[1]) begin
                    slave_error <= 1'b1;
                    if (!slave_error) error_resp <= m_axi_rresp;
                end
                beats_left <= beats_left - 21'd1;
                if (beats_left == 21'd1) begin busy <= 1'b0; stream_done <= 1'b1; end
            end
        end
    end
endmodule
