// Minimal AXI4 write master: one request = one INCR burst of BEATS 64-bit beats at a BEATS*8-byte aligned
// address (never crosses 4 KB).  AW first, then the W beats, then the B response; one request at a time.
module cpsnn_axi4_writer #(
    parameter ADDR_WIDTH = 32,
    parameter BEATS      = 4
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  req_valid,        // taken when req_ready
    input  wire [ADDR_WIDTH-1:0] req_addr,
    input  wire [64*BEATS-1:0]   req_data,         // beat k = req_data[64k +: 64]
    output wire                  req_ready,
    output reg                   done,             // one clock, the B response arrived
    output reg                   slave_error,      // sticky: a B response was SLVERR / DECERR
    output reg  [ADDR_WIDTH-1:0] m_axi_awaddr,
    output wire [7:0]            m_axi_awlen,
    output wire [2:0]            m_axi_awsize,
    output wire [1:0]            m_axi_awburst,
    output wire [3:0]            m_axi_awcache,
    output wire [2:0]            m_axi_awprot,
    output reg                   m_axi_awvalid,
    input  wire                  m_axi_awready,
    output reg  [63:0]           m_axi_wdata,
    output wire [7:0]            m_axi_wstrb,
    output reg                   m_axi_wlast,
    output reg                   m_axi_wvalid,
    input  wire                  m_axi_wready,
    input  wire [1:0]            m_axi_bresp,
    input  wire                  m_axi_bvalid,
    output wire                  m_axi_bready
);
    assign m_axi_awlen   = BEATS - 1;
    assign m_axi_awsize  = 3'd3;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_wstrb   = 8'hff;
    assign m_axi_bready  = 1'b1;
    localparam S_IDLE = 2'd0, S_AW = 2'd1, S_W = 2'd2, S_B = 2'd3;
    reg [1:0] state;
    reg [64*BEATS-1:0] data;
    reg [7:0] k;
    assign req_ready = state == S_IDLE;
    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state <= S_IDLE; m_axi_awvalid <= 1'b0; m_axi_wvalid <= 1'b0; m_axi_wlast <= 1'b0; slave_error <= 1'b0;
        end else case (state)
            S_IDLE: if (req_valid) begin
                m_axi_awaddr <= req_addr; m_axi_awvalid <= 1'b1; data <= req_data; state <= S_AW;
            end
            S_AW: if (m_axi_awready) begin
                m_axi_awvalid <= 1'b0;
                m_axi_wvalid <= 1'b1; m_axi_wdata <= data[63:0]; m_axi_wlast <= BEATS == 1; k <= 8'd0;
                state <= S_W;
            end
            S_W: if (m_axi_wready) begin
                if (k == BEATS - 1) begin
                    m_axi_wvalid <= 1'b0; m_axi_wlast <= 1'b0; state <= S_B;
                end else begin
                    m_axi_wdata <= data[64*(k+1) +: 64]; m_axi_wlast <= k + 1 == BEATS - 1; k <= k + 8'd1;
                end
            end
            S_B: if (m_axi_bvalid) begin
                if (m_axi_bresp[1]) slave_error <= 1'b1;
                done <= 1'b1; state <= S_IDLE;
            end
        endcase
    end
endmodule
