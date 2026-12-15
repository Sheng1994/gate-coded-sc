// MicroZed 7020 top: the AXI4-Lite control window on M_AXI_GP0 and an AXI4
// master on S_AXI_HP0.  The host loads the model once; images and results then
// go either through the register window (one image at a time) or, in batch
// mode, straight between DDR and the accelerator (DMA_* registers).
//
// STATUS: [0] c1 busy [1] c3 busy [2] fc busy [3] any busy [5:4] img full
//         [7:6] pool1 full [9:8] X full [16:12] results waiting [20] image write half
`include "cpsnn_lenet_regs.vh"
module cpsnn_lenet_axil_top #(
    parameter AXI_ADDR_WIDTH   = 17,
    parameter M_AXI_ADDR_WIDTH = 32
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET s_axi_aresetn" *)
    input  wire                        s_axi_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 s_axi_aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                        s_axi_aresetn,
    input  wire [AXI_ADDR_WIDTH-1:0]   s_axi_awaddr,
    input  wire                        s_axi_awvalid,
    output wire                        s_axi_awready,
    input  wire [31:0]                 s_axi_wdata,
    input  wire [3:0]                  s_axi_wstrb,
    input  wire                        s_axi_wvalid,
    output wire                        s_axi_wready,
    output reg  [1:0]                  s_axi_bresp,
    output reg                         s_axi_bvalid,
    input  wire                        s_axi_bready,
    input  wire [AXI_ADDR_WIDTH-1:0]   s_axi_araddr,
    input  wire                        s_axi_arvalid,
    output wire                        s_axi_arready,
    output reg  [31:0]                 s_axi_rdata,
    output reg  [1:0]                  s_axi_rresp,
    output reg                         s_axi_rvalid,
    input  wire                        s_axi_rready,
    output wire [M_AXI_ADDR_WIDTH-1:0] m_axi_araddr,
    output wire [7:0]                  m_axi_arlen,
    output wire [2:0]                  m_axi_arsize,
    output wire [1:0]                  m_axi_arburst,
    output wire [3:0]                  m_axi_arcache,
    output wire [2:0]                  m_axi_arprot,
    output wire                        m_axi_arvalid,
    input  wire                        m_axi_arready,
    input  wire [63:0]                 m_axi_rdata,
    input  wire [1:0]                  m_axi_rresp,
    input  wire                        m_axi_rlast,
    input  wire                        m_axi_rvalid,
    output wire                        m_axi_rready,
    output wire [M_AXI_ADDR_WIDTH-1:0] m_axi_awaddr,
    output wire [7:0]                  m_axi_awlen,
    output wire [2:0]                  m_axi_awsize,
    output wire [1:0]                  m_axi_awburst,
    output wire [3:0]                  m_axi_awcache,
    output wire [2:0]                  m_axi_awprot,
    output wire                        m_axi_awvalid,
    input  wire                        m_axi_awready,
    output wire [63:0]                 m_axi_wdata,
    output wire [7:0]                  m_axi_wstrb,
    output wire                        m_axi_wlast,
    output wire                        m_axi_wvalid,
    input  wire                        m_axi_wready,
    input  wire [1:0]                  m_axi_bresp,
    input  wire                        m_axi_bvalid,
    output wire                        m_axi_bready,
    output wire                        irq
);
    localparam [1:0] AXI_OKAY = 2'b00, AXI_SLVERR = 2'b10;
    wire clk = s_axi_aclk;
    wire rst = !s_axi_aresetn;

    // ---- write channel: address and data land independently, commit together
    reg                      aw_pending, w_pending;
    reg [AXI_ADDR_WIDTH-1:0] awaddr;
    reg [31:0]               wdata;
    wire commit = aw_pending && w_pending && !s_axi_bvalid;
    assign s_axi_awready = !aw_pending && !rst;
    assign s_axi_wready  = !w_pending && !rst;

    wire in_c1g = awaddr >= `CPSNN_C1_GATES && awaddr < `CPSNN_C1_GATES + 17'd128;    // 32 bit-plane words
    wire in_c1t = awaddr >= `CPSNN_C1_THR   && awaddr < `CPSNN_C1_THR   + 17'd384;
    wire in_c3g = awaddr >= `CPSNN_C3_GATES && awaddr < `CPSNN_C3_GATES + 17'd2048;   // 512 bit-plane words
    wire in_c3t = awaddr >= `CPSNN_C3_THR   && awaddr < `CPSNN_C3_THR   + 17'd1024;
    wire in_fct = awaddr >= `CPSNN_FC_THR   && awaddr < `CPSNN_FC_THR   + 17'd18432;   // 4608 words
    wire in_img = awaddr >= `CPSNN_IMG      && awaddr < `CPSNN_IMG      + 17'd784;
    wire in_fcg = awaddr >= `CPSNN_FC_GATES;
    wire is_dma = awaddr == `CPSNN_REG_DMA_IMG || awaddr == `CPSNN_REG_DMA_RES || awaddr == `CPSNN_REG_DMA_START;
    wire write_known = awaddr == `CPSNN_REG_CONTROL || awaddr == `CPSNN_REG_IMG_COMMIT || is_dma ||
                       in_c1g || in_c1t || in_c3g || in_c3t || in_fct || in_img || in_fcg;

    wire [16:0] woff_c1g = awaddr - `CPSNN_C1_GATES;
    wire [16:0] woff_c1t = awaddr - `CPSNN_C1_THR;
    wire [16:0] woff_c3g = awaddr - `CPSNN_C3_GATES;
    wire [16:0] woff_c3t = awaddr - `CPSNN_C3_THR;
    wire [16:0] woff_fct = awaddr - `CPSNN_FC_THR;
    wire [16:0] woff_img = awaddr - `CPSNN_IMG;
    wire [16:0] woff_fcg = awaddr - `CPSNN_FC_GATES;

    wire any_busy;
    wire model_ok = commit && !any_busy;
    wire [1:0]   img_full, pool1_full, x_full;
    wire         img_wsel, c1_busy, c3_busy, fc_busy, image_done;
    wire [4:0]   res_count;
    wire [3:0]   res_pred;
    wire [139:0] res_counts;
    wire         dma_active, dma_rd_error, dma_wr_error;
    wire [15:0]  dma_fetched, dma_done;
    reg  [M_AXI_ADDR_WIDTH-1:0] dma_img_base, dma_res_base;
    reg  [15:0]  dma_count;
    reg          dma_start;
    wire img_write_ok = commit && in_img && !img_full[img_wsel] && !dma_active;
    wire ctrl_write = commit && awaddr == `CPSNN_REG_CONTROL;

    // Model writes are registered once before they fan out to the gate and threshold registers (the address decode
    // straight into the 9600 C3 gate enables missed 142.857 MHz).  Commits are at least two clocks apart and model
    // writes are only taken while every engine is idle, so the extra clock is invisible to the host.
    reg        c1_we_q, c3_we_q, fct_we_q, fcg_we_q;
    reg [7:0]  c1_addr_q;
    reg [9:0]  c3_addr_q;
    reg [12:0] fct_addr_q;
    reg [13:0] fcg_addr_q;
    reg [31:0] model_data_q;
    always @(posedge clk) begin
        c1_we_q  <= !rst && model_ok && (in_c1g || in_c1t);
        c3_we_q  <= !rst && model_ok && (in_c3g || in_c3t);
        fct_we_q <= !rst && model_ok && in_fct;
        fcg_we_q <= !rst && model_ok && in_fcg;
        c1_addr_q  <= in_c1t ? {1'b1, woff_c1t[8:2]} : {3'b0, woff_c1g[6:2]};
        c3_addr_q  <= in_c3t ? {2'b10, woff_c3t[9:2]} : {1'b0, woff_c3g[10:2]};
        fct_addr_q <= woff_fct[14:2];
        fcg_addr_q <= woff_fcg[15:2];
        model_data_q <= wdata;
    end

    cpsnn_lenet_core #(.ADDR_WIDTH(M_AXI_ADDR_WIDTH)) u_core (
        .clk(clk), .rst(rst),
        .c1_we(c1_we_q), .c1_addr(c1_addr_q),
        .c3_we(c3_we_q), .c3_addr(c3_addr_q),
        .fct_we(fct_we_q), .fct_addr(fct_addr_q),
        .fcg_we(fcg_we_q), .fcg_addr(fcg_addr_q),
        .model_data(model_data_q),
        .img_we(img_write_ok), .img_word(woff_img[9:2]), .img_pixels(wdata),
        .img_commit(commit && awaddr == `CPSNN_REG_IMG_COMMIT && !img_full[img_wsel] && !dma_active),
        .img_full(img_full), .img_wsel(img_wsel),
        .res_count(res_count), .res_pop(ctrl_write && wdata[0]),
        .res_pred(res_pred), .res_counts(res_counts),
        .dma_start(dma_start), .dma_img_base(dma_img_base), .dma_res_base(dma_res_base), .dma_count(dma_count),
        .dma_active(dma_active), .dma_fetched(dma_fetched), .dma_done(dma_done),
        .dma_rd_error(dma_rd_error), .dma_wr_error(dma_wr_error),
        .pool1_full(pool1_full), .x_full(x_full),
        .c1_busy(c1_busy), .c3_busy(c3_busy), .fc_busy(fc_busy), .image_done(image_done),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst),
        .m_axi_arcache(m_axi_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize), .m_axi_awburst(m_axi_awburst),
        .m_axi_awcache(m_axi_awcache), .m_axi_awprot(m_axi_awprot), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready), .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready));
    // The C1 and C3 threshold tables sit in the engines' model spaces at
    // address bit 7 (C1) and bit 9 (C3).
    assign any_busy = c1_busy || c3_busy || fc_busy;
    assign irq = res_count != 5'd0;

    // ---- counters ------------------------------------------------------------
    reg [31:0] cycles, images, dma_cycles;
    always @(posedge clk) begin
        if (rst || (ctrl_write && wdata[1])) begin cycles <= 32'd0; images <= 32'd0; end
        else begin
            if (any_busy) cycles <= cycles + 32'd1;
            if (image_done) images <= images + 32'd1;
        end
        if (rst || (dma_start && !dma_active)) dma_cycles <= 32'd0;
        else if (dma_active) dma_cycles <= dma_cycles + 32'd1;
    end

    // ---- write response --------------------------------------------------------
    wire write_error = !write_known || (in_img && (img_full[img_wsel] || dma_active)) ||
                       ((in_c1g || in_c1t || in_c3g || in_c3t || in_fct || in_fcg) && any_busy) ||
                       (is_dma && dma_active);
    always @(posedge clk) begin
        dma_start <= 1'b0;
        if (rst) begin
            aw_pending <= 1'b0; w_pending <= 1'b0; s_axi_bvalid <= 1'b0; s_axi_bresp <= AXI_OKAY;
            dma_img_base <= 0; dma_res_base <= 0; dma_count <= 16'd0;
        end else begin
            if (s_axi_awvalid && s_axi_awready) begin aw_pending <= 1'b1; awaddr <= s_axi_awaddr; end
            if (s_axi_wvalid && s_axi_wready) begin w_pending <= 1'b1; wdata <= s_axi_wdata; end
            if (commit) begin
                s_axi_bvalid <= 1'b1; s_axi_bresp <= write_error ? AXI_SLVERR : AXI_OKAY;
                aw_pending <= 1'b0; w_pending <= 1'b0;
                if (!write_error) begin
                    if (awaddr == `CPSNN_REG_DMA_IMG)   dma_img_base <= wdata[M_AXI_ADDR_WIDTH-1:0];
                    if (awaddr == `CPSNN_REG_DMA_RES)   dma_res_base <= wdata[M_AXI_ADDR_WIDTH-1:0];
                    if (awaddr == `CPSNN_REG_DMA_START) begin dma_count <= wdata[15:0]; dma_start <= 1'b1; end
                end
            end else if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
        end
    end

    // ---- read channel -----------------------------------------------------------
    // The address is registered and decoded on the next clock (the decode straight from the interconnect's
    // address register into rdata missed 142.857 MHz).
    reg                      r_pend;
    reg [AXI_ADDR_WIDTH-1:0] ra;
    assign s_axi_arready = !s_axi_rvalid && !r_pend && !rst;
    wire [16:0] roff_cnt = ra - `CPSNN_REG_RESULT_CNT;
    always @(posedge clk) begin
        if (rst) begin r_pend <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rdata <= 32'd0; s_axi_rresp <= AXI_OKAY; end
        else if (s_axi_arvalid && s_axi_arready) begin r_pend <= 1'b1; ra <= s_axi_araddr; end
        else if (r_pend) begin
            r_pend <= 1'b0; s_axi_rvalid <= 1'b1; s_axi_rresp <= AXI_OKAY;
            if (ra == `CPSNN_REG_STATUS)
                s_axi_rdata <= {11'd0, img_wsel, 3'd0, res_count, 2'd0, x_full, pool1_full, img_full,
                                any_busy, fc_busy, c3_busy, c1_busy};
            else if (ra == `CPSNN_REG_CYCLES)      s_axi_rdata <= cycles;
            else if (ra == `CPSNN_REG_IMAGES)      s_axi_rdata <= images;
            else if (ra == `CPSNN_REG_CAPABILITY)  s_axi_rdata <= `CPSNN_CAPABILITY_MAGIC;
            else if (ra == `CPSNN_REG_RESULT_PRED) s_axi_rdata <= {23'd0, res_count != 5'd0, 4'd0, res_pred};
            else if (ra == `CPSNN_REG_DMA_IMG)     s_axi_rdata <= dma_img_base;
            else if (ra == `CPSNN_REG_DMA_RES)     s_axi_rdata <= dma_res_base;
            else if (ra == `CPSNN_REG_DMA_DONE)    s_axi_rdata <= {dma_fetched, dma_done};
            else if (ra == `CPSNN_REG_DMA_STATUS)  s_axi_rdata <= {29'd0, dma_wr_error, dma_rd_error, dma_active};
            else if (ra == `CPSNN_REG_DMA_CYCLES)  s_axi_rdata <= dma_cycles;
            else if (ra >= `CPSNN_REG_RESULT_CNT && ra < `CPSNN_REG_RESULT_CNT + 17'd40)
                s_axi_rdata <= {18'd0, res_counts[14*roff_cnt[5:2] +: 14]};
            else begin s_axi_rdata <= 32'd0; s_axi_rresp <= AXI_SLVERR; end
        end else if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
    end
endmodule
