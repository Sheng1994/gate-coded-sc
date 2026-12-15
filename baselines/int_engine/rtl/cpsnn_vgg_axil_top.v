// MicroZed 7020 top: AXI4-Lite control on GP0, two AXI4 read masters (m_axi on
// HP0, m1_axi on HP2: the two halves of every gate packet).  Images and results
// go through the register window.
//
// STATUS: [0] engine busy [1] fetcher busy [3:2] input slots full [4] write slot
//         [12:8] results waiting [19:16] current layer [20] batch running
`include "cpsnn_vgg_regs.vh"
module cpsnn_vgg_axil_top #(
    parameter AXI_ADDR_WIDTH   = 16,
    parameter M_AXI_ADDR_WIDTH = 32,
    parameter BATCH            = 2,
    parameter MAX_OUTSTANDING  = 4,
    parameter P                = 32,    // array rows (output channels per tile), a multiple of 16
    parameter ENGINE           = 0,     // 0: gate streams, 1: level-domain evaluation engine (cpsnn_vgg_engine_ld),
                                        // 2: INTn weight engine (cpsnn_vgg_engine_int)
    parameter WB               = 4      // ENGINE 2: weight bits
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi:m1_axi, ASSOCIATED_RESET s_axi_aresetn" *)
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
    output wire [M_AXI_ADDR_WIDTH-1:0] m1_axi_araddr,
    output wire [7:0]                  m1_axi_arlen,
    output wire [2:0]                  m1_axi_arsize,
    output wire [1:0]                  m1_axi_arburst,
    output wire [3:0]                  m1_axi_arcache,
    output wire [2:0]                  m1_axi_arprot,
    output wire                        m1_axi_arvalid,
    input  wire                        m1_axi_arready,
    input  wire [63:0]                 m1_axi_rdata,
    input  wire [1:0]                  m1_axi_rresp,
    input  wire                        m1_axi_rlast,
    input  wire                        m1_axi_rvalid,
    output wire                        m1_axi_rready,
    output wire                        irq
);
    localparam [1:0] AXI_OKAY = 2'b00, AXI_SLVERR = 2'b10;
    wire clk = s_axi_aclk;
    wire rst = !s_axi_aresetn;

    reg                      aw_pending, w_pending;
    reg [AXI_ADDR_WIDTH-1:0] awaddr;
    reg [31:0]               wdata;
    wire img_ready;
    wire in_img_aw = awaddr >= `VGG_IMG && awaddr < `VGG_IMG + BATCH * 16'd4096;
    wire commit = aw_pending && w_pending && !s_axi_bvalid && !(in_img_aw && !img_ready);
    assign s_axi_awready = !aw_pending && !rst;
    assign s_axi_wready  = !w_pending && !rst;

    wire in_desc = awaddr >= `VGG_DESC && awaddr < `VGG_DESC + 16'd512;
    wire in_img  = awaddr >= `VGG_IMG  && awaddr < `VGG_IMG + BATCH * 16'd4096;
    wire is_reg  = awaddr == `VGG_REG_CONTROL || awaddr == `VGG_REG_IMG_COMMIT || awaddr == `VGG_REG_N_LAYERS ||
                   awaddr == `VGG_REG_GATE_BASE || awaddr == `VGG_REG_ENABLE;
    wire [15:0] woff_desc = awaddr - `VGG_DESC;
    wire [15:0] woff_img  = awaddr - `VGG_IMG;

    reg  [3:0]  n_layers;
    reg  [M_AXI_ADDR_WIDTH-1:0] gate_base;
    reg         enable;
    wire [1:0]  img_full;
    wire        img_wsel, engine_busy, fetcher_busy, batch_running, image_done, axi_error;
    wire [3:0]  cur_layer, res_pred;
    wire [4:0]  res_count;
    wire [169:0] res_counts;
    wire [31:0] fetch_beats, wait_cycles, fetch_beats0, fetch_beats1, fetch_dbg;
    wire [5:0]  axi_error_dbg;
    wire ctrl_write = commit && awaddr == `VGG_REG_CONTROL;
    wire idle = !batch_running && !fetcher_busy;
    wire write_error = !(in_desc || in_img || is_reg) ||
                       (in_desc && !idle) || (in_img && img_full[img_wsel]) ||
                       ((awaddr == `VGG_REG_GATE_BASE || awaddr == `VGG_REG_N_LAYERS) && enable);

    cpsnn_vgg_core #(.BATCH(BATCH), .ADDR_WIDTH(M_AXI_ADDR_WIDTH), .MAX_OUTSTANDING(MAX_OUTSTANDING), .P(P), .ENGINE(ENGINE), .WB(WB)) u_core (
        .clk(clk), .rst(rst),
        .desc_we(commit && !write_error && in_desc), .desc_addr(woff_desc[8:2]), .desc_data(wdata),
        .n_layers(n_layers), .gate_base(gate_base), .enable(enable),
        .img_we(commit && !write_error && in_img), .img_word(woff_img[13:2]), .img_rgb(wdata[23:0]),
        .img_commit(commit && awaddr == `VGG_REG_IMG_COMMIT && !img_full[img_wsel]),
        .img_full(img_full), .img_wsel(img_wsel), .img_ready(img_ready),
        .res_count(res_count), .res_pop(ctrl_write && wdata[0]), .res_pred(res_pred), .res_counts(res_counts),
        .engine_busy(engine_busy), .fetcher_busy(fetcher_busy), .batch_running(batch_running), .cur_layer(cur_layer),
        .image_done(image_done), .fetch_beats(fetch_beats), .wait_cycles(wait_cycles), .axi_error(axi_error),
        .fetch_beats0(fetch_beats0), .fetch_beats1(fetch_beats1), .axi_error_dbg(axi_error_dbg), .fetch_dbg(fetch_dbg),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst),
        .m_axi_arcache(m_axi_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready),
        .m1_axi_araddr(m1_axi_araddr), .m1_axi_arlen(m1_axi_arlen), .m1_axi_arsize(m1_axi_arsize),
        .m1_axi_arburst(m1_axi_arburst), .m1_axi_arcache(m1_axi_arcache), .m1_axi_arprot(m1_axi_arprot),
        .m1_axi_arvalid(m1_axi_arvalid), .m1_axi_arready(m1_axi_arready), .m1_axi_rdata(m1_axi_rdata),
        .m1_axi_rresp(m1_axi_rresp), .m1_axi_rlast(m1_axi_rlast), .m1_axi_rvalid(m1_axi_rvalid), .m1_axi_rready(m1_axi_rready));
    assign irq = res_count != 5'd0;

    reg [31:0] cycles, images;
    always @(posedge clk) begin
        if (rst || (ctrl_write && wdata[1])) begin cycles <= 32'd0; images <= 32'd0; end
        else begin
            if (batch_running) cycles <= cycles + 32'd1;
            if (image_done) images <= images + 32'd1;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            aw_pending <= 1'b0; w_pending <= 1'b0; s_axi_bvalid <= 1'b0; s_axi_bresp <= AXI_OKAY;
            n_layers <= 4'd0; gate_base <= 0; enable <= 1'b0;
        end else begin
            if (s_axi_awvalid && s_axi_awready) begin aw_pending <= 1'b1; awaddr <= s_axi_awaddr; end
            if (s_axi_wvalid && s_axi_wready) begin w_pending <= 1'b1; wdata <= s_axi_wdata; end
            if (commit) begin
                s_axi_bvalid <= 1'b1; s_axi_bresp <= write_error ? AXI_SLVERR : AXI_OKAY;
                aw_pending <= 1'b0; w_pending <= 1'b0;
                if (!write_error) begin
                    if (awaddr == `VGG_REG_N_LAYERS)  n_layers <= wdata[3:0];
                    if (awaddr == `VGG_REG_GATE_BASE) gate_base <= wdata[M_AXI_ADDR_WIDTH-1:0];
                    if (awaddr == `VGG_REG_ENABLE)    enable <= wdata[0];
                end
            end else if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
        end
    end

    assign s_axi_arready = !s_axi_rvalid && !rst;
    wire [AXI_ADDR_WIDTH-1:0] ra = s_axi_araddr;
    wire [15:0] roff_cnt = ra - `VGG_REG_RESULT_CNT;
    always @(posedge clk) begin
        if (rst) begin s_axi_rvalid <= 1'b0; s_axi_rdata <= 32'd0; s_axi_rresp <= AXI_OKAY; end
        else if (s_axi_arvalid && s_axi_arready) begin
            s_axi_rvalid <= 1'b1; s_axi_rresp <= AXI_OKAY;
            if (ra == `VGG_REG_STATUS)
                s_axi_rdata <= {11'd0, batch_running, cur_layer, 3'd0, res_count, 3'd0, img_wsel, img_full, fetcher_busy, engine_busy};
            else if (ra == `VGG_REG_CYCLES)      s_axi_rdata <= cycles;
            else if (ra == `VGG_REG_IMAGES)      s_axi_rdata <= images;
            else if (ra == `VGG_REG_CAPABILITY)  s_axi_rdata <= {`VGG_CAPABILITY_MAGIC, BATCH[3:0]};
            else if (ra == `VGG_REG_RESULT_PRED) s_axi_rdata <= {23'd0, res_count != 5'd0, 4'd0, res_pred};
            else if (ra == `VGG_REG_N_LAYERS)    s_axi_rdata <= {28'd0, n_layers};
            else if (ra == `VGG_REG_GATE_BASE)   s_axi_rdata <= gate_base;
            else if (ra == `VGG_REG_ENABLE)      s_axi_rdata <= {31'd0, enable};
            else if (ra == `VGG_REG_FETCH_BEATS) s_axi_rdata <= fetch_beats;
            else if (ra == `VGG_REG_WAIT_CYCLES) s_axi_rdata <= wait_cycles;
            else if (ra == `VGG_REG_AXI_ERROR)   s_axi_rdata <= {31'd0, axi_error};
            else if (ra == `VGG_REG_BEATS0)      s_axi_rdata <= fetch_beats0;
            else if (ra == `VGG_REG_BEATS1)      s_axi_rdata <= fetch_beats1;
            else if (ra == `VGG_REG_AXI_ERR_DBG) s_axi_rdata <= {26'd0, axi_error_dbg};
            else if (ra == `VGG_REG_FETCH_DBG)   s_axi_rdata <= fetch_dbg;
            else if (ra >= `VGG_REG_RESULT_CNT && ra < `VGG_REG_RESULT_CNT + 16'd40)
                s_axi_rdata <= {15'd0, res_counts[17*roff_cnt[5:2] +: 17]};
            else begin s_axi_rdata <= 32'd0; s_axi_rresp <= AXI_SLVERR; end
        end else if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
    end
endmodule
