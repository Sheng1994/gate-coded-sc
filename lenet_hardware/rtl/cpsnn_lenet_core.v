// The LeNet-5 gate network: three engines in an image pipeline with
// double-buffered levels between them, the result FIFO, and the batch DMA.
//
//   img[2] -> C1 -> pool1[2] -> C3 -> X[2] -> FC (C5 -> Y -> F6 -> Z -> OUT) -> results
//
// Every buffer pair carries a full flag per half: the producer fills the half
// its write pointer names and sets the flag; the consumer works on the half
// its read pointer names and clears it when the whole image is consumed.
//
// Images and results take one of two paths: the host writes pixels and pops
// results over AXI4-Lite, or, while a batch is active, cpsnn_lenet_dma fetches
// the images from DDR and writes the results back (m_axi).
module cpsnn_lenet_core #(
    parameter ADDR_WIDTH = 32
) (
    input  wire         clk,
    input  wire         rst,
    // model loading (idle only)
    input  wire         c1_we,  input wire [7:0]  c1_addr,
    input  wire         c3_we,  input wire [9:0]  c3_addr,
    input  wire         fct_we, input wire [12:0] fct_addr,
    input  wire         fcg_we, input wire [13:0] fcg_addr,
    input  wire [31:0]  model_data,
    // host image input: word w = pixels 4w..4w+3 of the row-major 28x28 image
    input  wire         img_we,
    input  wire [7:0]   img_word,
    input  wire [31:0]  img_pixels,
    input  wire         img_commit,
    output wire [1:0]   img_full,
    output wire         img_wsel,
    // results (host pops them when no batch is active)
    output wire [4:0]   res_count,
    input  wire         res_pop,
    output wire [3:0]   res_pred,
    output wire [139:0] res_counts,
    // batch DMA
    input  wire                  dma_start,
    input  wire [ADDR_WIDTH-1:0] dma_img_base,
    input  wire [ADDR_WIDTH-1:0] dma_res_base,
    input  wire [15:0]           dma_count,
    output wire                  dma_active,
    output wire [15:0]           dma_fetched,
    output wire [15:0]           dma_done,
    output wire                  dma_rd_error,
    output wire                  dma_wr_error,
    // status
    output wire [1:0]   pool1_full,
    output wire [1:0]   x_full,
    output wire         c1_busy,
    output wire         c3_busy,
    output wire         fc_busy,
    output wire         image_done,
    // AXI4 master: image reads, result writes
    output wire [ADDR_WIDTH-1:0] m_axi_araddr,
    output wire [7:0]            m_axi_arlen,
    output wire [2:0]            m_axi_arsize,
    output wire [1:0]            m_axi_arburst,
    output wire [3:0]            m_axi_arcache,
    output wire [2:0]            m_axi_arprot,
    output wire                  m_axi_arvalid,
    input  wire                  m_axi_arready,
    input  wire [63:0]           m_axi_rdata,
    input  wire [1:0]            m_axi_rresp,
    input  wire                  m_axi_rlast,
    input  wire                  m_axi_rvalid,
    output wire                  m_axi_rready,
    output wire [ADDR_WIDTH-1:0] m_axi_awaddr,
    output wire [7:0]            m_axi_awlen,
    output wire [2:0]            m_axi_awsize,
    output wire [1:0]            m_axi_awburst,
    output wire [3:0]            m_axi_awcache,
    output wire [2:0]            m_axi_awprot,
    output wire                  m_axi_awvalid,
    input  wire                  m_axi_awready,
    output wire [63:0]           m_axi_wdata,
    output wire [7:0]            m_axi_wstrb,
    output wire                  m_axi_wlast,
    output wire                  m_axi_wvalid,
    input  wire                  m_axi_wready,
    input  wire [1:0]            m_axi_bresp,
    input  wire                  m_axi_bvalid,
    output wire                  m_axi_bready
);
    reg  [1:0]  img_full_r;
    reg         img_wsel_r;
    reg  [4:0]  res_count_r;
    // ---- batch DMA ----------------------------------------------------------------
    wire        d_img_we, d_img_commit, d_res_pop;
    wire [4:0]  d_img_row, d_img_col;
    wire [63:0] d_img_pix;
    wire        rd_req, rd_beat_valid, rd_done, wr_req, wr_ready, wr_done;
    wire [ADDR_WIDTH-1:0] rd_addr, wr_addr;
    wire [63:0] rd_beat;
    wire [255:0] wr_data;
    cpsnn_lenet_dma #(.ADDR_WIDTH(ADDR_WIDTH)) u_dma (
        .clk(clk), .rst(rst), .start(dma_start), .img_base(dma_img_base), .res_base(dma_res_base), .count(dma_count),
        .active(dma_active), .fetched(dma_fetched), .done_count(dma_done),
        .img_full(img_full_r), .img_wsel(img_wsel_r), .img_we(d_img_we), .img_row(d_img_row), .img_col(d_img_col),
        .img_pix(d_img_pix), .img_commit(d_img_commit),
        .res_count(res_count_r), .res_pred(res_pred), .res_counts(res_counts), .res_pop(d_res_pop),
        .rd_req(rd_req), .rd_addr(rd_addr), .rd_beat_valid(rd_beat_valid), .rd_beat(rd_beat), .rd_done(rd_done),
        .wr_req(wr_req), .wr_addr(wr_addr), .wr_data(wr_data), .wr_ready(wr_ready), .wr_done(wr_done));
    cpsnn_axi4_reader #(.ADDR_WIDTH(ADDR_WIDTH), .MAX_OUTSTANDING(4)) u_rd (
        .clk(clk), .rst(rst), .req_valid(rd_req), .req_addr(rd_addr), .req_bytes(24'd896), .req_ready(),
        .beat_valid(rd_beat_valid), .beat_data(rd_beat), .stream_done(rd_done), .beats_total(),
        .slave_error(dma_rd_error), .error_resp(),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst),
        .m_axi_arcache(m_axi_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready));
    cpsnn_axi4_writer #(.ADDR_WIDTH(ADDR_WIDTH), .BEATS(4)) u_wr (
        .clk(clk), .rst(rst), .req_valid(wr_req), .req_addr(wr_addr), .req_data(wr_data), .req_ready(wr_ready),
        .done(wr_done), .slave_error(dma_wr_error),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize), .m_axi_awburst(m_axi_awburst),
        .m_axi_awcache(m_axi_awcache), .m_axi_awprot(m_axi_awprot), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready), .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready));

    // ---- image buffers -------------------------------------------------------
    // One write port for both paths: up to 8 pixels of a row from column col (a multiple of 4).  The host writes
    // 4 pixels per word (row w/7, col 4(w%7)); the DMA writes 8 per beat (col 8k, lanes past 27 dropped).  The
    // write passes one register stage (the quantisers are 16 comparisons wide); the commit is delayed with it.
    assign img_full = img_full_r;
    assign img_wsel = img_wsel_r;
    wire [4:0]  h_row = img_word / 8'd7;
    wire [2:0]  h_c   = img_word - h_row * 8'd7;                     // 0..6, col = 4c
    wire        p_we     = dma_active ? d_img_we : img_we;
    wire [4:0]  p_row    = dma_active ? d_img_row : h_row;
    wire [4:0]  p_col    = dma_active ? d_img_col : {h_c, 2'b00};
    wire [63:0] p_pix    = dma_active ? d_img_pix : {32'd0, img_pixels};
    wire        p_n8     = dma_active;
    wire        p_commit = dma_active ? d_img_commit : img_commit;
    wire [39:0] lvq;
    genvar b, qi;
    generate
        for (qi = 0; qi < 8; qi = qi + 1) begin : quant
            cpsnn_quantizer u_q (.pixel(p_pix[8*qi +: 8]), .level(lvq[5*qi +: 5]));
        end
    endgenerate
    wire [39:0]  lv8  = p_col[2] ? {lvq[19:0], lvq[39:20]} : lvq;  // lane l takes level (l - col) mod 8
    wire [159:0] rep  = {4{lv8}};
    wire [35:0]  mask = {28'd0, p_n8 ? 8'hff : 8'h0f} << p_col;
    reg          q_we, q_commit;
    reg  [4:0]   q_row;
    reg  [27:0]  q_mask;
    reg  [139:0] q_data;
    always @(posedge clk) begin
        q_we <= p_we; q_commit <= p_commit; q_row <= p_row; q_mask <= mask[27:0]; q_data <= rep[139:0];
        if (rst) begin q_we <= 1'b0; q_commit <= 1'b0; end
    end
    wire        c1_in_sel, c1_in_release;
    wire [4:0]  c1_img_raddr;
    wire [139:0] img_rdata [0:1];
    generate
        for (b = 0; b < 2; b = b + 1) begin : imgbuf
            wire [139:0] q;
            cpsnn_lane_mem #(.WORDS(28), .LANES(28), .LANE_BITS(5)) u_img (
                .clk(clk), .we(q_we && img_wsel_r == b), .waddr(q_row),
                .wlane(q_mask), .wdata(q_data),
                .raddr(c1_img_raddr), .rdata(q));
            assign img_rdata[b] = q;
        end
    endgenerate
    always @(posedge clk) begin
        if (rst) begin img_full_r <= 2'b00; img_wsel_r <= 1'b0; end
        else begin
            if (q_commit) begin img_full_r[img_wsel_r] <= 1'b1; img_wsel_r <= ~img_wsel_r; end
            if (c1_in_release) img_full_r[c1_in_sel] <= 1'b0;
        end
    end

    // ---- C1 -> pool1 -------------------------------------------------------------
    reg  [1:0] pool1_full_r;
    assign pool1_full = pool1_full_r;
    wire       c1_out_sel, c1_out_we, c1_out_commit;
    wire [2:0] c1_out_ch, c1_out_colt;
    wire [3:0] c1_out_row;
    wire [4:0] c1_out_level0, c1_out_level1, c1_out_level2;
    cpsnn_c1_engine u_c1 (
        .clk(clk), .rst(rst),
        .model_we(c1_we), .model_addr(c1_addr), .model_data(model_data),
        .in_full(img_full_r), .in_sel(c1_in_sel), .img_raddr(c1_img_raddr),
        .img_rdata(img_rdata[c1_in_sel]), .in_release(c1_in_release),
        .out_free(~pool1_full_r), .out_sel(c1_out_sel), .out_we(c1_out_we),
        .out_ch(c1_out_ch), .out_row(c1_out_row), .out_colt(c1_out_colt),
        .out_level0(c1_out_level0), .out_level1(c1_out_level1), .out_level2(c1_out_level2),
        .out_commit(c1_out_commit), .busy(c1_busy));
    // a C1 write is pooled columns 3*colt .. 3*colt + 2 of one row: lane l takes level l mod 3 (column 14 drops out)
    wire [74:0] p1_rep = {5{c1_out_level2, c1_out_level1, c1_out_level0}};

    wire        c3_in_sel, c3_in_release;
    wire [3:0]  c3_p1_raddr;
    wire [419:0] p1_rdata [0:1];
    genvar ch;
    generate
        for (b = 0; b < 2; b = b + 1) begin : p1buf
            wire [419:0] q;
            for (ch = 0; ch < 6; ch = ch + 1) begin : chn
                cpsnn_lane_mem #(.WORDS(14), .LANES(14), .LANE_BITS(5)) u_p1 (
                    .clk(clk), .we(c1_out_we && c1_out_sel == b && c1_out_ch == ch),
                    .waddr(c1_out_row), .wlane(14'b111 << (3 * c1_out_colt)), .wdata(p1_rep[69:0]),
                    .raddr(c3_p1_raddr), .rdata(q[70*ch +: 70]));
            end
            assign p1_rdata[b] = q;
        end
    endgenerate
    always @(posedge clk) begin
        if (rst) pool1_full_r <= 2'b00;
        else begin
            if (c1_out_commit) pool1_full_r[c1_out_sel] <= 1'b1;
            if (c3_in_release) pool1_full_r[c3_in_sel] <= 1'b0;
        end
    end

    // ---- C3 -> X -------------------------------------------------------------------
    reg  [1:0] x_full_r;
    assign x_full = x_full_r;
    wire       c3_out_sel, c3_out_we, c3_out_commit;
    wire [8:0] c3_out_idx;
    wire [4:0] c3_out_level;
    cpsnn_c3_engine u_c3 (
        .clk(clk), .rst(rst),
        .model_we(c3_we), .model_addr(c3_addr), .model_data(model_data),
        .in_full(pool1_full_r), .in_sel(c3_in_sel), .p1_raddr(c3_p1_raddr),
        .p1_rdata(p1_rdata[c3_in_sel]), .in_release(c3_in_release),
        .out_free(~x_full_r), .out_sel(c3_out_sel), .out_we(c3_out_we),
        .out_idx(c3_out_idx), .out_level(c3_out_level), .out_commit(c3_out_commit), .busy(c3_busy));

    wire        fc_in_sel, fc_in_release, fc_dst_we, fc_dst_sel;
    wire [1:0]  fc_src_sel;
    wire [5:0]  fc_src_raddr;
    wire [3:0]  fc_dst_widx;
    wire [39:0] fc_dst_word;
    wire [39:0] x_rdata [0:1];
    wire [39:0] y_rdata, z_rdata;
    generate
        for (b = 0; b < 2; b = b + 1) begin : xbuf
            wire [39:0] q;
            cpsnn_lane_mem #(.WORDS(64), .LANES(8), .LANE_BITS(5)) u_x (
                .clk(clk), .we(c3_out_we && c3_out_sel == b), .waddr(c3_out_idx[8:3]),
                .wlane(8'b1 << c3_out_idx[2:0]), .wdata({8{c3_out_level}}),
                .raddr(fc_src_raddr), .rdata(q));
            assign x_rdata[b] = q;
        end
    endgenerate
    // FC writes a whole 8-level word per clock (24 levels per neuron block)
    cpsnn_lane_mem #(.WORDS(64), .LANES(8), .LANE_BITS(5)) u_y (
        .clk(clk), .we(fc_dst_we && !fc_dst_sel), .waddr({2'b0, fc_dst_widx}),
        .wlane(8'hff), .wdata(fc_dst_word),
        .raddr(fc_src_raddr), .rdata(y_rdata));
    cpsnn_lane_mem #(.WORDS(64), .LANES(8), .LANE_BITS(5)) u_z (
        .clk(clk), .we(fc_dst_we && fc_dst_sel), .waddr({2'b0, fc_dst_widx}),
        .wlane(8'hff), .wdata(fc_dst_word),
        .raddr(fc_src_raddr), .rdata(z_rdata));
    wire [39:0] fc_src_rdata = (fc_src_sel == 2'd0) ? x_rdata[fc_in_sel] :
                               (fc_src_sel == 2'd1) ? y_rdata : z_rdata;
    always @(posedge clk) begin
        if (rst) x_full_r <= 2'b00;
        else begin
            if (c3_out_commit) x_full_r[c3_out_sel] <= 1'b1;
            if (fc_in_release) x_full_r[fc_in_sel] <= 1'b0;
        end
    end

    // ---- FC -> results ------------------------------------------------------------------
    wire         fc_res_valid;
    wire [3:0]   fc_res_pred;
    wire [139:0] fc_res_counts;
    reg  [3:0]   res_wp, res_rp;
    reg  [143:0] res_fifo [0:15];
    assign res_count = res_count_r;
    assign res_pred = res_fifo[res_rp][143:140];
    assign res_counts = res_fifo[res_rp][139:0];
    wire res_do_pop = (dma_active ? d_res_pop : res_pop) && res_count_r != 5'd0;
    assign image_done = fc_res_valid;
    cpsnn_fc_engine u_fc (
        .clk(clk), .rst(rst),
        .gate_we(fcg_we), .gate_addr(fcg_addr), .gate_data(model_data),
        .thr_we(fct_we), .thr_addr(fct_addr), .thr_data(model_data),
        .in_full(x_full_r), .in_sel(fc_in_sel), .in_release(fc_in_release),
        .src_sel(fc_src_sel), .src_raddr(fc_src_raddr), .src_rdata(fc_src_rdata),
        .dst_we(fc_dst_we), .dst_sel(fc_dst_sel), .dst_widx(fc_dst_widx), .dst_word(fc_dst_word),
        .res_ready(res_count_r < 5'd15), .res_valid(fc_res_valid),
        .res_pred(fc_res_pred), .res_counts(fc_res_counts), .busy(fc_busy));
    always @(posedge clk) begin
        if (rst) begin res_count_r <= 5'd0; res_wp <= 4'd0; res_rp <= 4'd0; end
        else begin
            if (fc_res_valid) begin res_fifo[res_wp] <= {fc_res_pred, fc_res_counts}; res_wp <= res_wp + 4'd1; end
            if (res_do_pop) res_rp <= res_rp + 4'd1;
            res_count_r <= res_count_r + fc_res_valid - res_do_pop;
        end
    end
endmodule
