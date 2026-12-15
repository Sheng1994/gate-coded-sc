// The VGG16 gate accelerator core: descriptor table, activation store, gate
// buffer, packet fetcher + two AXI4 readers, the engine, the batch/layer
// sequencer and the result FIFO.
module cpsnn_vgg_core #(
    parameter BATCH      = 2,
    parameter ACT_WORDS  = 24576,
    parameter ACT_ADDR   = 15,
    parameter ADDR_WIDTH = 32,
    parameter MAX_OUTSTANDING = 4,
    parameter P          = 32,       // output channels per engine tile (cpsnn_vgg_engine)
    parameter ENGINE     = 0,        // 0: gate streams (cpsnn_vgg_engine), 1: level domain (cpsnn_vgg_engine_ld),
                                     // 2: signed INTn weights x levels (cpsnn_vgg_engine_int, rebuttal E1)
    parameter WB         = 4,        // ENGINE 2: weight bits (3 or 4)
    parameter TW         = ENGINE == 2 ? 23 : 18   // threshold lane: {dir, T}
) (
    input  wire                  clk,
    input  wire                  rst,
    // descriptors (idle only)
    input  wire                  desc_we,
    input  wire [6:0]            desc_addr,        // layer*8 + word
    input  wire [31:0]           desc_data,
    input  wire [3:0]            n_layers,
    input  wire [ADDR_WIDTH-1:0] gate_base,
    input  wire                  enable,
    // images: word index within the write slot's batch (b*1024 + y*32 + x), three pixels
    input  wire                  img_we,
    input  wire [11:0]           img_word,
    input  wire [23:0]           img_rgb,
    input  wire                  img_commit,
    output wire [1:0]            img_full,
    output wire                  img_wsel,
    output wire                  img_ready,        // the previous image word has been stored
    // results
    output wire [4:0]            res_count,
    input  wire                  res_pop,
    output wire [3:0]            res_pred,
    output wire [169:0]          res_counts,
    // status
    output wire                  engine_busy,
    output wire                  fetcher_busy,
    output wire                  batch_running,
    output wire [3:0]            cur_layer,
    output wire                  image_done,
    output wire [31:0]           fetch_beats,
    output wire [31:0]           wait_cycles,
    output wire                  axi_error,
    // debug: beats and first error response of each reader, fetcher state
    output wire [31:0]           fetch_beats0,
    output wire [31:0]           fetch_beats1,
    output wire [5:0]            axi_error_dbg,   // {resp1, resp0, err1, err0}
    output wire [31:0]           fetch_dbg,
    // AXI4 read masters: packet half 0 (m_axi) and half 1 (m1_axi)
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
    output wire [ADDR_WIDTH-1:0] m1_axi_araddr,
    output wire [7:0]            m1_axi_arlen,
    output wire [2:0]            m1_axi_arsize,
    output wire [1:0]            m1_axi_arburst,
    output wire [3:0]            m1_axi_arcache,
    output wire [2:0]            m1_axi_arprot,
    output wire                  m1_axi_arvalid,
    input  wire                  m1_axi_arready,
    input  wire [63:0]           m1_axi_rdata,
    input  wire [1:0]            m1_axi_rresp,
    input  wire                  m1_axi_rlast,
    input  wire                  m1_axi_rvalid,
    output wire                  m1_axi_rready
);
    localparam H = P / 2;
    // ---- descriptor table -------------------------------------------------------
    reg [31:0] desc [0:127];
    integer di;
    initial for (di = 0; di < 128; di = di + 1) desc[di] = 32'd0;
    // descriptor writes (idle only) pass one register first, replicated so no bus bit spans the whole table
    reg        desc_we_r;
    reg [6:0]  desc_addr_r;
    (* max_fanout = 16 *) reg [31:0] desc_data_r;
    always @(posedge clk) begin
        desc_we_r <= desc_we; desc_addr_r <= desc_addr; desc_data_r <= desc_data;
        if (desc_we_r) desc[desc_addr_r] <= desc_data_r;
    end

    // ---- image input: two slots of BATCH x 1024 words at the top of the store ----
    localparam SLOT_WORDS = BATCH * 1024;
    reg  [1:0] img_full_r;
    reg        img_wsel_r;
    assign img_full = img_full_r;
    assign img_wsel = img_wsel_r;
    wire [14:0] img_levels;
    cpsnn_quantizer q0 (.pixel(img_rgb[7:0]),   .level(img_levels[4:0]));
    cpsnn_quantizer q1 (.pixel(img_rgb[15:8]),  .level(img_levels[9:5]));
    cpsnn_quantizer q2 (.pixel(img_rgb[23:16]), .level(img_levels[14:10]));
    // layer 0's descriptor gives in_base of slot 0 and the slot stride in w3[31:16]
    wire [ACT_ADDR-1:0] slot_stride = desc[3][16 +: ACT_ADDR];
    wire [ACT_ADDR-1:0] img_waddr = desc[2][ACT_ADDR-1:0] + (img_wsel_r ? slot_stride : {ACT_ADDR{1'b0}}) + img_word;
    // the store has one write port; a host word waits in a holding register for a clock the engine is not writing
    reg                 img_pend;
    reg  [ACT_ADDR-1:0] img_pend_addr;
    reg  [14:0]         img_pend_lv;
    wire                act_we;
    wire                host_write_now = img_pend && !act_we;
    assign img_ready = !img_pend;
    always @(posedge clk) begin
        if (rst) img_pend <= 1'b0;
        else if (img_we) begin img_pend <= 1'b1; img_pend_addr <= img_waddr; img_pend_lv <= img_levels; end
        else if (host_write_now) img_pend <= 1'b0;
    end

    // ---- engine, fetcher, memories --------------------------------------------------
    reg  [3:0]  layer;
    reg         run_slot;
    // the running layer's descriptor, latched at layer start so the engine sees registers, not a 128:1 mux
    reg  [31:0] d0, d1, d2, d3, d4, d5;
    // registered: it changes only at a layer / batch start, and the engine issues its first address clocks later
    reg  [ACT_ADDR-1:0] in_base;
    always @(posedge clk) in_base <= d2[ACT_ADDR-1:0] + (run_slot && layer == 4'd0 ? d3[16 +: ACT_ADDR] : {ACT_ADDR{1'b0}});
    wire        eng_start, eng_done, half_release, half_release_idx;
    wire [1:0]  half_full;
    wire [9:0]  g_raddr_next;
    wire [P*64-1:0] g_rdata_mem;
    (* max_fanout = 4 *) reg [P*64-1:0] g_rdata;                 // every bit feeds 4 row pairs' distributed RAM
    wire [4:0]  t_raddr;
    wire [P*TW-1:0] t_rdata;
    wire [ACT_ADDR-1:0] act_raddr_next, act_waddr;
    wire [79:0] act_rdata, act_wdata;
    wire        eng_res_valid;
    wire [3:0]  eng_res_pred;
    wire [169:0] eng_res_counts;
    wire        g_we0, g_we1, t_we0, t_we1;
    wire [9:0]  g_waddr0, g_waddr1;
    wire [H-1:0] g_wlane0, g_wlane1, t_wlane0, t_wlane1;
    wire [63:0] g_wdata0, g_wdata1;
    wire [4:0]  t_waddr0, t_waddr1;
    wire [TW-1:0] t_wdata0, t_wdata1;
    wire [3:0]  f_layer;
    wire [31:0] fd1 = desc[{f_layer, 3'd1}], fd6 = desc[{f_layer, 3'd6}];
    wire        req_valid, beat_valid0, beat_valid1, stream_done0, stream_done1;
    wire [ADDR_WIDTH-1:0] req_addr0, req_addr1;
    wire [23:0] req_bytes;
    wire [63:0] beat_data0, beat_data1;
    wire [31:0] beats0, beats1;
    wire        err0, err1;
    wire [1:0]  resp0, resp1;
    assign fetch_beats = beats0 + beats1;
    assign axi_error = err0 | err1;
    assign fetch_beats0 = beats0;
    assign fetch_beats1 = beats1;
    assign axi_error_dbg = {resp1, resp0, err1, err0};

    always @(posedge clk) g_rdata <= g_rdata_mem;                 // second clock of the gate read
    // gate buffer and thresholds in two halves, lanes / rows 0 .. H-1 and H .. P-1, each written by its reader
    cpsnn_lane_mem #(.WORDS(1024), .LANES(H), .LANE_BITS(64), .REG_ADDR(1), .REG_WRITE(1)) u_gates0 (  // per-lane address regs
        .clk(clk), .we(g_we0), .waddr(g_waddr0), .wlane(g_wlane0), .wdata({H{g_wdata0}}),
        .raddr(g_raddr_next), .rdata(g_rdata_mem[0 +: H*64]));
    cpsnn_lane_mem #(.WORDS(1024), .LANES(H), .LANE_BITS(64), .REG_ADDR(1), .REG_WRITE(1)) u_gates1 (
        .clk(clk), .we(g_we1), .waddr(g_waddr1), .wlane(g_wlane1), .wdata({H{g_wdata1}}),
        .raddr(g_raddr_next), .rdata(g_rdata_mem[H*64 +: H*64]));
    cpsnn_lane_mem #(.WORDS(32), .LANES(H), .LANE_BITS(TW)) u_thr0 (
        .clk(clk), .we(t_we0), .waddr(t_waddr0), .wlane(t_wlane0), .wdata({H{t_wdata0}}),
        .raddr(t_raddr), .rdata(t_rdata[0 +: H*TW]));
    cpsnn_lane_mem #(.WORDS(32), .LANES(H), .LANE_BITS(TW)) u_thr1 (
        .clk(clk), .we(t_we1), .waddr(t_waddr1), .wlane(t_wlane1), .wdata({H{t_wdata1}}),
        .raddr(t_raddr), .rdata(t_rdata[H*TW +: H*TW]));
    cpsnn_vgg_act_mem #(.WORDS(ACT_WORDS), .ADDR_W(ACT_ADDR)) u_act (
        .clk(clk), .we(act_we || host_write_now), .waddr(act_we ? act_waddr : img_pend_addr),
        .wdata(act_we ? act_wdata : {65'd0, img_pend_lv}), .raddr_next(act_raddr_next), .rdata(act_rdata));

    generate if (ENGINE == 2) begin : eng_int
    cpsnn_vgg_engine_int #(.ACT_ADDR(ACT_ADDR), .P(P), .WB(WB)) u_eng (
        .clk(clk), .rst(rst),
        .log2_g(d0[2:0]), .log2_h(d0[5:3]), .log2_w(d0[8:6]), .log2_ho(d1[18:16]), .log2_wo(d1[26:24]),
        .pool(d0[9]), .one_by_one(d0[10]), .readout(d0[11]), .n_ob(d1[7:0]), .n_ib(d1[15:8]),
        .in_base(in_base), .in_stride(d3[ACT_ADDR-1:0]), .out_base(d4[ACT_ADDR-1:0]), .out_stride(d5[ACT_ADDR-1:0]),
        .batch(BATCH[3:0]), .start(eng_start), .done(eng_done),
        .half_full(half_full), .half_release(half_release), .half_release_idx(half_release_idx), .wait_cycles(wait_cycles),
        .g_raddr_next(g_raddr_next), .g_rdata(g_rdata), .t_raddr(t_raddr), .t_rdata(t_rdata),
        .act_raddr_next(act_raddr_next), .act_rdata(act_rdata), .act_we(act_we), .act_waddr(act_waddr), .act_wdata(act_wdata),
        .res_valid(eng_res_valid), .res_pred(eng_res_pred), .res_counts(eng_res_counts), .busy(engine_busy));
    end else if (ENGINE == 1) begin : eng_ld
    cpsnn_vgg_engine_ld #(.ACT_ADDR(ACT_ADDR), .P(P)) u_eng (
        .clk(clk), .rst(rst),
        .log2_g(d0[2:0]), .log2_h(d0[5:3]), .log2_w(d0[8:6]), .log2_ho(d1[18:16]), .log2_wo(d1[26:24]),
        .pool(d0[9]), .one_by_one(d0[10]), .readout(d0[11]), .n_ob(d1[7:0]), .n_ib(d1[15:8]),
        .in_base(in_base), .in_stride(d3[ACT_ADDR-1:0]), .out_base(d4[ACT_ADDR-1:0]), .out_stride(d5[ACT_ADDR-1:0]),
        .batch(BATCH[3:0]), .start(eng_start), .done(eng_done),
        .half_full(half_full), .half_release(half_release), .half_release_idx(half_release_idx), .wait_cycles(wait_cycles),
        .g_raddr_next(g_raddr_next), .g_rdata(g_rdata), .t_raddr(t_raddr), .t_rdata(t_rdata),
        .act_raddr_next(act_raddr_next), .act_rdata(act_rdata), .act_we(act_we), .act_waddr(act_waddr), .act_wdata(act_wdata),
        .res_valid(eng_res_valid), .res_pred(eng_res_pred), .res_counts(eng_res_counts), .busy(engine_busy));
    end else begin : eng_stream
    cpsnn_vgg_engine #(.ACT_ADDR(ACT_ADDR), .P(P)) u_eng (
        .clk(clk), .rst(rst),
        .log2_g(d0[2:0]), .log2_h(d0[5:3]), .log2_w(d0[8:6]), .log2_ho(d1[18:16]), .log2_wo(d1[26:24]),
        .pool(d0[9]), .one_by_one(d0[10]), .readout(d0[11]), .n_ob(d1[7:0]), .n_ib(d1[15:8]),
        .in_base(in_base), .in_stride(d3[ACT_ADDR-1:0]), .out_base(d4[ACT_ADDR-1:0]), .out_stride(d5[ACT_ADDR-1:0]),
        .batch(BATCH[3:0]), .start(eng_start), .done(eng_done),
        .half_full(half_full), .half_release(half_release), .half_release_idx(half_release_idx), .wait_cycles(wait_cycles),
        .g_raddr_next(g_raddr_next), .g_rdata(g_rdata), .t_raddr(t_raddr), .t_rdata(t_rdata),
        .act_raddr_next(act_raddr_next), .act_rdata(act_rdata), .act_we(act_we), .act_waddr(act_waddr), .act_wdata(act_wdata),
        .res_valid(eng_res_valid), .res_pred(eng_res_pred), .res_counts(eng_res_counts), .busy(engine_busy));
    end endgenerate

    cpsnn_vgg_fetcher #(.ADDR_WIDTH(ADDR_WIDTH), .P(P), .TW(TW)) u_fetch (
        .clk(clk), .rst(rst), .enable(enable), .gate_base(gate_base), .n_layers(n_layers),
        .f_layer(f_layer), .f_n_ob(fd1[7:0]), .f_n_ib(fd1[15:8]), .f_pkt_bytes(fd6[23:0]),
        .half_full(half_full), .half_release(half_release), .half_release_idx(half_release_idx),
        .g_we0(g_we0), .g_we1(g_we1), .g_waddr0(g_waddr0), .g_waddr1(g_waddr1), .g_wlane0(g_wlane0), .g_wlane1(g_wlane1),
        .g_wdata0(g_wdata0), .g_wdata1(g_wdata1),
        .t_we0(t_we0), .t_we1(t_we1), .t_waddr0(t_waddr0), .t_waddr1(t_waddr1), .t_wlane0(t_wlane0), .t_wlane1(t_wlane1),
        .t_wdata0(t_wdata0), .t_wdata1(t_wdata1),
        .req_valid(req_valid), .req_addr0(req_addr0), .req_addr1(req_addr1), .req_bytes(req_bytes),
        .beat_valid0(beat_valid0), .beat_valid1(beat_valid1), .beat_data0(beat_data0), .beat_data1(beat_data1),
        .stream_done0(stream_done0), .stream_done1(stream_done1), .busy(fetcher_busy), .dbg(fetch_dbg));

    cpsnn_axi4_reader #(.ADDR_WIDTH(ADDR_WIDTH), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_rd0 (
        .clk(clk), .rst(rst), .req_valid(req_valid), .req_addr(req_addr0), .req_bytes(req_bytes), .req_ready(),
        .beat_valid(beat_valid0), .beat_data(beat_data0), .stream_done(stream_done0), .beats_total(beats0),
        .slave_error(err0), .error_resp(resp0),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst),
        .m_axi_arcache(m_axi_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready));
    cpsnn_axi4_reader #(.ADDR_WIDTH(ADDR_WIDTH), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_rd1 (
        .clk(clk), .rst(rst), .req_valid(req_valid), .req_addr(req_addr1), .req_bytes(req_bytes), .req_ready(),
        .beat_valid(beat_valid1), .beat_data(beat_data1), .stream_done(stream_done1), .beats_total(beats1),
        .slave_error(err1), .error_resp(resp1),
        .m_axi_araddr(m1_axi_araddr), .m_axi_arlen(m1_axi_arlen), .m_axi_arsize(m1_axi_arsize), .m_axi_arburst(m1_axi_arburst),
        .m_axi_arcache(m1_axi_arcache), .m_axi_arprot(m1_axi_arprot), .m_axi_arvalid(m1_axi_arvalid), .m_axi_arready(m1_axi_arready),
        .m_axi_rdata(m1_axi_rdata), .m_axi_rresp(m1_axi_rresp), .m_axi_rlast(m1_axi_rlast), .m_axi_rvalid(m1_axi_rvalid),
        .m_axi_rready(m1_axi_rready));

    reg  [4:0]   res_count_r;
    // ---- batch / layer sequencer ---------------------------------------------------------
    localparam B_IDLE = 2'd0, B_START = 2'd1, B_LAYER = 2'd2;
    reg [1:0] bstate;
    reg       eng_start_r, batch_running_r;
    reg       rsel;
    assign eng_start = eng_start_r;
    assign batch_running = batch_running_r;
    assign cur_layer = layer;
    always @(posedge clk) begin
        eng_start_r <= 1'b0;
        if (rst) begin
            bstate <= B_IDLE; img_full_r <= 2'b00; img_wsel_r <= 1'b0; rsel <= 1'b0; batch_running_r <= 1'b0; layer <= 4'd0;
        end else begin
            if (img_commit) begin img_full_r[img_wsel_r] <= 1'b1; img_wsel_r <= ~img_wsel_r; end
            case (bstate)
                B_IDLE: if (enable && img_full_r[rsel] && res_count_r <= 5'd16 - BATCH) begin
                    run_slot <= rsel; layer <= 4'd0; batch_running_r <= 1'b1; bstate <= B_START;
                end
                B_START: begin
                    d0 <= desc[{layer, 3'd0}]; d1 <= desc[{layer, 3'd1}]; d2 <= desc[{layer, 3'd2}];
                    d3 <= desc[{layer, 3'd3}]; d4 <= desc[{layer, 3'd4}]; d5 <= desc[{layer, 3'd5}];
                    eng_start_r <= 1'b1; bstate <= B_LAYER;
                end
                B_LAYER: if (eng_done) begin
                    if (layer == n_layers - 4'd1) begin
                        img_full_r[rsel] <= 1'b0; rsel <= ~rsel; batch_running_r <= 1'b0; bstate <= B_IDLE;
                    end else begin
                        layer <= layer + 4'd1; bstate <= B_START;
                    end
                end
                default: bstate <= B_IDLE;
            endcase
        end
    end

    // ---- result FIFO ------------------------------------------------------------------------
    reg  [3:0]   res_wp, res_rp;
    reg  [173:0] res_fifo [0:15];
    assign res_count = res_count_r;
    assign res_pred = res_fifo[res_rp][173:170];
    assign res_counts = res_fifo[res_rp][169:0];
    wire res_do_pop = res_pop && res_count_r != 5'd0;
    assign image_done = eng_res_valid;
    always @(posedge clk) begin
        if (rst) begin res_count_r <= 5'd0; res_wp <= 4'd0; res_rp <= 4'd0; end
        else begin
            if (eng_res_valid) begin res_fifo[res_wp] <= {eng_res_pred, eng_res_counts}; res_wp <= res_wp + 4'd1; end
            if (res_do_pop) res_rp <= res_rp + 4'd1;
            res_count_r <= res_count_r + eng_res_valid - res_do_pop;
        end
    end
endmodule
