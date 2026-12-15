// INTn weight variant of cpsnn_vgg_engine_ld (FPGA'27 rebuttal E1, reviewers A-5 / D-1): the same ports, descriptors,
// schedule, packets, pooling, writer and sequencing as the level engine (generated from it by
// experiments/int_engine/scripts/gen_engine_int.py); only the synapse, the accumulator width, the threshold compare and
// the readout bias differ.  Each row evaluates 16 synapses per clock, a signed WB-bit weight (the low WB bits of the
// synapse's 4-bit word field) times its 5-bit level m in 0..16, in LUTs (no DSP), and adds them in the same 16-input
// tree; the position's signed sum goes through the same 16 serial thresholds (signed, 22 bits) and level max pooling.
// Readout: argmax over the first 10 rows of sum + bias, bias = the readout layer's threshold entry 0 (signed).
//
// Level-domain variant of cpsnn_vgg_engine (evaluation of the reviewer's M1 question): the same ports, descriptors,
// schedule, thresholds, pooling, writer and readout, and the same counts bit for bit, but no streams.  Proposition 1
// gives a synapse's 16-clock count in closed form, c = f11 a + f10 b + f01 (8 - a) + f00 (8 - b) with a = min(m, 8),
// b = max(m - 8, 0); so instead of 256 lanes x 16 clocks of gate bits per tile, each row evaluates 16 synapses per clock
// directly from their 4-bit codes and 5-bit levels (lane_count) and adds them in a 16-input tree.  Activation word w of
// a tile (16 levels) and gate word w (16 codes per row, tools/pack_model.py --engine level) are consumed the clock they
// land, so the tile needs no activation shadow registers, no LUTRAM, no B2S comparators and no de Bruijn generators.
// Throughput is that of the stream engine (16 synapse evaluations per row per clock).
//
// What follows is the stream engine's description, still true for everything outside the array:
//
// The VGG gate engine: one P-output-channel x 256-lane tile per 16 clocks,
// driven by a layer descriptor.  Loop: for ob: for image: for position: for ib.
//
// Streams.  Two counters walk the same (image, position, sub, ib) sequence:
// the ISSUE counter, LEAD clocks ahead, reads the 16 activation words and 16
// gate words of a tile (word w issued at t = w - LEAD; both memories answer
// two clocks later).  Activation words land in shadow registers; gate words are
// written straight into the next-tile slot of the array's distributed RAM
// (cpsnn_gate_pair).  The COMPUTE counter runs the tile on the active activation
// registers and the current gate slot, which both switch on the edge into t = 0.
// A layer / output block starts with a 16 + LEAD clock preamble and ends with
// a drain, so the streams never stall while running.
//
// Gate word w of a tile (P x 64 bits) is truth-table entry j = w & 3 (= 2X + R)
// of rows (P/4)(w >> 2) .. (P/4)(w >> 2) + P/4 - 1: bit 256 s + l is bit 3 - j
// of the gate number of lane l, row (P/4)(w >> 2) + s (tools/pack_model.py).
//
// Activation words hold 16 channels (5 bits each); the patch order is
// (ky, kx, channel), so word g = ib*16 + i of a tile is offset o = g >> log2G,
// channel group cg = g & (G-1), read at (cg, y+ky-1, x+kx-1) with zero for
// padding.  Output block ob is channels P*ob .. P*ob + P-1: it writes P/16
// words (channel groups (P/16)*ob + k) per (pooled) position.
module cpsnn_vgg_engine_int #(
    parameter ACT_ADDR = 15,
    parameter LEAD     = 5,         // issue lead: 2 clocks of address pipeline + 2 of memory + 1 of slack
    parameter P        = 32,        // output channels per tile (rows of the array), a multiple of 16
    parameter SEG      = 64,        // unused (kept for the instantiation interface)
    parameter WB       = 4,         // weight bits: 4 (INT4, -8..7) or 3 (INT3, -4..3)
    parameter AW       = 22,        // signed accumulator / threshold width
    parameter TW       = AW + 1     // threshold lane {dir, T}
) (
    input  wire                clk,
    input  wire                rst,
    // descriptor
    input  wire [2:0]          log2_g, log2_h, log2_w, log2_ho, log2_wo,
    input  wire                pool,
    input  wire                one_by_one,       // 1x1 patch (fully connected on the 1x1 map): word g = channel group g
    input  wire                readout,          // argmax of the counts instead of thresholds and writes
    input  wire [7:0]          n_ob, n_ib,
    input  wire [ACT_ADDR-1:0] in_base, in_stride, out_base, out_stride,
    input  wire [3:0]          batch,
    input  wire                start,
    output reg                 done,
    // gate buffer halves
    input  wire [1:0]          half_full,
    output reg                 half_release,
    output reg                 half_release_idx,
    output reg  [31:0]         wait_cycles,
    // memories.  The gate and activation read addresses leave one clock early: their last register stage is
    // inside the memories, one copy per lane / bank, so no single register drives every block RAM.
    output wire [9:0]          g_raddr_next,
    input  wire [P*64-1:0]     g_rdata,          // two clocks after the registered address
    output reg  [4:0]          t_raddr,          // {half, k}
    input  wire [P*TW-1:0]     t_rdata,          // P x {dir, T[AW-1:0] signed}, one clock later
    output wire [ACT_ADDR-1:0] act_raddr_next,
    input  wire [79:0]         act_rdata,        // two clocks after the registered address
    output reg                 act_we,
    output reg  [ACT_ADDR-1:0] act_waddr,
    output reg  [79:0]         act_wdata,
    // readout
    output reg                 res_valid,
    output reg  [3:0]          res_pred,
    output reg  [169:0]        res_counts,       // 10 x 17
    output wire                busy
);
    localparam NG    = P / 16;       // output words per position
    localparam S_IDLE = 3'd0, S_WAIT = 3'd1, S_PRE = 3'd2, S_RUN = 3'd3, S_DRAIN = 3'd4, S_NEXT = 3'd5;
    reg [2:0] state;
    assign busy = state != S_IDLE;
    reg [7:0] ob;
    // The fetcher toggles halves per packet across layers and batches; so do we (aligned from reset).
    (* max_fanout = 8 *) reg half;                   // feeds every lane's gate-address register
    wire [2:0] sub_last = pool ? 3'd3 : 3'd0;
    wire [7:0] yo_last = (8'd1 << (pool ? log2_h - 3'd1 : log2_h)) - 8'd1;
    wire [7:0] xo_last = (8'd1 << (pool ? log2_w - 3'd1 : log2_w)) - 8'd1;

    // ---- the two tile counters ------------------------------------------------
    // issue side
    reg [3:0] i_b;  reg [7:0] i_yo, i_xo;  reg [1:0] i_s;  reg [7:0] i_ib;  reg [3:0] i_w;
    reg       i_run;
    wire i_last_tile = i_b == batch - 4'd1 && i_yo == yo_last && i_xo == xo_last && i_s == sub_last[1:0] && i_ib == n_ib - 8'd1;
    // compute side
    reg [3:0] c_b;  reg [7:0] c_yo, c_xo;  reg [1:0] c_s;  reg [7:0] c_ib;  reg [3:0] t;
    wire c_last_ib   = c_ib == n_ib - 8'd1;
    wire c_last_tile = c_b == batch - 4'd1 && c_yo == yo_last && c_xo == xo_last && c_s == sub_last[1:0] && c_last_ib;

    task automatic step_counters;
        inout [3:0] b; inout [7:0] yo, xo; inout [1:0] s; inout [7:0] ib;
        begin
            if (ib != n_ib - 8'd1) ib = ib + 8'd1;
            else begin
                ib = 8'd0;
                if (s != sub_last[1:0]) s = s + 2'd1;
                else begin
                    s = 2'd0;
                    if (xo != xo_last) xo = xo + 8'd1;
                    else begin
                        xo = 8'd0;
                        if (yo != yo_last) yo = yo + 8'd1;
                        else begin yo = 8'd0; b = (b == batch - 4'd1) ? 4'd0 : b + 4'd1; end
                    end
                end
            end
        end
    endtask

    // ---- issue: activation gather address and gate word ------------------------
    wire [7:0]  i_y = pool ? {i_yo[6:0], i_s[1]} : i_yo;
    wire [7:0]  i_x = pool ? {i_xo[6:0], i_s[0]} : i_xo;
    wire [11:0] gw = {i_ib, 4'd0} + i_w;                                       // word index in the patch
    wire [11:0] o_full = gw >> log2_g;
    wire [3:0]  o = one_by_one ? 4'd4 : o_full[3:0];
    wire        o_ok = one_by_one ? (gw < (12'd1 << log2_g)) : (o_full < 12'd9);
    wire [7:0]  cg = gw[7:0] & ((8'd1 << log2_g) - 8'd1);
    reg  [1:0]  ky, kx;
    always @(*) case (o)
        4'd0: begin ky = 0; kx = 0; end  4'd1: begin ky = 0; kx = 1; end  4'd2: begin ky = 0; kx = 2; end
        4'd3: begin ky = 1; kx = 0; end  4'd4: begin ky = 1; kx = 1; end  4'd5: begin ky = 1; kx = 2; end
        4'd6: begin ky = 2; kx = 0; end  4'd7: begin ky = 2; kx = 1; end  default: begin ky = 2; kx = 2; end
    endcase
    // stage A: patch geometry and the image's base address (registered); stage B: the store address.
    // a_off = in_base + i_b * in_stride is formed in stage A so stage B is one add after the plane offset; in_base and
    // in_stride only change at a layer start, several clocks before the first issue.
    reg  [7:0] a_y, a_x, a_cg;  reg [1:0] a_ky, a_kx;  reg a_ok;  reg [3:0] a_w;  reg [7:0] a_ib;
    reg  [ACT_ADDR-1:0] a_off;
    always @(posedge clk) begin
        a_y <= i_y; a_x <= i_x; a_cg <= cg; a_ky <= ky; a_kx <= kx; a_ok <= o_ok; a_w <= i_w; a_ib <= i_ib;
        a_off <= in_base + i_b * in_stride;
    end
    wire signed [9:0] yy = $signed({2'b0, a_y}) + $signed({8'b0, a_ky}) - 10'sd1;
    wire signed [9:0] xx = $signed({2'b0, a_x}) + $signed({8'b0, a_kx}) - 10'sd1;
    wire in_ok = a_ok && yy >= 0 && xx >= 0 && yy < (10'sd1 << log2_h) && xx < (10'sd1 << log2_w);
    // registered: descriptor fields, fixed for a layer and first used clocks after its start
    reg  [3:0] log2_hw, log2_howo;                                             // 4 bits: 5 + 5 must not wrap
    always @(posedge clk) begin
        log2_hw <= {1'b0, log2_h} + {1'b0, log2_w};
        log2_howo <= {1'b0, log2_ho} + {1'b0, log2_wo};
    end
    // stage B (level engine only, for timing): the patch coordinates, their check and the image offset are registered
    // before the plane address is formed, so the store address is shifts and adds of registers.  Every read lands one
    // clock later than in the stream engine (issue + 5); the landing flags below carry one more stage to match.
    reg  [7:0] b_y, b_x, b_cg;  reg b_ok;  reg [3:0] b_w;  reg [7:0] b_ib;  reg [ACT_ADDR-1:0] b_off;
    always @(posedge clk) begin
        b_y <= yy[7:0]; b_x <= xx[7:0]; b_cg <= a_cg; b_ok <= in_ok; b_w <= a_w; b_ib <= a_ib; b_off <= a_off;
    end
    wire [ACT_ADDR-1:0] plane = ({{(ACT_ADDR-8){1'b0}}, b_cg} << log2_hw) + ({{(ACT_ADDR-8){1'b0}}, b_y} << log2_w) + b_x;
    assign act_raddr_next = b_off + plane;                                    // registered in cpsnn_vgg_act_mem
    assign g_raddr_next   = {half, b_ib[4:0], b_w};                           // registered in cpsnn_lane_mem
    integer i;
    reg        v_d1, v_d2, v_d3, v_d4, v_d5, ok_d3, ok_d4, ok_d5;
    // issue flags carried to the landing clock: first word of a position (ib 0, word 0), last word (last ib, word 15),
    // and the position's coordinates.  i_fin stops the stream after the last tile's 16 words: the issue counter keeps
    // cycling that tile until the compute side ends the block, and those repeats must not be accumulated.
    reg        i_fin;
    wire       i_real = i_run && !i_fin;
    reg        f_d1, f_d2, f_d3, f_d4, f_d5, l_d1, l_d2, l_d3, l_d4, l_d5;
    reg [21:0] q_d1, q_d2, q_d3, q_d4, q_d5;                                    // {b, yo, xo, s}
    always @(posedge clk) begin
        v_d1 <= i_real; v_d2 <= v_d1; v_d3 <= v_d2; v_d4 <= v_d3; v_d5 <= v_d4;
        f_d1 <= i_w == 4'd0 && i_ib == 8'd0; f_d2 <= f_d1; f_d3 <= f_d2; f_d4 <= f_d3; f_d5 <= f_d4;
        l_d1 <= i_w == 4'd15 && i_ib == n_ib - 8'd1; l_d2 <= l_d1; l_d3 <= l_d2; l_d4 <= l_d3; l_d5 <= l_d4;
        q_d1 <= {i_b, i_yo, i_xo, i_s}; q_d2 <= q_d1; q_d3 <= q_d2; q_d4 <= q_d3; q_d5 <= q_d4;
        ok_d3 <= b_ok; ok_d4 <= ok_d3; ok_d5 <= ok_d4;      // b_ok is stage B's (issue + 2); data lands at issue + 5
        if (rst) begin v_d1 <= 1'b0; v_d2 <= 1'b0; v_d3 <= 1'b0; v_d4 <= 1'b0; v_d5 <= 1'b0; end
    end

    // ---- the array: P rows x 16 lanes, one activation word and one gate word per clock ----------------------------
    // stage 1: the landing word, zero for padding (level 0; its codes still add their constant, as the gates do)
    reg  [79:0]      e_act;
    reg  [P*64-1:0]  e_gate;
    reg              e_v, e_f, e_l;  reg [21:0] e_q;
    always @(posedge clk) begin
        e_act <= ok_d5 ? act_rdata : 80'd0;
        e_gate <= g_rdata;
        e_v <= v_d5; e_f <= f_d5; e_l <= l_d5; e_q <= q_d5;
        if (rst) e_v <= 1'b0;
    end
    // stage 2: 16 signed products per row; stage 3: four sums of four; stage 4: the row's clock sum
    localparam PW = WB + 6;                                                     // WB-bit signed x 6-bit {0, m}
    wire signed [PW+3:0] rowcount [0:P-1];
    genvar ri, li2, gi;
    generate
        for (ri = 0; ri < P; ri = ri + 1) begin : row
            reg signed [PW-1:0] c1 [0:15];
            reg signed [PW+1:0] c2 [0:3];
            reg signed [PW+3:0] c3;
            for (li2 = 0; li2 < 16; li2 = li2 + 1) begin : lane
                wire        [4:0]    m = e_act[5*li2 +: 5];
                wire signed [WB-1:0] w = e_gate[64*ri + 4*li2 +: WB];                 // two's complement weight
                (* use_dsp = "no" *) wire signed [PW-1:0] prod = w * $signed({1'b0, m});
                always @(posedge clk) c1[li2] <= prod;
            end
            integer k;
            always @(posedge clk) begin
                for (k = 0; k < 4; k = k + 1)
                    c2[k] <= c1[4*k] + c1[4*k+1] + c1[4*k+2] + c1[4*k+3];
                c3 <= c2[0] + c2[1] + c2[2] + c2[3];
            end
            assign rowcount[ri] = c3;
        end
    endgenerate

    // ---- accumulate over the position's words, 3 clocks behind the landing -----------------------------------
    reg [2:0]  v_pipe, f_pipe, l_pipe;
    reg [21:0] q_p1, q_p2, q_p3;
    reg signed [AW-1:0] acc [0:P-1];
    reg signed [AW-1:0] tile_count [0:P-1];
    reg        thr_start;
    reg [3:0]  p_b;  reg [7:0] p_yo, p_xo;  reg [1:0] p_s;                     // coordinates of the finished position
    always @(posedge clk) begin
        v_pipe <= {v_pipe[1:0], e_v};
        f_pipe <= {f_pipe[1:0], e_f};
        l_pipe <= {l_pipe[1:0], e_l};
        q_p1 <= e_q; q_p2 <= q_p1; q_p3 <= q_p2;
        thr_start <= v_pipe[2] && l_pipe[2];
        if (v_pipe[2] && l_pipe[2]) {p_b, p_yo, p_xo, p_s} <= q_p3;
        for (i = 0; i < P; i = i + 1) begin
            if (v_pipe[2]) acc[i] <= (f_pipe[2] ? $signed({AW{1'b0}}) : acc[i]) + rowcount[i];
            if (v_pipe[2] && l_pipe[2]) tile_count[i] <= (f_pipe[2] ? $signed({AW{1'b0}}) : acc[i]) + rowcount[i];
        end
        if (rst) begin v_pipe <= 3'd0; f_pipe <= 3'd0; l_pipe <= 3'd0; thr_start <= 1'b0; end
    end
    reg        t_valid;                                                          // first tile has entered
    wire       run = state == S_RUN && t_valid;

    // ---- thresholds ------------------------------------------------------------------
    reg        thr_act, thr_beat;
    reg [3:0]  thr_k;
    reg [3:0]  thr_b, thr_b_d;  reg [7:0] thr_yo, thr_xo, thr_yo_d, thr_xo_d;  reg [1:0] thr_s, thr_s_d;
    reg [ACT_ADDR-1:0] wr_base, wr_base_d;                  // out_base + image offset + block offset, ready long before the write
    wire [4:0] lv [0:P-1];
    wire       lv_done [0:P-1];
    always @(*) t_raddr = {half, thr_start ? 4'd0 : thr_k};
    always @(posedge clk) begin
        thr_beat <= (thr_start && !readout) || thr_act;
        thr_b_d <= thr_b; thr_yo_d <= thr_yo; thr_xo_d <= thr_xo; thr_s_d <= thr_s; wr_base_d <= wr_base;
        if (thr_act && thr_k == 4'd2)
            wr_base <= out_base + thr_b * out_stride + (({{(ACT_ADDR-8){1'b0}}, ob} * NG) << log2_howo);
        if (thr_act) begin
            thr_k <= thr_k + 4'd1;
            if (thr_k == 4'd15) thr_act <= 1'b0;
        end
        if (thr_start) begin
            thr_k <= 4'd1; thr_act <= !readout;
            thr_b <= p_b; thr_yo <= p_yo; thr_xo <= p_xo; thr_s <= p_s;
        end
        if (rst) begin thr_act <= 1'b0; thr_beat <= 1'b0; end
    end
    generate
        for (gi = 0; gi < P; gi = gi + 1) begin : neuron
            cpsnn_threshold_serial_s #(.W(AW)) u_n (
                .clk(clk), .rst(rst), .start(thr_start && !readout), .count(tile_count[gi]),
                .beat(thr_beat), .thr(t_rdata[TW*gi +: AW]), .dir_down(t_rdata[TW*gi + AW]),
                .level_out(lv[gi]), .done(lv_done[gi]));
        end
    endgenerate

    // ---- pooling and the writer: NG words per position, one per clock --------------------------
    // wq is a flat vector: channel i at bits 5i (word i / 16, field i % 16).  Written as an array of words with a
    // computed part-select, Vivado 2026.1 synthesis propagated constant 0 into word 1 and swept channels 16..31 and
    // half the array away (Verilator simulated it correctly).
    reg [4:0]          pmax [0:P-1];
    reg [80*NG-1:0]    wq;
    reg                wq_act;
    reg [3:0]          wq_k;
    reg [ACT_ADDR-1:0] wq_addr;
    always @(posedge clk) begin
        act_we <= 1'b0;
        if (lv_done[0]) begin
            for (i = 0; i < P; i = i + 1) begin
                pmax[i] <= (thr_s_d == 2'd0 || lv[i] > pmax[i]) ? lv[i] : pmax[i];
                wq[5*i +: 5] <= (!pool || thr_s_d == 2'd0 || lv[i] > pmax[i]) ? lv[i] : pmax[i];
            end
            if (!pool || thr_s_d == 2'd3) begin
                wq_act <= 1'b1; wq_k <= 4'd0;
                wq_addr <= wr_base_d + ({{(ACT_ADDR-8){1'b0}}, thr_yo_d} << log2_wo) + thr_xo_d;
            end
        end
        if (wq_act) begin
            act_we <= 1'b1;
            act_waddr <= wq_addr + ({{(ACT_ADDR-4){1'b0}}, wq_k} << log2_howo);
            act_wdata <= wq[80*wq_k +: 80];
            wq_k <= wq_k + 4'd1;
            if (wq_k == NG - 1) wq_act <= 1'b0;
        end
        if (rst) begin act_we <= 1'b0; wq_act <= 1'b0; end
    end

    // ---- readout: argmax over classes 0..9 of count + bias, lowest index on ties -----------------------------
    // The readout layer's threshold entry 0 of row j is class j's signed bias; t_raddr = {half, 0} on thr_start, so it
    // lands one clock later (rb_v), when the biased counts are formed.  One readout per image.
    reg        rb_v, am_act, am_v;
    reg [3:0]  am_i, am_si;
    reg signed [AW-1:0] rb [0:9];
    reg signed [AW-1:0] am_best, am_sc;
    always @(posedge clk) begin
        res_valid <= 1'b0;
        rb_v <= thr_start && readout;
        if (rb_v) begin
            for (i = 0; i < 10; i = i + 1) begin
                rb[i] <= tile_count[i] + $signed(t_rdata[TW*i +: AW]);
                res_counts[17*i +: 17] <= tile_count[i][16:0] + t_rdata[TW*i +: 17];
            end
            am_act <= 1'b1; am_i <= 4'd0;
        end
        am_v <= am_act; am_si <= am_i; am_sc <= rb[am_i];
        if (am_act) begin
            am_i <= am_i + 4'd1;
            if (am_i == 4'd9) am_act <= 1'b0;
        end
        if (am_v) begin
            if (am_si == 4'd0 || am_sc > am_best) begin am_best <= am_sc; res_pred <= am_si; end
            if (am_si == 4'd9) res_valid <= 1'b1;
        end
        if (rst) begin rb_v <= 1'b0; am_act <= 1'b0; am_v <= 1'b0; res_valid <= 1'b0; end
    end

    // ---- sequencing -------------------------------------------------------------------------
    reg [6:0] cnt;
    reg [3:0] nb; reg [7:0] nyo, nxo; reg [1:0] ns; reg [7:0] nib;               // scratch for the task
    always @(posedge clk) begin
        done <= 1'b0; half_release <= 1'b0;
        if (rst) begin
            state <= S_IDLE; i_run <= 1'b0; t_valid <= 1'b0; wait_cycles <= 32'd0; ob <= 8'd0; half <= 1'b0;
        end else case (state)
            S_IDLE: if (start) begin ob <= 8'd0; state <= S_WAIT; end
            S_WAIT: begin
                if (half_full[half]) begin
                    i_b <= 4'd0; i_yo <= 8'd0; i_xo <= 8'd0; i_s <= 2'd0; i_ib <= 8'd0; i_w <= 4'd0; i_run <= 1'b1;
                    i_fin <= 1'b0;
                    c_b <= 4'd0; c_yo <= 8'd0; c_xo <= 8'd0; c_s <= 2'd0; c_ib <= 8'd0;
                    t <= 4'd0; t_valid <= 1'b0; cnt <= 7'd0; state <= S_PRE;
                end else wait_cycles <= wait_cycles + 32'd1;
            end
            S_PRE: begin                                    // 15 + LEAD clocks of issue, then one dummy t = 15
                cnt <= cnt + 7'd1;
                if (cnt == LEAD + 14) begin t <= 4'd15; state <= S_RUN; end   // that clock's edge swaps, t -> 0
            end
            S_RUN: begin
                t <= t + 4'd1;
                if (t == 4'd15) begin
                    t_valid <= 1'b1;
                    if (t_valid) begin
                        if (c_last_tile) begin i_run <= 1'b0; cnt <= 7'd0; state <= S_DRAIN; end
                        else begin
                            nb = c_b; nyo = c_yo; nxo = c_xo; ns = c_s; nib = c_ib;
                            step_counters(nb, nyo, nxo, ns, nib);
                            c_b <= nb; c_yo <= nyo; c_xo <= nxo; c_s <= ns; c_ib <= nib;
                        end
                    end
                end
            end
            S_DRAIN: begin
                cnt <= cnt + 7'd1;
                if (cnt == 7'd60) begin
                    half_release <= 1'b1; half_release_idx <= half; half <= ~half;
                    state <= S_NEXT;
                end
            end
            S_NEXT: begin
                if (ob == n_ob - 8'd1) begin done <= 1'b1; state <= S_IDLE; end
                else begin ob <= ob + 8'd1; state <= S_WAIT; end
            end
            default: state <= S_IDLE;
        endcase
        // the issue stream, free-running while i_run
        if (i_run) begin
            i_w <= i_w + 4'd1;
            if (i_w == 4'd15 && i_last_tile) i_fin <= 1'b1;
            if (i_w == 4'd15 && !i_last_tile) begin
                nb = i_b; nyo = i_yo; nxo = i_xo; ns = i_s; nib = i_ib;
                step_counters(nb, nyo, nxo, ns, nib);
                i_b <= nb; i_yo <= nyo; i_xo <= nxo; i_s <= ns; i_ib <= nib;
            end
        end
    end
endmodule
