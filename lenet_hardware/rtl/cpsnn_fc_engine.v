// FC: the three gate fully-connected layers C5 (400 -> 120), F6 (120 -> 84)
// and OUT (84 -> 10, argmax), one after the other on a 24-neuron x 128-input
// tile of 3,072 lanes.
//
// Tile loop: neuron block nb outer, input block ib inner, 16 clocks each; the
// row accumulators run over the ib blocks and hand the 24 counts to the serial
// threshold neurons at the last one.  25 tiles per image: C5 5 x 4, F6 4 x 1,
// OUT 1 x 1.  The gates of every tile are different and live in block RAM:
// 16 words x 768 bits per tile, one word per clock, read one tile ahead and
// written straight into the idle slot of the LUTRAM gate store.  The gate word
// and the 8-level word arriving at clock t belong to index t; word 15 arrives on
// the last clock, as the slots swap.  Word 0 of the next tile is therefore
// issued on the previous tile's last clock, which is why a layer starts with a
// 17-clock preamble (a dummy tile entered at t = 15).
//
// Gate memory layout (768-bit words, word address = base + (nb*n_ib + ib)*16 + k):
// word k is truth-table entry j = k >> 2 (= 2X + R) of row pairs 3(k & 3) + h,
// h = 0..2: bit 256h + 128s + q = bit 3 - j of the gate of input ib*128 + q,
// neuron nb*24 + 2(3(k & 3) + h) + s.
//   C5 words 0..319 (5 x 4 tiles), F6 320..383 (4 x 1), OUT 384..399 (1 x 1).
// Host word address = word*32 + w, host word w < 24 holding bits 32w .. 32w+31.
// Gates of padded lanes / rows must be 0 (FALSE) - the packer guarantees it.
// Threshold memory: word address (blk*32 + r)*16 + k, r < 24, blk = C5 nb
// (0..4) or 5 + F6 nb (5..8); {dir at bit 15, T[13:0]}.
// Levels go to Y / Z a whole 8-level word per clock (3 per block); F6's padded
// neurons 84..95 are written too and never read with a TRUE gate.
module cpsnn_fc_engine (
    input  wire         clk,
    input  wire         rst,
    input  wire         gate_we,
    input  wire [13:0]  gate_addr,
    input  wire [31:0]  gate_data,
    input  wire         thr_we,
    input  wire [12:0]  thr_addr,
    input  wire [31:0]  thr_data,
    // source levels: X[in_sel] (pool2, from C3), Y (C5 out), Z (F6 out); 8 levels per word
    input  wire [1:0]   in_full,
    output reg          in_sel,
    output reg          in_release,
    output wire [1:0]   src_sel,       // 0: X[in_sel], 1: Y, 2: Z
    output wire [5:0]   src_raddr,
    input  wire [39:0]  src_rdata,     // one clock after src_raddr
    output reg          dst_we,        // level words: layer 0 -> Y, layer 1 -> Z
    output wire         dst_sel,
    output reg  [3:0]   dst_widx,      // levels 8*dst_widx .. 8*dst_widx + 7
    output reg  [39:0]  dst_word,      // level 8*dst_widx + l at 5l
    // the OUT layer's counts and argmax
    input  wire         res_ready,
    output reg          res_valid,
    output reg  [3:0]   res_pred,
    output reg  [139:0] res_counts,    // 10 x 14 bits
    output wire         busy
);
    localparam S_IDLE = 3'd0, S_SETUP = 3'd1, S_PRE = 3'd2, S_RUN = 3'd3, S_DRAIN = 3'd4, S_FLIP = 3'd5;
    reg [2:0] state;
    assign busy = state != S_IDLE;

    // ---- layer table ----------------------------------------------------------
    reg [1:0] layer;
    wire [2:0] n_ib  = (layer == 2'd0) ? 3'd4 : 3'd1;
    wire [3:0] n_nb  = (layer == 2'd0) ? 4'd5 : (layer == 2'd1) ? 4'd4 : 4'd1;
    wire [9:0] gbase = (layer == 2'd0) ? 10'd0 : (layer == 2'd1) ? 10'd320 : 10'd384;
    wire [3:0] tbase = (layer == 2'd0) ? 4'd0 : 4'd5;
    wire       is_out = layer == 2'd2;
    assign src_sel = layer;
    assign dst_sel = layer[0];

    // ---- memories ---------------------------------------------------------------
    reg  [8:0]   g_raddr;
    wire [767:0] g_rdata;
    cpsnn_lane_mem #(.WORDS(512), .LANES(24), .LANE_BITS(32)) u_gates (
        .clk(clk), .we(gate_we), .waddr(gate_addr[13:5]), .wlane(24'b1 << gate_addr[4:0]),
        .wdata({24{gate_data}}), .raddr(g_raddr), .rdata(g_rdata));
    reg  [7:0]   thr_raddr;
    wire [359:0] thr_rdata;
    cpsnn_lane_mem #(.WORDS(256), .LANES(24), .LANE_BITS(15)) u_thr (
        .clk(clk), .we(thr_we), .waddr({thr_addr[12:9], thr_addr[3:0]}), .wlane(24'b1 << thr_addr[8:4]),
        .wdata({24{thr_data[15], thr_data[13:0]}}), .raddr(thr_raddr), .rdata(thr_rdata));

    // ---- tile counters ------------------------------------------------------------
    reg [3:0] nb, prev_nb, f_nb;
    reg [2:0] ib, f_ib;
    reg [3:0] t;
    wire last_ib   = ib == n_ib - 3'd1;
    wire last_tile = last_ib && nb == n_nb - 4'd1;
    wire [3:0] nnb = last_ib ? nb + 4'd1 : nb;
    wire [2:0] nib = last_ib ? 3'd0 : ib + 3'd1;
    wire f_last_ib = f_ib == n_ib - 3'd1;
    wire [3:0] nf_nb = f_last_ib ? f_nb + 4'd1 : f_nb;
    wire [2:0] nf_ib = f_last_ib ? 3'd0 : f_ib + 3'd1;

    // ---- fetch one tile ahead ---------------------------------------------------
    // At t = 15 the request is word 0 of the tile after f; otherwise word t+1 of f.
    wire       fetching = state == S_PRE || state == S_RUN;
    wire [3:0] q_nb  = (t == 4'd15) ? nf_nb : f_nb;
    wire [2:0] q_ib  = (t == 4'd15) ? nf_ib : f_ib;
    wire [3:0] q_row = t + 4'd1;
    // gbase is a multiple of 16, so the word index is appended rather than added; both tile bases come from
    // registers only and t just picks one (t -> tile index -> adder -> BRAM address missed 142.857 MHz).
    wire [9:0] f_tile  = f_nb * n_ib + f_ib;
    wire [9:0] nf_tile = nf_nb * n_ib + nf_ib;
    wire [5:0] f_base  = gbase[9:4] + f_tile[5:0];
    wire [5:0] nf_base = gbase[9:4] + nf_tile[5:0];
    always @(*) g_raddr = {(t == 4'd15) ? nf_base[4:0] : f_base[4:0], q_row};
    assign src_raddr = {q_ib[1:0], q_row};

    // The gate words go from the memory output straight into the idle slot of the gate store (below); the levels
    // still go through a shadow register and are swapped in with the slots.
    reg [39:0]  l_sh [0:14];
    reg [639:0] lact;                                     // level q at 5q
    reg         rslot;                                    // slot of the running tile; the next one goes into ~rslot
    integer i;
    always @(posedge clk) begin
        if (fetching) begin
            if (t != 4'd15) l_sh[t] <= src_rdata;
            else begin
                for (i = 0; i < 15; i = i + 1) lact[40*i +: 40] <= l_sh[i];
                lact[40*15 +: 40] <= src_rdata;
                rslot <= ~rslot;
            end
        end
        if (rst) rslot <= 1'b0;
    end

    // ---- the array: 12 row pairs on dual-output RAM32M (cpsnn_gate_pair) ---------------
    // Rows 2p and 2p+1 read the same 128 levels and run the same s(t), so one LUT holds both rows' truth tables
    // for a lane, in two slots (running / next tile).  Gate word t, arriving at clock t, is written into slot
    // ~rslot of row pairs 3(t & 3) .. 3(t & 3) + 2 at entry t >> 2; the slots swap with the levels at t = 15.
    // s(t) and the 128 B2S comparators are replicated per pair, so no net spans the whole array (the 100 MHz
    // critical path was one state register -> 2,048 comparators).  Every copy runs the identical sequence from the
    // same reset, so every bit is unchanged; dont_touch keeps the copies apart, keep holds each comparator output.
    wire [7:0]   rowcount [0:23];
    genvar gi, gj;
    generate
        for (gi = 0; gi < 12; gi = gi + 1) begin : pair
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(state != S_RUN), .en(state == S_RUN),
                                                         .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [127:0] xb;
            for (gj = 0; gj < 128; gj = gj + 1) begin : b2s
                assign xb[gj] = seq_state < lact[5*gj +: 5];
            end
            wire we = fetching && t[1:0] == gi / 3;
            cpsnn_gate_pair #(.Q(128), .W(8), .SEG(64)) u_pair (
                .clk(clk), .we({43{we}}), .wj(t[3:2]), .wslot(~rslot),
                .wd0(g_rdata[256*(gi%3) +: 128]), .wd1(g_rdata[256*(gi%3) + 128 +: 128]),
                .rslot(rslot), .x(xb), .r_seg({2{r_bit}}), .count0(rowcount[2*gi]), .count1(rowcount[2*gi + 1]));
        end
    endgenerate

    // ---- accumulate over the ib blocks, 4 clocks behind ------------------------------
    reg [3:0] v_pipe, f_pipe, l_pipe;
    wire run = state == S_RUN;
    reg [13:0] acc [0:23];
    reg [13:0] tile_count [0:23];
    reg        thr_start;
    always @(posedge clk) begin
        v_pipe <= {v_pipe[2:0], run};
        f_pipe <= {f_pipe[2:0], run && t == 4'd0 && ib == 3'd0};
        l_pipe <= {l_pipe[2:0], run && t == 4'd15 && last_ib};
        thr_start <= v_pipe[3] && l_pipe[3];
        for (i = 0; i < 24; i = i + 1) begin
            if (v_pipe[3]) acc[i] <= (f_pipe[3] ? 14'd0 : acc[i]) + rowcount[i];
            if (v_pipe[3] && l_pipe[3]) tile_count[i] <= acc[i] + rowcount[i];
        end
        if (rst) begin v_pipe <= 4'd0; f_pipe <= 4'd0; l_pipe <= 4'd0; thr_start <= 1'b0; end
    end

    // ---- threshold neurons (C5, F6) -----------------------------------------------------
    reg        thr_act, thr_beat;
    reg [3:0]  thr_k, thr_nb, thr_nb_c, thr_nb_d;
    wire [4:0] lv [0:23];
    wire       lv_done [0:23];
    // beat 0 is issued on the start clock, so the 16th lands with the next start
    always @(*) thr_raddr = thr_start ? {tbase + prev_nb, 4'd0} : {tbase + thr_nb, thr_k};
    always @(posedge clk) begin
        thr_beat <= (thr_start && !is_out) || thr_act;
        thr_nb_c <= thr_nb; thr_nb_d <= thr_nb_c;     // done arrives two clocks after the next start
        if (thr_act) begin
            thr_k <= thr_k + 4'd1;
            if (thr_k == 4'd15) thr_act <= 1'b0;
        end
        if (thr_start && !is_out) begin thr_k <= 4'd1; thr_act <= 1'b1; thr_nb <= prev_nb; end
        if (rst) begin thr_act <= 1'b0; thr_beat <= 1'b0; end
    end
    generate
        for (gi = 0; gi < 24; gi = gi + 1) begin : neuron
            cpsnn_threshold_serial #(.W(14)) u_n (
                .clk(clk), .rst(rst), .start(thr_start && !is_out), .count(tile_count[gi]),
                .beat(thr_beat), .thr(thr_rdata[15*gi +: 14]), .dir_down(thr_rdata[15*gi + 14]),
                .level_out(lv[gi]), .done(lv_done[gi]));
        end
    endgenerate

    // ---- level writer: a block's 24 levels as three 8-level words ----------------------
    reg [4:0] wr_lv [0:23];
    reg       wr_act;
    reg [1:0] wr_m;
    reg [3:0] wr_nb;
    always @(posedge clk) begin
        dst_we <= 1'b0;
        if (wr_act) begin
            dst_we <= 1'b1; dst_widx <= wr_nb * 4'd3 + wr_m;
            for (i = 0; i < 8; i = i + 1) dst_word[5*i +: 5] <= wr_lv[8*wr_m + i];
            wr_m <= wr_m + 2'd1;
            if (wr_m == 2'd2) wr_act <= 1'b0;
        end
        // a block may finish on the writer's last clock: the new start must win
        if (lv_done[0]) begin
            for (i = 0; i < 24; i = i + 1) wr_lv[i] <= lv[i];
            wr_nb <= thr_nb_d; wr_m <= 2'd0; wr_act <= 1'b1;
        end
        if (rst) begin wr_act <= 1'b0; dst_we <= 1'b0; end
    end

    // ---- readout (OUT): argmax over the 10 counts, lowest index on ties ------------------
    reg        am_act;
    reg [3:0]  am_i;
    reg [13:0] am_best;
    always @(posedge clk) begin
        res_valid <= 1'b0;
        if (thr_start && is_out) begin
            am_act <= 1'b1; am_i <= 4'd1; am_best <= tile_count[0]; res_pred <= 4'd0;
            for (i = 0; i < 10; i = i + 1) res_counts[14*i +: 14] <= tile_count[i];
        end
        if (am_act) begin
            if (tile_count[am_i] > am_best) begin am_best <= tile_count[am_i]; res_pred <= am_i; end
            am_i <= am_i + 4'd1;
            if (am_i == 4'd9) begin am_act <= 1'b0; res_valid <= 1'b1; end
        end
        if (rst) begin am_act <= 1'b0; res_valid <= 1'b0; end
    end

    // ---- sequencing ---------------------------------------------------------------------
    reg [6:0] drain;
    always @(posedge clk) begin
        in_release <= 1'b0;
        if (rst) begin
            state <= S_IDLE; in_sel <= 1'b0; layer <= 2'd0; t <= 4'd0;
        end else case (state)
            S_IDLE: if (in_full[in_sel] && res_ready) begin
                layer <= 2'd0; state <= S_SETUP;
            end
            S_SETUP: begin                                    // enter the dummy tile at t = 15
                nb <= 4'd0; ib <= 3'd0; f_nb <= 4'hF; f_ib <= n_ib - 3'd1;
                t <= 4'd15; drain <= 7'd0; state <= S_PRE;
            end
            S_PRE: begin
                t <= t + 4'd1;
                if (t == 4'd15) begin f_nb <= nf_nb; f_ib <= nf_ib; end
                drain <= drain + 7'd1;
                if (drain == 7'd16) state <= S_RUN;          // t wraps to 0 with the swap
            end
            S_RUN: begin
                t <= t + 4'd1;
                if (t == 4'd15) begin
                    f_nb <= nf_nb; f_ib <= nf_ib;
                    prev_nb <= nb;
                    if (last_tile) begin drain <= 7'd0; state <= S_DRAIN; end
                    else begin nb <= nnb; ib <= nib; end
                end
            end
            // the last thresholds (4 + 16 clocks) and the level writer (3), or the argmax, finish within 44
            S_DRAIN: begin
                drain <= drain + 7'd1;
                if (drain == 7'd44) begin
                    if (is_out) begin
                        in_release <= 1'b1; state <= S_FLIP;
                    end else begin
                        layer <= layer + 2'd1; state <= S_SETUP;
                    end
                end
            end
            S_FLIP: begin in_sel <= ~in_sel; state <= S_IDLE; end
            default: state <= S_IDLE;
        endcase
    end
endmodule
