// C3: gate convolution 6 -> 16 channels, 5x5, no padding, threshold neurons,
// 2x2 max-pooling on levels.
//
// One tile = three adjacent output positions of one output row (row y, columns
// 3m .. 3m+2) x all 16 channels: 3 x 16 rows of 150 lanes (7,200 lanes), 16
// clocks; 10 rows x 4 tiles = 40 tiles per image.  The last tile of a row has
// columns 9, 10, 11: 10 and 11 do not exist, read zero padding and are ignored.
// The three positions share one 6 x 5 x 7 window (pool1 rows y .. y+4, columns
// 3m .. 3m+6), read from the pool1 buffer (5 row reads, all 6 channels at
// once) during the previous tile.  The 2,400 gate numbers are loaded once into
// dual-output LUTRAM (cpsnn_gate_pair): per position, channels 2p and 2p+1
// share X and R; each position keeps its own copy.
//
// Pooling: a running maximum per pooled column and channel over the current
// output row pair.  Tile m touches pooled columns pA = 0, 1, 3, 4 (m = 0..3)
// and pA + 1: for even m slots 0, 1 are both columns of pA and slot 2 opens
// pA + 1; for odd m slot 0 closes pA and slots 1, 2 are both columns of pA + 1
// (m = 3 has no pA + 1).  An even row starts a maximum on a pooled column's
// first column; an odd row completes it on its second.  Complete pooled outputs
// go into a small queue that the writer drains one level per clock.
//
// The next image starts as soon as the last tile's counts are latched: queue
// entries carry the X half they belong to, the commit follows the image's last
// write, and a half is not restarted while an image is still queued for it.
//
// Model port (word addresses): gates at {p[2:0], j[1:0], c[3:0]}, c = 0..9 (320
// of 512 words): bit 2i + s = bit 3 - j of the gate of channel 2p + s, lane
// 15c + i (lane = cin*25 + ky*5 + kx); 512 + ch*16 + k thresholds ({dir at
// bit 15, T[11:0]}).
module cpsnn_c3_engine (
    input  wire         clk,
    input  wire         rst,
    input  wire         model_we,
    input  wire [9:0]   model_addr,
    input  wire [31:0]  model_data,
    // pool1 buffers: 6 channels x 14 rows x 14 lanes x 5 bits, read as one row of all channels
    input  wire [1:0]   in_full,
    output reg          in_sel,
    output wire [3:0]   p1_raddr,
    input  wire [419:0] p1_rdata,      // channel c at 70*c, column x at 5*x; one clock after p1_raddr
    output reg          in_release,
    // pool2 buffers: 400 levels, index c*25 + py*5 + px
    input  wire [1:0]   out_free,
    output reg          out_sel,       // the half the writer writes and commits
    output reg          out_we,
    output reg  [8:0]   out_idx,
    output reg  [4:0]   out_level,
    output reg          out_commit,
    output wire         busy
);
    localparam S_IDLE = 3'd0, S_PRE = 3'd1, S_RUN = 3'd2, S_TAIL = 3'd3, S_FLIP = 3'd4;
    reg [2:0] state;

    // ---- model: the gates live in the array's LUTRAM (below), the thresholds here ----
    reg  [3:0]   thr_k;
    reg          thr_start;
    wire [3:0]   thr_raddr = thr_start ? 4'd0 : thr_k;  // beat 0 is issued on the start clock
    wire [207:0] thr_rdata;
    cpsnn_lane_mem #(.WORDS(16), .LANES(16), .LANE_BITS(13)) u_thr (
        .clk(clk), .we(model_we && model_addr[9]), .waddr(model_addr[3:0]),
        .wlane(16'b1 << model_addr[7:4]),
        .wdata({16{model_data[15], model_data[11:0]}}),
        .raddr(thr_raddr), .rdata(thr_rdata));

    // ---- tile coordinates: output row y 0..9, tile m 0..3 of the row; X half of the image ----
    reg [3:0] y, pf_y, prev_y, thr_y, thr_y_c, thr_y_d;
    reg [1:0] m, pf_m, prev_m, thr_m, thr_m_c, thr_m_d;
    reg       half, prev_half, thr_half, thr_half_c, thr_half_d;
    reg [5:0] tile;                                   // 0..39
    wire [3:0] ny     = (m == 2'd3) ? y + 4'd1 : y;
    wire [3:0] npf_y  = (pf_m == 2'd3) ? pf_y + 4'd1 : pf_y;

    // ---- window prefetch: 5 rows, 6 channels x 7 columns each ---------------
    reg        pf_start, pf_act, pf_d_valid;
    reg [2:0]  pf_i, pf_d_i;
    assign p1_raddr = pf_y + pf_i;                          // output row y = first input row
    reg  [1049:0] shadow, win;                              // level (c, ky, kx'), kx' 0..6, at 5*(c*35 + ky*7 + kx')
    function [34:0] cols7;                                  // columns 3m .. 3m+6 of one channel row, 0 past 13
        input [69:0] row; input [1:0] ms;
        reg [79:0] p;
        begin
            p = {10'd0, row};
            p = p >> (15 * ms);
            cols7 = p[34:0];
        end
    endfunction
    integer c;
    always @(posedge clk) begin
        pf_d_valid <= pf_act; pf_d_i <= pf_i;
        if (pf_act) begin
            pf_i <= pf_i + 3'd1;
            if (pf_i == 3'd4) pf_act <= 1'b0;
        end
        if (pf_start) begin pf_i <= 3'd0; pf_act <= 1'b1; end
        if (pf_d_valid)
            for (c = 0; c < 6; c = c + 1)
                shadow[(c*35 + pf_d_i*7)*5 +: 35] <= cols7(p1_rdata[70*c +: 70], pf_m);
        if (rst) begin pf_act <= 1'b0; pf_d_valid <= 1'b0; end
    end

    // ---- the array: positions 3m, 3m+1, 3m+2, one s(t) copy each ----
    reg [3:0] t;
    wire [7:0] rowcount [0:47];
    genvar gp, gi, gc, gk, gx;
    generate
        for (gp = 0; gp < 3; gp = gp + 1) begin : pos
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(state != S_RUN), .en(state == S_RUN),
                                                         .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [149:0] xb;
            for (gc = 0; gc < 6; gc = gc + 1) begin : chn
                for (gk = 0; gk < 5; gk = gk + 1) begin : ky
                    for (gx = 0; gx < 5; gx = gx + 1) begin : kx
                        assign xb[gc*25 + gk*5 + gx] = seq_state < win[5*(gc*35 + gk*7 + gx + gp) +: 5];
                    end
                end
            end
            // Channel pairs.  Each keeps its own copy of the load port, so no net fans out to all 1,200 RAM32Ms
            // (the write address was the evaluation's critical path).  A load word carries 15 lanes of a channel
            // pair: it goes to every 15-lane chunk and only its five RAM32Ms are enabled.
            for (gi = 0; gi < 8; gi = gi + 1) begin : pair
                (* keep = "true" *) reg        lw;
                (* keep = "true" *) reg [8:0]  la;
                (* keep = "true" *) reg [29:0] ld;
                always @(posedge clk) begin
                    lw <= model_we && !model_addr[9]; la <= model_addr[8:0]; ld <= model_data[29:0];
                end
                wire [49:0]  we;
                wire [149:0] wd0, wd1;
                for (gx = 0; gx < 50; gx = gx + 1) begin : wen
                    assign we[gx] = lw && la[8:6] == gi && la[3:0] == gx / 5;
                end
                for (gk = 0; gk < 150; gk = gk + 1) begin : wdat
                    assign wd0[gk] = ld[2*(gk%15)];
                    assign wd1[gk] = ld[2*(gk%15) + 1];
                end
                cpsnn_gate_pair #(.Q(150), .W(8), .SEG(50)) u_pair (
                    .clk(clk), .we(we), .wj(la[5:4]), .wslot(1'b0), .wd0(wd0), .wd1(wd1),
                    .rslot(1'b0), .x(xb), .r_seg({3{r_bit}}),
                    .count0(rowcount[16*gp + 2*gi]), .count1(rowcount[16*gp + 2*gi + 1]));
            end
        end
    endgenerate

    // ---- accumulate, 4 clocks behind the array ------------------------------
    reg [3:0] v_pipe, f_pipe, l_pipe;
    wire run = state == S_RUN;
    reg [11:0] acc [0:47];
    reg [11:0] tile_count [0:47];
    integer i;
    always @(posedge clk) begin
        v_pipe <= {v_pipe[2:0], run};
        f_pipe <= {f_pipe[2:0], run && t == 4'd0};
        l_pipe <= {l_pipe[2:0], run && t == 4'd15};
        thr_start <= v_pipe[3] && l_pipe[3];
        for (i = 0; i < 48; i = i + 1) begin
            if (v_pipe[3]) acc[i] <= (f_pipe[3] ? 12'd0 : acc[i]) + rowcount[i];
            if (v_pipe[3] && l_pipe[3]) tile_count[i] <= acc[i] + rowcount[i];
        end
        if (rst) begin v_pipe <= 4'd0; f_pipe <= 4'd0; l_pipe <= 4'd0; thr_start <= 1'b0; end
    end

    // ---- threshold neurons: 48, channel j's table shared by the three positions -------
    reg        thr_act, thr_beat;
    wire [4:0] lv [0:47];
    wire       lv_done [0:47];
    always @(posedge clk) begin
        thr_beat <= thr_start || thr_act;
        thr_y_c <= thr_y; thr_m_c <= thr_m; thr_half_c <= thr_half;   // done arrives two clocks after the next start
        thr_y_d <= thr_y_c; thr_m_d <= thr_m_c; thr_half_d <= thr_half_c;
        if (thr_act) begin
            thr_k <= thr_k + 4'd1;
            if (thr_k == 4'd15) thr_act <= 1'b0;
        end
        if (thr_start) begin
            thr_k <= 4'd1; thr_act <= 1'b1;
            thr_y <= prev_y; thr_m <= prev_m; thr_half <= prev_half;
        end
        if (rst) begin thr_act <= 1'b0; thr_beat <= 1'b0; end
    end
    generate
        for (gi = 0; gi < 48; gi = gi + 1) begin : neuron
            cpsnn_threshold_serial #(.W(12)) u_n (
                .clk(clk), .rst(rst), .start(thr_start), .count(tile_count[gi]),
                .beat(thr_beat), .thr(thr_rdata[13*(gi%16) +: 12]), .dir_down(thr_rdata[13*(gi%16) + 12]),
                .level_out(lv[gi]), .done(lv_done[gi]));
        end
    endgenerate

    // ---- running 2x2 maximum over the row pair ------------------------------------------
    // Two stages.  On done the tile's 48 levels and the two running maxima it touches are registered (the pooled
    // column comes from the tile number; the dynamic read of pm set the clock); one clock later the new maxima are
    // formed from registers only, written back and queued.  Tiles finish 16 clocks apart, so a write-back never
    // meets the next tile's read.
    function [4:0] max2;
        input [4:0] a, b;
        max2 = (a > b) ? a : b;
    endfunction
    reg  [4:0]   pm [0:79];                           // pooled column p, channel ch at p*16 + ch
    wire [2:0]   pA_t = (thr_m_d == 2'd0) ? 3'd0 : (thr_m_d == 2'd1) ? 3'd1 : (thr_m_d == 2'd2) ? 3'd3 : 3'd4;
    wire [2:0]   pB_t = (thr_m_d == 2'd3) ? 3'd4 : pA_t + 3'd1;   // m = 3 has no pA + 1: clamped, never used
    reg          p_valid, p_half;
    reg  [3:0]   p_y;
    reg  [1:0]   p_m;
    reg  [239:0] lq;                                  // slot s, channel ch at 5*(16s + ch)
    reg  [79:0]  pma, pmb;                            // pm of pA and pA + 1, channel ch at 5ch
    integer cv, ch;
    always @(posedge clk) begin
        p_valid <= lv_done[0];
        if (lv_done[0]) begin
            p_y <= thr_y_d; p_m <= thr_m_d; p_half <= thr_half_d;
            for (cv = 0; cv < 48; cv = cv + 1) lq[5*cv +: 5] <= lv[cv];
            for (cv = 0; cv < 16; cv = cv + 1) begin
                pma[5*cv +: 5] <= pm[pA_t*16 + cv];
                pmb[5*cv +: 5] <= pm[pB_t*16 + cv];
            end
        end
        if (rst) p_valid <= 1'b0;
    end
    wire [2:0]  pA = (p_m == 2'd0) ? 3'd0 : (p_m == 2'd1) ? 3'd1 : (p_m == 2'd2) ? 3'd3 : 3'd4;
    wire        odd_row = p_y[0];
    wire        m_odd   = p_m[0];
    wire        has_b   = p_m != 2'd3;
    wire        emit_a  = odd_row;                    // pA gets its second column in every tile
    wire        emit_b  = odd_row && m_odd && has_b;  // pA + 1 gets both columns only for m = 1
    reg  [79:0] va, vb;                               // the new maxima of pA and pA + 1, level ch at 5ch
    integer cw;
    always @(*) begin
        for (cw = 0; cw < 16; cw = cw + 1) begin
            if (!m_odd) begin                         // slots 0, 1 -> pA (both columns), slot 2 -> pA + 1 (first)
                va[5*cw +: 5] = odd_row ? max2(max2(lq[5*cw +: 5], lq[5*(16 + cw) +: 5]), pma[5*cw +: 5])
                                        : max2(lq[5*cw +: 5], lq[5*(16 + cw) +: 5]);
                vb[5*cw +: 5] = odd_row ? max2(lq[5*(32 + cw) +: 5], pmb[5*cw +: 5]) : lq[5*(32 + cw) +: 5];
            end else begin                            // slot 0 -> pA (second), slots 1, 2 -> pA + 1 (both)
                va[5*cw +: 5] = max2(lq[5*cw +: 5], pma[5*cw +: 5]);
                vb[5*cw +: 5] = odd_row ? max2(max2(lq[5*(16 + cw) +: 5], lq[5*(32 + cw) +: 5]), pmb[5*cw +: 5])
                                        : max2(lq[5*(16 + cw) +: 5], lq[5*(32 + cw) +: 5]);
            end
        end
    end

    // ---- queue of complete pooled outputs and the pool2 writer ----------------------------
    reg [79:0] q_lv   [0:3];
    reg [4:0]  q_base [0:3];                          // py*5 + px
    reg [3:0]  q_half, q_last;
    reg [1:0]  q_wp, q_rp;
    reg [2:0]  q_n;
    reg        wr_act, cm_pend, wr_last, img_start;
    reg [3:0]  wr_ch;
    reg [4:0]  wr_base;
    reg [79:0] wr_lvs;
    reg [1:0]  pend;                                  // an image is being computed or queued for this half
    reg [1:0]  wp;
    reg [2:0]  n;
    always @(posedge clk) begin
        out_we <= 1'b0; out_commit <= 1'b0;
        wp = q_wp; n = q_n;
        if (p_valid) begin
            for (ch = 0; ch < 16; ch = ch + 1) begin
                pm[pA*16 + ch] <= va[5*ch +: 5];
                if (has_b) pm[(pA + 3'd1)*16 + ch] <= vb[5*ch +: 5];
            end
            if (emit_a) begin
                q_lv[wp] <= va; q_base[wp] <= p_y[3:1] * 5'd5 + pA; q_half[wp] <= p_half;
                q_last[wp] <= p_y == 4'd9 && p_m == 2'd3;
                wp = wp + 2'd1; n = n + 3'd1;
            end
            if (emit_b) begin
                q_lv[wp] <= vb; q_base[wp] <= p_y[3:1] * 5'd5 + pA + 5'd1; q_half[wp] <= p_half;
                q_last[wp] <= 1'b0;
                wp = wp + 2'd1; n = n + 3'd1;
            end
        end
        // one level per clock; the commit follows the image's last write, with out_sel still naming its half
        if (wr_act) begin
            out_we <= 1'b1; out_idx <= wr_ch * 9'd25 + wr_base; out_level <= wr_lvs[5*wr_ch +: 5];
            wr_ch <= wr_ch + 4'd1;
            if (wr_ch == 4'd15) begin wr_act <= 1'b0; cm_pend <= wr_last; end
        end else if (cm_pend) begin
            out_commit <= 1'b1; cm_pend <= 1'b0; pend[out_sel] <= 1'b0;
        end else if (q_n != 3'd0) begin
            wr_act <= 1'b1; wr_ch <= 4'd0; wr_lvs <= q_lv[q_rp]; wr_base <= q_base[q_rp];
            wr_last <= q_last[q_rp]; out_sel <= q_half[q_rp]; q_rp <= q_rp + 2'd1; n = n - 3'd1;
        end
        if (img_start) pend[half] <= 1'b1;
        q_wp <= wp; q_n <= n;
        if (rst) begin
            q_wp <= 2'd0; q_rp <= 2'd0; q_n <= 3'd0; wr_act <= 1'b0; cm_pend <= 1'b0; pend <= 2'b00;
            out_we <= 1'b0; out_commit <= 1'b0; out_sel <= 1'b0;
        end
    end
    assign busy = state != S_IDLE || img_start || thr_start || thr_act || (|v_pipe) || p_valid || wr_act || cm_pend ||
                  q_n != 3'd0;

    // ---- sequencing ------------------------------------------------------------
    reg [6:0] drain;
    always @(posedge clk) begin
        in_release <= 1'b0; pf_start <= 1'b0; img_start <= 1'b0;
        if (rst) begin
            state <= S_IDLE; in_sel <= 1'b0; half <= 1'b0; t <= 4'd0;
        end else case (state)
            S_IDLE: if (in_full[in_sel] && out_free[half] && !pend[half] && !img_start) begin
                y <= 4'd0; m <= 2'd0; tile <= 6'd0;
                pf_y <= 4'd0; pf_m <= 2'd0; pf_start <= 1'b1; img_start <= 1'b1;
                drain <= 7'd0; state <= S_PRE;
            end
            S_PRE: begin
                drain <= drain + 7'd1;
                if (drain == 7'd12) begin
                    win <= shadow;
                    pf_y <= npf_y; pf_m <= pf_m + 2'd1; pf_start <= 1'b1;
                    t <= 4'd0; state <= S_RUN;
                end
            end
            S_RUN: begin
                t <= t + 4'd1;
                if (t == 4'd15) begin
                    prev_y <= y; prev_m <= m; prev_half <= half;
                    if (tile == 6'd39) begin
                        drain <= 7'd0; state <= S_TAIL;
                    end else begin
                        y <= ny; m <= m + 2'd1; tile <= tile + 6'd1;
                        win <= shadow;
                        if (tile != 6'd38) begin
                            pf_y <= npf_y; pf_m <= pf_m + 2'd1; pf_start <= 1'b1;
                        end
                    end
                end
            end
            // Every read of this image's pool1 half is done.  The last tile's counts are latched 4 clocks after its
            // end and its thresholds, pooling and writes run on while the next image starts: the next image's first
            // counts are 13 + 16 + 4 clocks away, and its pooled outputs queue behind this image's.
            S_TAIL: begin
                drain <= drain + 7'd1;
                if (drain == 7'd1) begin in_release <= 1'b1; state <= S_FLIP; end
            end
            S_FLIP: begin in_sel <= ~in_sel; half <= ~half; state <= S_IDLE; end
            default: state <= S_IDLE;
        endcase
    end
endmodule
