// C1: gate convolution 1 -> 6 channels, 5x5, padding 2, then threshold neurons
// and 2x2 max-pooling (on levels, which equals the 4-input OR on bits).
//
// One tile = a 4x6 block of output positions (rows 4by .. 4by+3, columns
// 6bx .. 6bx+5) x 6 channels: 144 rows of 25 lanes (3,600 lanes), 16 clocks,
// 7 x 5 = 35 tiles per image.  The last block column covers output columns
// 24..29: columns 28 and 29 do not exist, read zero padding and only feed
// pooled column 14, which the pool1 write drops.  The 8x10 level window of the
// next tile is read from the image buffer (8 row reads) during the current
// tile.  The 150 gate numbers never change during inference and live in
// dual-output LUTRAM (cpsnn_gate_pair): channels 2p and 2p+1 of a position read
// the same X and R, so one LUT holds both channels' truth tables for a lane.  A
// tile pools to 2x3 outputs per channel, written as 12 triples of columns.
//
// Model port (word addresses): gates at {p[1:0], j[1:0], c} (c = 0, 1; 24 of 32
// words): bit 2i + s = bit 3 - j of the gate of channel 2p + s, lane 15c + i
// (lane = ky*5 + kx < 25); 128 + ch*16 + k thresholds ({dir at bit 15, T[8:0]}).
module cpsnn_c1_engine (
    input  wire         clk,
    input  wire         rst,
    input  wire         model_we,
    input  wire [7:0]   model_addr,
    input  wire [31:0]  model_data,
    // image buffers: 28 rows x 28 lanes x 5-bit levels, unpadded
    input  wire [1:0]   in_full,
    output reg          in_sel,
    output wire [4:0]   img_raddr,
    input  wire [139:0] img_rdata,     // one clock after img_raddr
    output reg          in_release,
    // pool1 buffers: 6 channels x 14 rows x 14 cols; a write is columns 3*out_colt .. 3*out_colt + 2 of a row
    input  wire [1:0]   out_free,
    output reg          out_sel,
    output reg          out_we,
    output reg  [2:0]   out_ch,
    output reg  [3:0]   out_row,
    output reg  [2:0]   out_colt,
    output reg  [4:0]   out_level0,
    output reg  [4:0]   out_level1,
    output reg  [4:0]   out_level2,
    output reg          out_commit,
    output wire         busy
);
    localparam S_IDLE = 3'd0, S_PRE = 3'd1, S_RUN = 3'd2, S_DRAIN = 3'd3, S_FLIP = 3'd4;
    reg [2:0] state;
    assign busy = state != S_IDLE;

    // ---- model: the gates live in the array's LUTRAM (below), the thresholds here ----
    reg  [3:0]  thr_k;
    reg         thr_start;
    wire [3:0]  thr_raddr = thr_start ? 4'd0 : thr_k;   // beat 0 is issued on the start clock
    wire [59:0] thr_rdata;
    cpsnn_lane_mem #(.WORDS(16), .LANES(6), .LANE_BITS(10)) u_thr (
        .clk(clk), .we(model_we && model_addr[7]), .waddr(model_addr[3:0]),
        .wlane(6'b000001 << model_addr[6:4]),
        .wdata({6{model_data[15], model_data[8:0]}}),
        .raddr(thr_raddr), .rdata(thr_rdata));

    // ---- tile coordinates: 4x6 blocks, block row by 0..6 and column bx 0..4 -------
    reg [2:0] by, bx, prev_by, prev_bx, pf_by, pf_bx, thr_by, thr_bx, thr_by_c, thr_bx_c, thr_by_d, thr_bx_d, wr_by, wr_bx;
    reg [5:0] tile;                                   // 0..34
    wire [2:0] nby = (bx == 3'd4) ? by + 3'd1 : by;
    wire [2:0] nbx = (bx == 3'd4) ? 3'd0 : bx + 3'd1;
    wire [2:0] npf_by = (pf_bx == 3'd4) ? pf_by + 3'd1 : pf_by;
    wire [2:0] npf_bx = (pf_bx == 3'd4) ? 3'd0 : pf_bx + 3'd1;

    // ---- window prefetch: 8 padded rows x 10 padded columns ----------------
    reg        pf_start, pf_act, pf_d_valid, pf_d_rowok;
    reg [2:0]  pf_i, pf_d_i;
    wire [4:0] pf_prow = {pf_by, 2'b00} + pf_i;             // padded row 0..31
    wire       pf_rowok = (pf_prow >= 5'd2) && (pf_prow <= 5'd29);
    assign img_raddr = pf_prow - 5'd2;
    reg  [49:0]  shadow [0:7];
    reg  [399:0] win;                                       // level (row i, col c) at 5*(10i+c)

    function [49:0] window10;                               // 10 padded columns from 6*bx
        input [139:0] row; input [2:0] bxs;
        reg [179:0] p;
        begin
            p = {30'd0, row, 10'd0};                        // padded columns 0..35, 28 image columns at 2..29
            p = p >> (30 * bxs);
            window10 = p[49:0];
        end
    endfunction

    always @(posedge clk) begin
        pf_d_valid <= pf_act; pf_d_i <= pf_i; pf_d_rowok <= pf_rowok;
        if (pf_act) begin
            pf_i <= pf_i + 3'd1;
            if (pf_i == 3'd7) pf_act <= 1'b0;
        end
        if (pf_start) begin pf_i <= 3'd0; pf_act <= 1'b1; end
        if (pf_d_valid) shadow[pf_d_i] <= pf_d_rowok ? window10(img_rdata, pf_bx) : 50'd0;
        if (rst) begin pf_act <= 1'b0; pf_d_valid <= 1'b0; end
    end

    // ---- the array: per output row of the block one s(t), 50 B2S comparators and a load-port copy ----
    reg [3:0] t;
    wire [4:0]  rowcount [0:143];
    genvar gq, gp, gc, gn, gi, gm;
    generate
        for (gq = 0; gq < 4; gq = gq + 1) begin : prow
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(state != S_RUN), .en(state == S_RUN),
                                                         .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [49:0] xb;                // window rows gq .. gq+4: bit 10r + c
            for (gi = 0; gi < 50; gi = gi + 1) begin : b2s
                assign xb[gi] = seq_state < win[5*(10*gq + gi) +: 5];
            end
            // A load word carries 15 lanes of a channel pair: chunk c = 0 is RAM32Ms 0..4, c = 1 is 5..8.
            (* keep = "true" *) reg        lw;
            (* keep = "true" *) reg [4:0]  la;
            (* keep = "true" *) reg [29:0] ld;
            always @(posedge clk) begin
                lw <= model_we && !model_addr[7]; la <= model_addr[4:0]; ld <= model_data[29:0];
            end
            wire [24:0] wd0, wd1;
            for (gn = 0; gn < 25; gn = gn + 1) begin : wdat
                assign wd0[gn] = ld[2*(gn%15)];
                assign wd1[gn] = ld[2*(gn%15) + 1];
            end
            for (gp = 0; gp < 6; gp = gp + 1) begin : pos
                wire [24:0] xl;
                for (gn = 0; gn < 25; gn = gn + 1) begin : lane
                    assign xl[gn] = xb[(gn/5)*10 + gp + (gn%5)];
                end
                for (gc = 0; gc < 3; gc = gc + 1) begin : pair
                    wire [8:0] we;
                    for (gm = 0; gm < 9; gm = gm + 1) begin : wen
                        assign we[gm] = lw && la[4:3] == gc && la[0] == (gm >= 5);
                    end
                    cpsnn_gate_pair #(.Q(25), .W(5), .SEG(25)) u_pair (
                        .clk(clk), .we(we), .wj(la[2:1]), .wslot(1'b0), .wd0(wd0), .wd1(wd1),
                        .rslot(1'b0), .x(xl), .r_seg(r_bit),
                        .count0(rowcount[(gq*6 + gp)*6 + 2*gc]), .count1(rowcount[(gq*6 + gp)*6 + 2*gc + 1]));
                end
            end
        end
    endgenerate

    // ---- accumulate, 4 clocks behind the array ------------------------------
    reg [3:0] v_pipe, f_pipe, l_pipe;
    wire run = state == S_RUN;
    reg [8:0] acc [0:143];
    reg [8:0] tile_count [0:143];
    integer i;
    always @(posedge clk) begin
        v_pipe <= {v_pipe[2:0], run};
        f_pipe <= {f_pipe[2:0], run && t == 4'd0};
        l_pipe <= {l_pipe[2:0], run && t == 4'd15};
        thr_start <= v_pipe[3] && l_pipe[3];
        for (i = 0; i < 144; i = i + 1) begin
            if (v_pipe[3]) acc[i] <= (f_pipe[3] ? 9'd0 : acc[i]) + rowcount[i];
            if (v_pipe[3] && l_pipe[3]) tile_count[i] <= acc[i] + rowcount[i];
        end
        if (rst) begin v_pipe <= 4'd0; f_pipe <= 4'd0; l_pipe <= 4'd0; thr_start <= 1'b0; end
    end

    // ---- threshold neurons, 16 beats; channel c's table shared by the 24 positions ----
    reg        thr_act, thr_beat;
    wire [4:0] lv [0:143];
    wire       lv_done [0:143];
    always @(posedge clk) begin
        thr_beat <= thr_start || thr_act;
        thr_by_c <= thr_by; thr_bx_c <= thr_bx;       // done arrives two clocks after the next start
        thr_by_d <= thr_by_c; thr_bx_d <= thr_bx_c;
        if (thr_act) begin
            thr_k <= thr_k + 4'd1;
            if (thr_k == 4'd15) thr_act <= 1'b0;
        end
        if (thr_start) begin thr_k <= 4'd1; thr_act <= 1'b1; thr_by <= prev_by; thr_bx <= prev_bx; end
        if (rst) begin thr_act <= 1'b0; thr_beat <= 1'b0; end
    end
    generate
        for (gi = 0; gi < 144; gi = gi + 1) begin : neuron
            cpsnn_threshold_serial #(.W(9)) u_n (
                .clk(clk), .rst(rst), .start(thr_start), .count(tile_count[gi]),
                .beat(thr_beat), .thr(thr_rdata[10*(gi%6) +: 9]), .dir_down(thr_rdata[10*(gi%6) + 9]),
                .level_out(lv[gi]), .done(lv_done[gi]));
        end
    endgenerate

    // ---- 2x2 pooling and the pool1 writer: 12 writes of three columns -----------
    // lv index (py*6 + px)*6 + c; pooled output (qy, qx) = max over (2qy + dy, 2qx + dx)
    function [4:0] max4;
        input [4:0] a, b, c, d;
        reg [4:0] m1, m2;
        begin
            m1 = (a > b) ? a : b; m2 = (c > d) ? c : d;
            max4 = (m1 > m2) ? m1 : m2;
        end
    endfunction
    reg [4:0] wr_lv [0:35];                           // index (c*2 + qy)*3 + qx
    reg       wr_act;
    reg [3:0] wr_i;                                   // c*2 + qy
    integer cq, qy, qx;
    always @(posedge clk) begin
        out_we <= 1'b0;
        if (wr_act) begin
            out_we <= 1'b1; out_ch <= wr_i[3:1]; out_row <= {wr_by, 1'b0} + wr_i[0]; out_colt <= wr_bx;
            out_level0 <= wr_lv[3*wr_i]; out_level1 <= wr_lv[3*wr_i + 1]; out_level2 <= wr_lv[3*wr_i + 2];
            wr_i <= wr_i + 4'd1;
            if (wr_i == 4'd11) wr_act <= 1'b0;
        end
        // a block may finish on the writer's last clock: the new start must win
        if (lv_done[0]) begin
            for (cq = 0; cq < 6; cq = cq + 1)
                for (qy = 0; qy < 2; qy = qy + 1)
                    for (qx = 0; qx < 3; qx = qx + 1)
                        wr_lv[(cq*2 + qy)*3 + qx] <= max4(lv[((2*qy)*6 + 2*qx)*6 + cq], lv[((2*qy)*6 + 2*qx + 1)*6 + cq],
                                                          lv[((2*qy + 1)*6 + 2*qx)*6 + cq], lv[((2*qy + 1)*6 + 2*qx + 1)*6 + cq]);
            wr_by <= thr_by_d; wr_bx <= thr_bx_d; wr_i <= 4'd0; wr_act <= 1'b1;
        end
        if (rst) begin wr_act <= 1'b0; out_we <= 1'b0; end
    end

    // ---- sequencing ------------------------------------------------------------
    reg [5:0] drain;
    always @(posedge clk) begin
        in_release <= 1'b0; out_commit <= 1'b0; pf_start <= 1'b0;
        if (rst) begin
            state <= S_IDLE; in_sel <= 1'b0; out_sel <= 1'b0; t <= 4'd0;
        end else case (state)
            S_IDLE: if (in_full[in_sel] && out_free[out_sel]) begin
                by <= 3'd0; bx <= 3'd0; tile <= 6'd0;
                pf_by <= 3'd0; pf_bx <= 3'd0; pf_start <= 1'b1;
                drain <= 6'd0; state <= S_PRE;
            end
            S_PRE: begin                                  // window of tile 0: 8 reads + 2 clocks of latency
                drain <= drain + 6'd1;
                if (drain == 6'd12) begin
                    win <= {shadow[7], shadow[6], shadow[5], shadow[4], shadow[3], shadow[2], shadow[1], shadow[0]};
                    pf_by <= npf_by; pf_bx <= npf_bx; pf_start <= 1'b1;
                    t <= 4'd0; state <= S_RUN;
                end
            end
            S_RUN: begin
                t <= t + 4'd1;
                if (t == 4'd15) begin
                    prev_by <= by; prev_bx <= bx;
                    if (tile == 6'd34) begin
                        drain <= 6'd0; state <= S_DRAIN;
                    end else begin
                        by <= nby; bx <= nbx; tile <= tile + 6'd1;
                        win <= {shadow[7], shadow[6], shadow[5], shadow[4], shadow[3], shadow[2], shadow[1], shadow[0]};
                        if (tile != 6'd33) begin
                            pf_by <= npf_by; pf_bx <= npf_bx; pf_start <= 1'b1;
                        end
                    end
                end
            end
            // last thresholds (4 + 16 clocks) and the writer (12) are done within 40 clocks
            S_DRAIN: begin
                drain <= drain + 6'd1;
                if (drain == 6'd40) begin
                    out_commit <= 1'b1; in_release <= 1'b1; state <= S_FLIP;
                end
            end
            // the flags are cleared/set with the selects still naming the halves just finished
            S_FLIP: begin in_sel <= ~in_sel; out_sel <= ~out_sel; state <= S_IDLE; end
            default: state <= S_IDLE;
        endcase
    end
endmodule
