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
module cpsnn_vgg_engine #(
    parameter ACT_ADDR = 15,
    parameter LEAD     = 5,         // issue lead: 2 clocks of address pipeline + 2 of memory + 1 of slack
    parameter P        = 32,        // output channels per tile (rows of the array), a multiple of 16
    parameter SEG      = 64         // lanes per copy of s(t), its R bit and the B2S comparators (timing only)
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
    input  wire [P*18-1:0]     t_rdata,          // P x {dir, T[16:0]}, one clock later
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
    localparam NPAIR = P / 2;        // row pairs, one cpsnn_gate_pair each
    localparam PPG   = P / 8;        // pairs per gate word (a word carries P/4 rows)
    localparam NG    = P / 16;       // output words per position
    localparam NSEG  = 256 / SEG;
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
    reg [3:0] p_b;  reg [7:0] p_yo, p_xo;  reg [1:0] p_s;                     // coordinates of the previous tile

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
    wire [ACT_ADDR-1:0] plane = ({{(ACT_ADDR-8){1'b0}}, a_cg} << log2_hw) + ({{(ACT_ADDR-10){1'b0}}, yy[7:0]} << log2_w) + xx[7:0];
    assign act_raddr_next = a_off + plane;                                    // registered in cpsnn_vgg_act_mem
    assign g_raddr_next   = {half, a_ib[4:0], a_w};                           // registered in cpsnn_lane_mem
    reg        v_d1, v_d2, v_d3, v_d4, ok_d2, ok_d3, ok_d4;
    reg [3:0]  w_d1, w_d2, w_d3, w_d4;
    // sh_we = v_d4 ? one-hot(w_d4) : 0, decoded a clock early so each slot's enable is a register (replicated by
    // max_fanout); reset with v_d4
    (* max_fanout = 64 *) reg [15:0] sh_we;
    // the tile swap (every activation register, the gate slots) as one named net, so synthesis can replicate its driver
    (* max_fanout = 128 *) wire swap = state == S_RUN && t == 4'd15;
    reg [79:0]   l_sh [0:15];
    reg [1279:0] lact;
    // gate words: the landing word's group (one-hot, pairs PPG*k .. PPG*k + PPG-1 write), entry and slot, decoded a
    // clock early like sh_we.  Tiles alternate between the two slots of every pair's distributed RAM: rslot is the
    // running tile's, toggled by the swap; the issue stream tags each word with its own tile's slot (i_slot), because
    // word 0 of the tile after next lands on the swap edge itself and must not go into the slot about to be read.
    (* max_fanout = 32 *) reg [3:0] gw_grp;
    (* max_fanout = 64 *) reg [1:0] gw_j;
    (* max_fanout = 64 *) reg       gw_slot;
    (* max_fanout = 64 *) reg       rslot;
    reg        i_slot;
    reg        s_d1, s_d2, s_d3;
    integer i;
    always @(posedge clk) begin
        v_d1 <= i_run; v_d2 <= v_d1; v_d3 <= v_d2; v_d4 <= v_d3;
        w_d1 <= i_w; w_d2 <= w_d1; w_d3 <= w_d2; w_d4 <= w_d3;
        s_d1 <= i_slot; s_d2 <= s_d1; s_d3 <= s_d2;
        sh_we <= v_d3 ? 16'd1 << w_d3 : 16'd0;
        gw_grp <= v_d3 ? 4'd1 << w_d3[3:2] : 4'd0;
        gw_j <= w_d3[1:0];
        gw_slot <= s_d3;
        ok_d2 <= in_ok; ok_d3 <= ok_d2; ok_d4 <= ok_d3;     // in_ok is stage A's (issue + 1); data lands at issue + 4
        for (i = 0; i < 16; i = i + 1)
            if (sh_we[i]) l_sh[i] <= ok_d4 ? act_rdata : 80'd0;
        if (swap) begin
            for (i = 0; i < 16; i = i + 1) lact[80*i +: 80] <= l_sh[i];
            rslot <= ~rslot;
        end
        if (rst) begin
            v_d1 <= 1'b0; v_d2 <= 1'b0; v_d3 <= 1'b0; v_d4 <= 1'b0; sh_we <= 16'd0; gw_grp <= 4'd0; rslot <= 1'b0;
        end
    end

    // ---- the array ----------------------------------------------------------------
    // One s(t) generator with its R bit and SEG B2S comparators per SEG lanes of a row pair, so no net spans the whole
    // array: every copy runs the identical sequence from the same reset, so every bit is unchanged.  dont_touch keeps
    // synthesis from merging the copies; keep holds each comparator output as its own net.
    reg        t_valid;                                                          // first tile has entered
    wire       run = state == S_RUN && t_valid;
    wire [8:0] rowcount [0:P-1];
    genvar pi, ci, gi;
    generate
        for (pi = 0; pi < NPAIR; pi = pi + 1) begin : pair
            (* keep = "true" *) wire [255:0] xb;
            wire [NSEG-1:0] rb;
            for (ci = 0; ci < NSEG; ci = ci + 1) begin : b2s
                wire [3:0] seq_state;
                (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(!run), .en(run), .state(seq_state), .r_bit(rb[ci]));
                for (gi = 0; gi < SEG; gi = gi + 1) begin : cmp
                    assign xb[ci*SEG + gi] = seq_state < lact[5*(ci*SEG + gi) +: 5];
                end
            end
            // rows 2pi and 2pi+1 are rows s0 and s0+1 of gate words of group pi / PPG
            localparam integer S0 = 2 * (pi % PPG);
            cpsnn_gate_pair #(.Q(256), .W(9), .SEG(SEG)) u_pair (
                .clk(clk), .we(gw_grp[pi / PPG]), .wj(gw_j), .wslot(gw_slot),
                .wd0(g_rdata[256*S0 +: 256]), .wd1(g_rdata[256*(S0+1) +: 256]),
                .rslot(rslot), .x(xb), .r_seg(rb), .count0(rowcount[2*pi]), .count1(rowcount[2*pi+1]));
        end
    endgenerate

    // ---- accumulate over ib, 4 clocks behind -------------------------------------------
    reg [3:0] v_pipe, f_pipe, l_pipe;
    reg [16:0] acc [0:P-1];
    reg [16:0] tile_count [0:P-1];
    reg        thr_start;
    always @(posedge clk) begin
        v_pipe <= {v_pipe[2:0], run};
        f_pipe <= {f_pipe[2:0], run && t == 4'd0 && c_ib == 8'd0};
        l_pipe <= {l_pipe[2:0], run && t == 4'd15 && c_last_ib};
        thr_start <= v_pipe[3] && l_pipe[3];
        for (i = 0; i < P; i = i + 1) begin
            if (v_pipe[3]) acc[i] <= (f_pipe[3] ? 17'd0 : acc[i]) + rowcount[i];
            if (v_pipe[3] && l_pipe[3]) tile_count[i] <= acc[i] + rowcount[i];
        end
        if (rst) begin v_pipe <= 4'd0; f_pipe <= 4'd0; l_pipe <= 4'd0; thr_start <= 1'b0; end
    end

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
            cpsnn_threshold_serial #(.W(17)) u_n (
                .clk(clk), .rst(rst), .start(thr_start && !readout), .count(tile_count[gi]),
                .beat(thr_beat), .thr(t_rdata[18*gi +: 17]), .dir_down(t_rdata[18*gi + 17]),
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

    // ---- readout: argmax of counts 0..9, lowest index on ties ---------------------------
    reg        am_act;
    reg [3:0]  am_i;
    reg [16:0] am_best;
    always @(posedge clk) begin
        res_valid <= 1'b0;
        if (thr_start && readout) begin
            am_act <= 1'b1; am_i <= 4'd1; am_best <= tile_count[0]; res_pred <= 4'd0;
            for (i = 0; i < 10; i = i + 1) res_counts[17*i +: 17] <= tile_count[i];
        end
        if (am_act) begin
            if (tile_count[am_i] > am_best) begin am_best <= tile_count[am_i]; res_pred <= am_i; end
            am_i <= am_i + 4'd1;
            if (am_i == 4'd9) begin am_act <= 1'b0; res_valid <= 1'b1; end
        end
        if (rst) begin am_act <= 1'b0; res_valid <= 1'b0; end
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
                    i_slot <= ~rslot;                       // the preamble's swap makes it the running slot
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
                        p_b <= c_b; p_yo <= c_yo; p_xo <= c_xo; p_s <= c_s;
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
            if (i_w == 4'd15 && !i_last_tile) begin
                nb = i_b; nyo = i_yo; nxo = i_xo; ns = i_s; nib = i_ib;
                step_counters(nb, nyo, nxo, ns, nib);
                i_b <= nb; i_yo <= nyo; i_xo <= nxo; i_s <= ns; i_ib <= nib;
                i_slot <= ~i_slot;
            end
        end
    end
endmodule
