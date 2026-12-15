// Evaluation only (not part of the accelerator): LUTRAM gate stores for the LeNet v2 arrays.
//
//   lg_fc_ff    FC today: 16 rows x 128 lanes.  The next tile's 16 gate rows (512 bits each, one per clock from the
//               gate BRAM) land in 15 shadow registers and are swapped into the active registers at the tile boundary;
//               every lane is a 4:1 mux (cpsnn_gate_row).  15,872 flip-flops of gate storage.  One s(t) and 128 B2S
//               comparators per row, as in the engine.
//   lg_fc_lut   the same array on dual-output RAM32M (lg_gate_pair): rows 2p and 2p+1 share X and R, so one LUT holds
//               both rows' truth tables, for the current and the next tile (two slots).  One s(t) and 128 comparators
//               per row pair.
//   lg_c3_ff    C3 today: 2 positions x 16 channels x 150 lanes; 2,400 gate numbers in 9,600 registers shared by the
//               two positions, loaded once through a 32-bit port (nibble index ch*150 + lane).
//   lg_c3_lut   the same on RAM32M: per position, channels 2p and 2p+1 share X and R.  One slot (the gates never change
//               during inference), loaded once through a 32-bit port of truth-table bit planes; each position keeps
//               its own copy of the gates.
//
// FC schedule (both variants): a tile is 16 clocks t = 0..15 while run is high; the next tile's word k is driven on
// the clock before t = k (it is registered once, as the gate BRAM's output) and the tile becomes active on the edge
// that ends t = 15, together with the levels on l_in.
//   lg_fc_ff:  word k is row k, lane q's gate number at bits 4q .. 4q+3 (bit b is the entry for 2X + R = 3 - b).
//   lg_fc_lut: word k is truth-table entry j = k >> 2 (= 2X + R) of row pairs 2(k & 3) and 2(k & 3) + 1: bit
//              256h + 128s + q = bit 3 - j of the gate number of lane q, row 2(2(k & 3) + h) + s.  The same 8,192 bits
//              per tile in another order, so the gate BRAM and its 16 reads per tile stay as they are.
// C3 model words: lg_c3_ff word w = nibbles 8w .. 8w+7 (300 words).  lg_c3_lut address {p[2:0], j[1:0], c[3:0]},
// c = 0..9: bit 2i + s = bit 3 - j of the gate number of channel 2p + s, lane 15c + i (i = 0..14); 320 words.
// Both register the model port once, as the top does.

module lg_fc_ff (
    input  wire         clk,
    input  wire         run,
    input  wire [511:0] g_rdata,
    input  wire [639:0] l_in,
    output reg  [127:0] count_out
);
    reg [3:0]    t = 4'd15;
    reg [511:0]  gw;
    reg [639:0]  lw, lact;
    reg [511:0]  g_sh [0:14];
    reg [8191:0] gact;
    integer i;
    always @(posedge clk) begin
        gw <= g_rdata; lw <= l_in;
        if (run) begin
            t <= t + 4'd1;
            if (t != 4'd15) g_sh[t] <= gw;
            else begin
                for (i = 0; i < 15; i = i + 1) gact[512*i +: 512] <= g_sh[i];
                gact[512*15 +: 512] <= gw;
                lact <= lw;
            end
        end
    end
    wire [7:0] cnt [0:15];
    always @(posedge clk)
        for (i = 0; i < 16; i = i + 1) count_out[8*i +: 8] <= cnt[i];
    genvar gi, gj;
    generate
        for (gi = 0; gi < 16; gi = gi + 1) begin : row
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(!run), .en(run), .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [127:0] xb;
            for (gj = 0; gj < 128; gj = gj + 1) begin : b2s
                assign xb[gj] = seq_state < lact[5*gj +: 5];
            end
            cpsnn_gate_row #(.Q(128), .W(8)) u_row (
                .clk(clk), .x(xb), .r(r_bit), .gate(gact[512*gi +: 512]), .count(cnt[gi]));
        end
    endgenerate
endmodule

module lg_fc_lut (
    input  wire         clk,
    input  wire         run,
    input  wire [511:0] g_rdata,
    input  wire [639:0] l_in,
    output reg  [127:0] count_out
);
    localparam NP = (128 + 2) / 3;
    reg [3:0]    t = 4'd15;
    reg          rslot = 1'b0;
    reg [511:0]  gw;
    reg [639:0]  lw, lact;
    integer i;
    always @(posedge clk) begin
        gw <= g_rdata; lw <= l_in;
        if (run) begin
            t <= t + 4'd1;
            if (t == 4'd15) begin rslot <= ~rslot; lact <= lw; end
        end
    end
    wire [7:0] cnt [0:15];
    always @(posedge clk)
        for (i = 0; i < 16; i = i + 1) count_out[8*i +: 8] <= cnt[i];
    genvar gp, gj;
    generate
        for (gp = 0; gp < 8; gp = gp + 1) begin : pair
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(!run), .en(run), .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [127:0] xb;
            for (gj = 0; gj < 128; gj = gj + 1) begin : b2s
                assign xb[gj] = seq_state < lact[5*gj +: 5];
            end
            // word k writes row pairs 2(k & 3) and 2(k & 3) + 1 at entry k >> 2 of the next tile's slot
            wire we = run && t[1:0] == gp / 2;
            lg_gate_pair #(.Q(128), .W(8), .SEG(64)) u_pair (
                .clk(clk), .we({NP{we}}), .wj(t[3:2]), .wslot(~rslot),
                .wd0(gw[256*(gp%2) +: 128]), .wd1(gw[256*(gp%2) + 128 +: 128]),
                .rslot(rslot), .x(xb), .r_seg({2{r_bit}}), .count0(cnt[2*gp]), .count1(cnt[2*gp + 1]));
        end
    endgenerate
endmodule

module lg_c3_ff (
    input  wire         clk,
    input  wire         run,
    input  wire         model_we,
    input  wire [8:0]   model_addr,
    input  wire [31:0]  model_data,
    input  wire [899:0] w_in,           // level (c, ky, kx'), kx' 0..5, at 5*(c*30 + ky*6 + kx'), as the engine's window
    output reg  [255:0] count_out
);
    reg [3:0]    t = 4'd15;
    reg          mw;
    reg [8:0]    ma;
    reg [31:0]   md;
    reg [899:0]  ww, win;
    reg [9599:0] gates;
    integer i;
    always @(posedge clk) begin
        mw <= model_we; ma <= model_addr; md <= model_data; ww <= w_in;
        if (mw && ma < 9'd300) gates[32*ma +: 32] <= md;
        if (run) begin
            t <= t + 4'd1;
            if (t == 4'd15) win <= ww;
        end
    end
    wire [7:0] cnt [0:31];
    always @(posedge clk)
        for (i = 0; i < 32; i = i + 1) count_out[8*i +: 8] <= cnt[i];
    genvar gp, gi, gc, gk, gx;
    generate
        for (gp = 0; gp < 2; gp = gp + 1) begin : pos
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(!run), .en(run), .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [149:0] xb;
            for (gc = 0; gc < 6; gc = gc + 1) begin : chn
                for (gk = 0; gk < 5; gk = gk + 1) begin : ky
                    for (gx = 0; gx < 5; gx = gx + 1) begin : kx
                        assign xb[gc*25 + gk*5 + gx] = seq_state < win[5*(gc*30 + gk*6 + gx + gp) +: 5];
                    end
                end
            end
            for (gi = 0; gi < 16; gi = gi + 1) begin : row
                cpsnn_gate_row #(.Q(150), .W(8)) u_row (
                    .clk(clk), .x(xb), .r(r_bit), .gate(gates[600*gi +: 600]), .count(cnt[16*gp + gi]));
            end
        end
    endgenerate
endmodule

module lg_c3_lut (
    input  wire         clk,
    input  wire         run,
    input  wire         model_we,
    input  wire [8:0]   model_addr,
    input  wire [31:0]  model_data,
    input  wire [899:0] w_in,
    output reg  [255:0] count_out
);
    reg [3:0]    t = 4'd15;
    reg          mw;
    reg [8:0]    ma;
    reg [31:0]   md;
    reg [899:0]  ww, win;
    integer i;
    always @(posedge clk) begin
        mw <= model_we; ma <= model_addr; md <= model_data; ww <= w_in;
        if (run) begin
            t <= t + 4'd1;
            if (t == 4'd15) win <= ww;
        end
    end
    // a load word carries 15 lanes of a channel pair: broadcast it to every chunk, enable only its five RAM32Ms
    wire [149:0] wd0, wd1;
    genvar gp, gq, gm, gl, gc, gk, gx;
    generate
        for (gl = 0; gl < 150; gl = gl + 1) begin : wdat
            assign wd0[gl] = md[2*(gl%15)];
            assign wd1[gl] = md[2*(gl%15) + 1];
        end
    endgenerate
    wire [7:0] cnt [0:31];
    always @(posedge clk)
        for (i = 0; i < 32; i = i + 1) count_out[8*i +: 8] <= cnt[i];
    generate
        for (gp = 0; gp < 2; gp = gp + 1) begin : pos
            wire [3:0] seq_state;
            wire       r_bit;
            (* dont_touch = "true" *) debruijn4 u_seq (.clk(clk), .rst(!run), .en(run), .state(seq_state), .r_bit(r_bit));
            (* keep = "true" *) wire [149:0] xb;
            for (gc = 0; gc < 6; gc = gc + 1) begin : chn
                for (gk = 0; gk < 5; gk = gk + 1) begin : ky
                    for (gx = 0; gx < 5; gx = gx + 1) begin : kx
                        assign xb[gc*25 + gk*5 + gx] = seq_state < win[5*(gc*30 + gk*6 + gx + gp) +: 5];
                    end
                end
            end
            for (gq = 0; gq < 8; gq = gq + 1) begin : pair
                wire [49:0] we;
                for (gm = 0; gm < 50; gm = gm + 1) begin : wen
                    assign we[gm] = mw && ma[8:6] == gq && ma[3:0] == gm / 5;
                end
                lg_gate_pair #(.Q(150), .W(8), .SEG(50)) u_pair (
                    .clk(clk), .we(we), .wj(ma[5:4]), .wslot(1'b0), .wd0(wd0), .wd1(wd1),
                    .rslot(1'b0), .x(xb), .r_seg({3{r_bit}}),
                    .count0(cnt[16*gp + 2*gq]), .count1(cnt[16*gp + 2*gq + 1]));
            end
        end
    endgenerate
endmodule
