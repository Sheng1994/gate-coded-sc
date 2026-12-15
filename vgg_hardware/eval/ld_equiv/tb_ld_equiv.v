// Evaluation only: RTL-level equivalence of the two VGG array datapaths on one row pair.
//
// The gate-stream datapath is the real cpsnn_gate_pair (RAM32M truth tables, X = [s(t) < m], R = ~s3, popcount) driven
// by debruijn4 over one 16-clock tile; its two tile counts are compared with (a) the level-domain lane arithmetic of
// cpsnn_vgg_engine_ld, c = f11 a + f10 b + f01 (8 - a) + f00 (8 - b) with a = min(m, 8), b = max(m - 8, 0), summed over
// the 256 lanes, and (b) the closed form of Proposition 1, kappa + alpha a + beta b.  Exhaustive over the 16 codes x
// 17 levels (two tiles), then NTILES random tiles.  Zero mismatches means the two engines' arrays compute the same counts.
//
//   iverilog -g2012 -I../../rtl -o tb tb_ld_equiv.v ../../sim/primitives/RAM32M.v ../../rtl/debruijn4.v \
//            ../../rtl/cpsnn_popcount.v ../../rtl/cpsnn_gate_pair.v && vvp tb
`timescale 1ns/1ps
module tb_ld_equiv;
    localparam Q = 256, W = 9, SEG = 64, NSEG = Q / SEG;
    localparam NTILES = 2000;
    reg clk = 0;
    always #5 clk = ~clk;

    // stream side: one de Bruijn generator per SEG lanes (as in the engine, identical sequences)
    reg  seq_rst = 1, seq_en = 0;
    wire [3:0] st [0:NSEG-1];
    wire [NSEG-1:0] rb;
    reg  [4:0] m [0:Q-1];
    reg  [3:0] g0 [0:Q-1], g1 [0:Q-1];            // gate codes {f00, f01, f10, f11} of rows 2p, 2p+1
    wire [Q-1:0] xb;
    genvar ci, gi;
    generate
        for (ci = 0; ci < NSEG; ci = ci + 1) begin : b2s
            debruijn4 u_seq (.clk(clk), .rst(seq_rst), .en(seq_en), .state(st[ci]), .r_bit(rb[ci]));
            for (gi = 0; gi < SEG; gi = gi + 1) begin : cmp
                assign xb[ci*SEG + gi] = st[ci] < m[ci*SEG + gi];
            end
        end
    endgenerate
    reg          we = 0;
    reg  [1:0]   wj = 0;
    reg  [Q-1:0] wd0, wd1;
    wire [W-1:0] count0, count1;
    cpsnn_gate_pair #(.Q(Q), .W(W), .SEG(SEG)) u_pair (
        .clk(clk), .we(we), .wj(wj), .wslot(1'b0), .wd0(wd0), .wd1(wd1), .rslot(1'b0),
        .x(xb), .r_seg(rb), .count0(count0), .count1(count1));

    integer i, k, t, tile, bad = 0, bad_cf = 0, total = 0;
    integer acc0, acc1, ld0, ld1, cf0, cf1;
    integer a, b, f00, f01, f10, f11;

    // level-domain lane term, the expression of cpsnn_vgg_engine_ld (g[3] = f00, g[2] = f01, g[1] = f10, g[0] = f11)
    function integer lane_ld(input [3:0] g, input [4:0] mm);
        integer aa, bb;
        begin
            aa = mm > 5'd8 ? 8 : mm;
            bb = mm > 5'd8 ? mm - 8 : 0;
            lane_ld = (g[0] ? aa : 0) + (g[1] ? bb : 0) + (g[2] ? 8 - aa : 0) + (g[3] ? 8 - bb : 0);
        end
    endfunction
    // Proposition 1: kappa + alpha a + beta b
    function integer lane_cf(input [3:0] g, input [4:0] mm);
        integer aa, bb;
        begin
            aa = mm > 5'd8 ? 8 : mm;
            bb = mm > 5'd8 ? mm - 8 : 0;
            lane_cf = 8 * (g[2] + g[3]) + (g[0] - g[2]) * aa + (g[1] - g[3]) * bb;
        end
    endfunction

    task run_tile;
        begin
            // write the two rows' truth tables into slot 0: entry wj holds bit 3 - wj of every lane's code
            for (k = 0; k < 4; k = k + 1) begin
                @(negedge clk); we = 1; wj = k[1:0];               // data and enable change together, between edges
                for (i = 0; i < Q; i = i + 1) begin wd0[i] = g0[i][3 - k]; wd1[i] = g1[i][3 - k]; end
            end
            @(negedge clk); we = 0;
            // one period: states 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0 during 16 consecutive clocks
            @(negedge clk); seq_rst = 1; seq_en = 0;
            @(negedge clk); seq_rst = 0; seq_en = 1;            // state 1 is now present (clock 0 of the tile)
            acc0 = 0; acc1 = 0;
            for (t = 0; t < 16 + 4; t = t + 1) begin             // x -> count latency 4 (1 z + 3 popcount)
                if (t == 15) seq_en = 0;                         // hold the last state; later clocks are not counted
                if (t >= 4) begin acc0 = acc0 + count0; acc1 = acc1 + count1; end
                @(negedge clk);
            end
            ld0 = 0; ld1 = 0; cf0 = 0; cf1 = 0;
            for (i = 0; i < Q; i = i + 1) begin
                ld0 = ld0 + lane_ld(g0[i], m[i]); ld1 = ld1 + lane_ld(g1[i], m[i]);
                cf0 = cf0 + lane_cf(g0[i], m[i]); cf1 = cf1 + lane_cf(g1[i], m[i]);
            end
            total = total + 2;
            if (acc0 != ld0 || acc1 != ld1) begin
                bad = bad + 1;
                $display("MISMATCH tile %0d: stream %0d/%0d  level %0d/%0d", tile, acc0, acc1, ld0, ld1);
            end
            if (ld0 != cf0 || ld1 != cf1) bad_cf = bad_cf + 1;
        end
    endtask

    initial begin
        // exhaustive: lane i of tile 0 has code i % 16 and level (i / 16) (0..15); tile 1 covers level 16 and a mirror
        for (tile = 0; tile < 2; tile = tile + 1) begin
            for (i = 0; i < Q; i = i + 1) begin
                g0[i] = i % 16;  g1[i] = 15 - (i % 16);
                m[i]  = tile == 0 ? i / 16 : (i < 16 ? 5'd16 : 16 - (i / 16));
            end
            run_tile;
        end
        for (tile = 2; tile < 2 + NTILES; tile = tile + 1) begin
            for (i = 0; i < Q; i = i + 1) begin
                g0[i] = $urandom; g1[i] = $urandom; m[i] = $urandom % 17;
            end
            run_tile;
        end
        $display("ld_equiv: %0d tiles, %0d row counts compared, %0d stream-vs-level mismatches, %0d level-vs-closed-form mismatches: %s",
                 tile, total, bad, bad_cf, (bad == 0 && bad_cf == 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
