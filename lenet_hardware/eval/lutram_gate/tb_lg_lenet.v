// Equivalence of the LeNet gate stores (lg_lenet.v): random gate numbers, random levels, and the counts of the
// LUTRAM variants must equal today's on every clock once the first loaded tile is active.
//   FC: new random gates for every tile, delivered as rows (lg_fc_ff) or as truth-table bit planes (lg_fc_lut).
//   C3: 2,400 random gates loaded once (300 nibble words / 320 bit-plane words), a random window every tile.
//   iverilog -g2012 -o build/tb_lg_lenet eval/lutram_gate/tb_lg_lenet.v eval/lutram_gate/lg_lenet.v \
//     eval/lutram_gate/lg_gate_pair.v eval/lutram_gate/ram32m_model.v rtl/cpsnn_gate_row.v rtl/cpsnn_popcount.v \
//     rtl/debruijn4.v && vvp build/tb_lg_lenet
`timescale 1ns / 1ps
module tb_lg_lenet;
    localparam TILES = 12;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg run = 1'b0;

    reg  [511:0] w_rows, w_planes;
    reg  [639:0] lv;
    wire [127:0] f0, f1;
    lg_fc_ff  uf0 (.clk(clk), .run(run), .g_rdata(w_rows),   .l_in(lv), .count_out(f0));
    lg_fc_lut uf1 (.clk(clk), .run(run), .g_rdata(w_planes), .l_in(lv), .count_out(f1));

    reg          mwe0, mwe1;
    reg  [8:0]   ma0, ma1;
    reg  [31:0]  md0, md1;
    reg  [899:0] wv;
    wire [255:0] c0, c1;
    lg_c3_ff  uc0 (.clk(clk), .run(run), .model_we(mwe0), .model_addr(ma0), .model_data(md0), .w_in(wv), .count_out(c0));
    lg_c3_lut uc1 (.clk(clk), .run(run), .model_we(mwe1), .model_addr(ma1), .model_data(md1), .w_in(wv), .count_out(c1));

    reg [3:0] G  [0:2047];                      // FC gates of the tile being delivered, row * 128 + lane
    reg [3:0] GC [0:2399];                      // C3 gates, channel * 150 + lane
    integer tile, k, q, h, s, j, n, w, p, c, i, seed, badf, badc, badx, checked, busyf, busyc;
    initial begin
        seed = 11; badf = 0; badc = 0; badx = 0; checked = 0; busyf = 0; busyc = 0;
        w_rows = 0; w_planes = 0; lv = 0; wv = 0;
        mwe0 = 0; mwe1 = 0; ma0 = 0; ma1 = 0; md0 = 0; md1 = 0;
        // ---- C3 model load (run low: the s(t) generators sit in reset) ----
        for (n = 0; n < 2400; n = n + 1) GC[n] = $random(seed);
        for (w = 0; w < 320; w = w + 1) begin
            mwe0 = w < 300; ma0 = w; md0 = 0;
            if (w < 300) for (n = 0; n < 8; n = n + 1) md0[4*n +: 4] = GC[8*w + n];
            p = w / 40; j = (w / 10) % 4; c = w % 10;
            mwe1 = 1; ma1 = {p[2:0], j[1:0], c[3:0]}; md1 = 0;
            for (i = 0; i < 15; i = i + 1)
                for (s = 0; s < 2; s = s + 1)
                    md1[2*i + s] = GC[(2*p + s)*150 + 15*c + i][3 - j];
            @(posedge clk); #1;
        end
        mwe0 = 0; mwe1 = 0;
        repeat (3) @(posedge clk);
        #1;
        // ---- tiles ----
        for (tile = 0; tile < TILES; tile = tile + 1) begin
            for (q = 0; q < 2048; q = q + 1) G[q] = $random(seed);
            for (q = 0; q < 128; q = q + 1) lv[5*q +: 5] = $unsigned($random(seed)) % 17;
            for (q = 0; q < 180; q = q + 1) wv[5*q +: 5] = $unsigned($random(seed)) % 17;
            for (k = 0; k < 16; k = k + 1) begin
                for (q = 0; q < 128; q = q + 1) w_rows[4*q +: 4] = G[128*k + q];
                j = k >> 2;
                for (h = 0; h < 2; h = h + 1)
                    for (s = 0; s < 2; s = s + 1)
                        for (q = 0; q < 128; q = q + 1)
                            w_planes[256*h + 128*s + q] = G[128*(2*(2*(k & 3) + h) + s) + q][3 - j];
                run = 1'b1;
                @(posedge clk); #1;
                if (tile >= 2) begin                // tile 0 is loading, tile 1 computes on it: from tile 2 all defined
                    checked = checked + 1;
                    if (^f0 === 1'bx || ^c0 === 1'bx) badx = badx + 1;
                    if (f1 !== f0) badf = badf + 1;
                    if (c1 !== c0) badc = badc + 1;
                    if (f0 != 0) busyf = busyf + 1;
                    if (c0 != 0) busyc = busyc + 1;
                end
            end
        end
        $display("checked %0d clocks: FC (16 rows) mismatches %0d, C3 (32 rows) mismatches %0d, X %0d; nonzero FC %0d, C3 %0d (e.g. FC %0d %0d, C3 %0d %0d)",
                 checked, badf, badc, badx, busyf, busyc, f0[7:0], f0[15:8], c0[7:0], c0[135:128]);
        if (badf == 0 && badc == 0 && badx == 0 && busyf > 0 && busyc > 0 && checked > 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
