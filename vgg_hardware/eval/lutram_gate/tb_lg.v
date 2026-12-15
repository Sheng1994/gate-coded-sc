// Equivalence of the three gate stores (lg_rows.v): random gate numbers per tile, random X and R per clock, the
// counts of VARIANT 1 and 2 must equal VARIANT 0 on every clock once the first loaded tile is active.
//   iverilog -g2012 -o tb_lg eval/lutram_gate/tb_lg.v eval/lutram_gate/lg_rows.v eval/lutram_gate/ram32m_model.v \
//            rtl/cpsnn_gate_row.v rtl/cpsnn_popcount.v && vvp tb_lg
`timescale 1ns / 1ps
module tb_lg;
    localparam TILES = 12;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg  [1023:0] w_rows, w_planes;
    reg  [255:0]  x;
    reg           r;
    wire [143:0]  c0, c1, c2, c3;
    lg_top_ff      u0 (.clk(clk), .g_word(w_rows),   .x_in(x), .r_in(r), .count_out(c0));
    lg_top_lutram  u1 (.clk(clk), .g_word(w_planes), .x_in(x), .r_in(r), .count_out(c1));
    lg_top_ram32m  u2 (.clk(clk), .g_word(w_planes), .x_in(x), .r_in(r), .count_out(c2));
    lg_top_ram32m2 u3 (.clk(clk), .g_word(w_planes), .x_in(x), .r_in(r), .count_out(c3));

    reg [3:0] G [0:4095];                       // gate numbers of the tile being delivered, row * 256 + lane
    integer tile, cl, q, l, s, j, bad1, bad2, bad3, checked, seed;
    initial begin
        seed = 7; bad1 = 0; bad2 = 0; bad3 = 0; checked = 0;
        w_rows = 0; w_planes = 0; x = 0; r = 0;
        // the arrays' tile counter c starts at 0 and follows the registered word, so word k of a tile is driven on
        // the clock before c = k
        for (tile = 0; tile < TILES; tile = tile + 1) begin
            for (q = 0; q < 4096; q = q + 1) G[q] = $random(seed);
            for (cl = 0; cl < 16; cl = cl + 1) begin
                for (l = 0; l < 256; l = l + 1) w_rows[4*l +: 4] = G[256*cl + l];
                j = cl & 3;
                for (s = 0; s < 4; s = s + 1)
                    for (l = 0; l < 256; l = l + 1)
                        w_planes[256*s + l] = G[256*(4*(cl >> 2) + s) + l][3 - j];
                x = {$random(seed), $random(seed), $random(seed), $random(seed), $random(seed), $random(seed),
                     $random(seed), $random(seed)};
                r = $random(seed);
                @(posedge clk); #1;
                if (tile >= 2) begin                // tile 0 is loading, tile 1 computes on it: from tile 2 all defined
                    checked = checked + 1;
                    if (c1 !== c0) bad1 = bad1 + 1;
                    if (c2 !== c0) bad2 = bad2 + 1;
                    if (c3 !== c0) bad3 = bad3 + 1;
                end
            end
        end
        $display("checked %0d clocks x 16 row counts: lutram mismatches %0d, ram32m %0d, ram32m dual-output %0d (counts e.g. %0d %0d)",
                 checked, bad1, bad2, bad3, c0[8:0], c0[17:9]);
        if (bad1 == 0 && bad2 == 0 && bad3 == 0 && checked > 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
