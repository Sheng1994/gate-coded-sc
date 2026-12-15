// Evaluation only (not part of the accelerator): where the gate numbers of the 16 x 256-lane array live.
//
//   lg_array #(.VARIANT(0))  today's engine: the 16 gate rows of the next tile land in shadow registers (one 1024-bit
//                            row per clock), are swapped into the active registers at the tile boundary, and every lane
//                            is a 4:1 mux on its 4 active bits (cpsnn_gate_row).  32,768 flip-flops + 4,096 LUTs.
//   lg_array #(.VARIANT(1))  each lane's LUT is a small dual-port distributed RAM, read address {slot, X, R}: the RAM is
//                            the gate store and the 4:1 mux at once.  Two slots (current / next tile) of 4 truth-table
//                            bits.  Behavioural: Vivado picks the primitive (RAM32X1D / RAM16X1D, 2 LUTs per lane).
//   lg_array #(.VARIANT(2))  the same with explicit RAM32M: three lanes' read ports per 4 LUTs (the fourth LUT only
//                            reads at the write address), about 1.33 LUTs per lane.
//   lg_array #(.VARIANT(3))  RAM32M with both outputs of every LUT: rows 2p and 2p+1 see the same X at a lane position
//                            (the input patch is common to all 16 output channels) and the same R, so one LUT holds both
//                            rows' truth tables (32 x 2) and O6 / O5 are the two synapses.  6 synapses per 4 LUTs.
//
// Schedule, identical in all three: a tile lasts 16 clocks (c = 0..15); the next tile's gates arrive as one 1024-bit
// word per clock and the new tile becomes active on the edge that ends c = 15.
//   VARIANT 0: word c is row c, bits 4l .. 4l+3 = lane l's gate number g (bit k is the entry for 2X + R = 3 - k).
//   VARIANT 1, 2: word c carries truth-table entry j = c & 3 (= 2X + R) of rows 4(c >> 2) .. 4(c >> 2) + 3: bit
//            256 s + l = bit 3 - j of the gate number of lane l, row 4(c >> 2) + s.  The same 16,384 bits per tile, in a
//            different order (the packer would write them that way), so each LUT takes one bit per clock.
module lg_array #(
    parameter VARIANT = 0
) (
    input  wire          clk,
    input  wire [1023:0] g_word,
    input  wire [255:0]  x_in,
    input  wire          r_in,
    output reg  [143:0]  count_out
);
    reg [3:0] c = 4'd15;                                   // 0 on the clock the first word sits in gw
    reg       rslot = 1'b0;
    reg [1023:0] gw;
    localparam NX = VARIANT == 3 ? 8 : 16;                 // row pairs share one X copy in VARIANT 3
    (* dont_touch = "true" *) reg [255:0] xr [0:NX-1];     // one copy of the X bits per row, as the engine's B2S copies
    (* dont_touch = "true" *) reg [15:0]  rr;
    integer i;
    always @(posedge clk) begin
        c <= c + 4'd1;
        gw <= g_word;
        rr <= {16{r_in}};
        for (i = 0; i < NX; i = i + 1) xr[i] <= x_in;
        if (c == 4'd15) rslot <= ~rslot;
    end
    // gw holds the word driven on the previous clock; c is word gw's index in its tile
    wire [8:0] cnt [0:15];
    always @(posedge clk)
        for (i = 0; i < 16; i = i + 1) count_out[9*i +: 9] <= cnt[i];

    genvar q;
    generate
        if (VARIANT == 0) begin : ff
            (* max_fanout = 64 *) reg [15:0] sh_we;
            reg [1023:0] g_sh [0:15];
            reg [16383:0] gact;
            (* max_fanout = 128 *) wire swap = c == 4'd15;
            always @(*) sh_we = 16'd1 << c;
            always @(posedge clk) begin
                for (i = 0; i < 16; i = i + 1)
                    if (sh_we[i]) g_sh[i] <= gw;
                if (swap) begin
                    for (i = 0; i < 15; i = i + 1) gact[1024*i +: 1024] <= g_sh[i];
                    gact[1024*15 +: 1024] <= gw;                   // row 15 lands on the swap edge itself
                end
            end
            for (q = 0; q < 16; q = q + 1) begin : row
                cpsnn_gate_row #(.Q(256), .W(9)) u_row (
                    .clk(clk), .x(xr[q]), .r(rr[q]), .gate(gact[1024*q +: 1024]), .count(cnt[q]));
            end
        end else if (VARIANT == 3) begin : pr
            // word c's rows 4(c >> 2) .. + 3 are pairs 2(c >> 2) and 2(c >> 2) + 1: the same bit-plane words
            for (q = 0; q < 8; q = q + 1) begin : pair
                wire we = c[3:2] == q[2:1];
                lg_ram32m_pair #(.Q(256), .W(9)) u_pair (
                    .clk(clk), .we(we), .wj(c[1:0]), .wslot(~rslot),
                    .wd0(gw[256*((2*q) % 4) +: 256]), .wd1(gw[256*((2*q+1) % 4) +: 256]),
                    .rslot(rslot), .x(xr[q]), .r(rr[2*q]), .count0(cnt[2*q]), .count1(cnt[2*q+1]));
            end
        end else begin : lr
            for (q = 0; q < 16; q = q + 1) begin : row
                wire we = c[3:2] == q[3:2];
                if (VARIANT == 1) begin : beh
                    lg_lutram_row #(.Q(256), .W(9)) u_row (
                        .clk(clk), .we(we), .wj(c[1:0]), .wslot(~rslot), .wd(gw[256*(q%4) +: 256]),
                        .rslot(rslot), .x(xr[q]), .r(rr[q]), .count(cnt[q]));
                end else begin : prim
                    lg_ram32m_row #(.Q(256), .W(9)) u_row (
                        .clk(clk), .we(we), .wj(c[1:0]), .wslot(~rslot), .wd(gw[256*(q%4) +: 256]),
                        .rslot(rslot), .x(xr[q]), .r(rr[q]), .count(cnt[q]));
                end
            end
        end
    endgenerate
endmodule

// One row, each lane a dual-port 8 x 1 distributed RAM: write {wslot, wj}, read {rslot, X, R}.
module lg_lutram_row #(
    parameter Q = 256,
    parameter W = 9
) (
    input  wire         clk,
    input  wire         we,
    input  wire [1:0]   wj,
    input  wire         wslot,
    input  wire [Q-1:0] wd,
    input  wire         rslot,
    input  wire [Q-1:0] x,
    input  wire         r,
    output wire [W-1:0] count
);
    reg [Q-1:0] z;
    genvar l;
    generate
        for (l = 0; l < Q; l = l + 1) begin : lane
            (* ram_style = "distributed" *) reg mem [0:7];
            integer k;
            initial for (k = 0; k < 8; k = k + 1) mem[k] = 1'b0;
            always @(posedge clk) begin
                if (we) mem[{wslot, wj}] <= wd[l];
                z[l] <= mem[{rslot, x[l], r}];
            end
        end
    endgenerate
    cpsnn_popcount #(.N(Q), .W(W)) u_pc (.clk(clk), .bits(z), .count(count));
endmodule

// The same row on RAM32M: ports A, B, C are three lanes (own read address, shared write address and enable).
module lg_ram32m_row #(
    parameter Q = 256,
    parameter W = 9
) (
    input  wire         clk,
    input  wire         we,
    input  wire [1:0]   wj,
    input  wire         wslot,
    input  wire [Q-1:0] wd,
    input  wire         rslot,
    input  wire [Q-1:0] x,
    input  wire         r,
    output wire [W-1:0] count
);
    localparam NP = (Q + 2) / 3;
    wire [3*NP-1:0] xp = {{(3*NP-Q){1'b0}}, x};
    wire [3*NP-1:0] dp = {{(3*NP-Q){1'b0}}, wd};
    wire [3*NP-1:0] zr;
    reg  [Q-1:0]    z;
    genvar p;
    generate
        for (p = 0; p < NP; p = p + 1) begin : prim
            wire [1:0] doa, dob, doc, dod;
            RAM32M #(.INIT_A(64'd0), .INIT_B(64'd0), .INIT_C(64'd0), .INIT_D(64'd0)) u_ram (
                .DOA(doa), .DOB(dob), .DOC(doc), .DOD(dod),
                .ADDRA({2'b00, rslot, xp[3*p], r}), .ADDRB({2'b00, rslot, xp[3*p+1], r}),
                .ADDRC({2'b00, rslot, xp[3*p+2], r}), .ADDRD({2'b00, wslot, wj}),
                .DIA({1'b0, dp[3*p]}), .DIB({1'b0, dp[3*p+1]}), .DIC({1'b0, dp[3*p+2]}), .DID(2'b00),
                .WCLK(clk), .WE(we));
            assign zr[3*p +: 3] = {doc[0], dob[0], doa[0]};
        end
    endgenerate
    always @(posedge clk) z <= zr[Q-1:0];
    cpsnn_popcount #(.N(Q), .W(W)) u_pc (.clk(clk), .bits(z), .count(count));
endmodule

// Rows 2p (O6 side, bit 0) and 2p+1 (bit 1) on RAM32M: ports A, B, C are three lane positions, each LUT's 32 x 2 entry
// {slot, X, R} holds both rows' truth-table bits for that input, written together (DIx = {row 2p+1, row 2p}).
module lg_ram32m_pair #(
    parameter Q = 256,
    parameter W = 9
) (
    input  wire         clk,
    input  wire         we,
    input  wire [1:0]   wj,
    input  wire         wslot,
    input  wire [Q-1:0] wd0,
    input  wire [Q-1:0] wd1,
    input  wire         rslot,
    input  wire [Q-1:0] x,
    input  wire         r,
    output wire [W-1:0] count0,
    output wire [W-1:0] count1
);
    localparam NP = (Q + 2) / 3;
    wire [3*NP-1:0] xp  = {{(3*NP-Q){1'b0}}, x};
    wire [3*NP-1:0] d0p = {{(3*NP-Q){1'b0}}, wd0};
    wire [3*NP-1:0] d1p = {{(3*NP-Q){1'b0}}, wd1};
    wire [3*NP-1:0] z0r, z1r;
    reg  [Q-1:0]    z [0:1];
    genvar p;
    generate
        for (p = 0; p < NP; p = p + 1) begin : prim
            wire [1:0] doa, dob, doc, dod;
            RAM32M #(.INIT_A(64'd0), .INIT_B(64'd0), .INIT_C(64'd0), .INIT_D(64'd0)) u_ram (
                .DOA(doa), .DOB(dob), .DOC(doc), .DOD(dod),
                .ADDRA({2'b00, rslot, xp[3*p], r}), .ADDRB({2'b00, rslot, xp[3*p+1], r}),
                .ADDRC({2'b00, rslot, xp[3*p+2], r}), .ADDRD({2'b00, wslot, wj}),
                .DIA({d1p[3*p], d0p[3*p]}), .DIB({d1p[3*p+1], d0p[3*p+1]}), .DIC({d1p[3*p+2], d0p[3*p+2]}),
                .DID(2'b00), .WCLK(clk), .WE(we));
            assign z0r[3*p +: 3] = {doc[0], dob[0], doa[0]};
            assign z1r[3*p +: 3] = {doc[1], dob[1], doa[1]};
        end
    endgenerate
    always @(posedge clk) begin
        z[0] <= z0r[Q-1:0];
        z[1] <= z1r[Q-1:0];
    end
    cpsnn_popcount #(.N(Q), .W(W)) u_pc0 (.clk(clk), .bits(z[0]), .count(count0));
    cpsnn_popcount #(.N(Q), .W(W)) u_pc1 (.clk(clk), .bits(z[1]), .count(count1));
endmodule

module lg_top_ram32m2 (input wire clk, input wire [1023:0] g_word, input wire [255:0] x_in, input wire r_in,
                       output wire [143:0] count_out);
    lg_array #(.VARIANT(3)) u (.clk(clk), .g_word(g_word), .x_in(x_in), .r_in(r_in), .count_out(count_out));
endmodule
module lg_top_ff     (input wire clk, input wire [1023:0] g_word, input wire [255:0] x_in, input wire r_in,
                      output wire [143:0] count_out);
    lg_array #(.VARIANT(0)) u (.clk(clk), .g_word(g_word), .x_in(x_in), .r_in(r_in), .count_out(count_out));
endmodule
module lg_top_lutram (input wire clk, input wire [1023:0] g_word, input wire [255:0] x_in, input wire r_in,
                      output wire [143:0] count_out);
    lg_array #(.VARIANT(1)) u (.clk(clk), .g_word(g_word), .x_in(x_in), .r_in(r_in), .count_out(count_out));
endmodule
module lg_top_ram32m (input wire clk, input wire [1023:0] g_word, input wire [255:0] x_in, input wire r_in,
                      output wire [143:0] count_out);
    lg_array #(.VARIANT(2)) u (.clk(clk), .g_word(g_word), .x_in(x_in), .r_in(r_in), .count_out(count_out));
endmodule
