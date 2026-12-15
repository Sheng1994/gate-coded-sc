// Two rows of a gate array on dual-output distributed RAM (RAM32M, SLICEM LUTs only), from vgg_hardware's
// cpsnn_gate_pair with one write enable per RAM32M (C3 loads its gates a few primitives per AXI4-Lite word; FC
// writes a whole row pair per clock with every enable high).  Evaluated in eval/lutram_gate/.
//
// Rows 2p and 2p+1 read the same inputs, so at a lane position they see the same X bit and the same R bit.  Each
// LUT therefore holds both rows' truth tables for that lane, 32 x 2 bits at address {slot, X, R}: bit 0 is row 2p's
// gate, bit 1 row 2p+1's, and the LUT's two outputs are the two synapses' z (no separate gate register, no 4:1 mux).
// A RAM32M has three such LUTs with their own read addresses (A, B, C) and a fourth that only reads at the shared
// write address, so one primitive serves 3 lane positions = 6 synapses.
//
// Entry {wslot, wj} is written with wj = 2X + R and data {row 2p+1 gate bit 3-wj, row 2p gate bit 3-wj} (the gate
// number read as a truth table, as cpsnn_gate_row).  Two slots let a running tile read rslot while the next tile's
// gates go into wslot; an array whose gates never change ties both to 0.  R is supplied per SEG lanes (r_seg) so no
// single net spans a whole row.  Latency x -> count: 1 (z) + 3 (popcount), the same as cpsnn_gate_row.
module cpsnn_gate_pair #(
    parameter Q   = 128,
    parameter W   = 8,
    parameter SEG = 64
) (
    input  wire                 clk,
    input  wire [(Q+2)/3-1:0]   we,       // one per RAM32M: lanes 3m .. 3m+2
    input  wire [1:0]           wj,
    input  wire                 wslot,
    input  wire [Q-1:0]         wd0,      // row 2p:   gate bit 3-wj of every lane
    input  wire [Q-1:0]         wd1,      // row 2p+1
    input  wire                 rslot,
    input  wire [Q-1:0]         x,        // X_i(t), shared by both rows
    input  wire [Q/SEG-1:0]     r_seg,    // R(t), one copy per SEG lanes
    output wire [W-1:0]         count0,
    output wire [W-1:0]         count1
);
    localparam NP = (Q + 2) / 3;
    wire [3*NP-1:0] xp  = {{(3*NP-Q){1'b0}}, x};
    wire [3*NP-1:0] d0p = {{(3*NP-Q){1'b0}}, wd0};
    wire [3*NP-1:0] d1p = {{(3*NP-Q){1'b0}}, wd1};
    wire [3*NP-1:0] rp;
    wire [3*NP-1:0] z0r, z1r;
    reg  [Q-1:0]    z [0:1];
    genvar p;
    generate
        for (p = 0; p < 3 * NP; p = p + 1) begin : rl
            assign rp[p] = r_seg[(p < Q ? p : Q - 1) / SEG];
        end
        for (p = 0; p < NP; p = p + 1) begin : prim
            wire [1:0] doa, dob, doc, dod;
            RAM32M #(.INIT_A(64'd0), .INIT_B(64'd0), .INIT_C(64'd0), .INIT_D(64'd0)) u_ram (
                .DOA(doa), .DOB(dob), .DOC(doc), .DOD(dod),
                .ADDRA({2'b00, rslot, xp[3*p], rp[3*p]}), .ADDRB({2'b00, rslot, xp[3*p+1], rp[3*p+1]}),
                .ADDRC({2'b00, rslot, xp[3*p+2], rp[3*p+2]}), .ADDRD({2'b00, wslot, wj}),
                .DIA({d1p[3*p], d0p[3*p]}), .DIB({d1p[3*p+1], d0p[3*p+1]}), .DIC({d1p[3*p+2], d0p[3*p+2]}),
                .DID(2'b00), .WCLK(clk), .WE(we[p]));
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
