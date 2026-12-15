"""Derive rtl/cpsnn_vgg_engine_int.v from the project's cpsnn_vgg_engine_ld.v (rebuttal E1, reviewers A-5 / D-1).

Everything outside the array is the level engine's, unchanged (issue / compute counters, address pipeline, schedule,
serial thresholds, 2x2 level max pooling, writer, sequencing).  Changes:
  * the array: each lane computes a signed WB-bit weight (INT4: the 4-bit word field, INT3: its low 3 bits) times the
    5-bit level m in 0..16 (LUT multiplier, use_dsp = no) instead of the closed-form gate count;
  * signed accumulator / tile count of AW = 22 bits (|sum| <= 4608 x 8 x 16 < 2^20);
  * thresholds: signed AW-bit compare (cpsnn_threshold_serial_s), threshold lane {dir, T[AW-1:0]} (TW = 23 bits);
  * readout: argmax of count + a per-class signed bias (threshold entry 0 of the readout layer), lowest index on ties;
    the 17-bit result fields carry (count + bias) mod 2^17.
Usage: python gen_engine_int.py <ld.v> <out_dir>"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()

def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80])
    s = s.replace(a, b)

def rep_between(start, end, new):
    global s
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + new + s[j:]

HEAD = """// INTn weight variant of cpsnn_vgg_engine_ld (FPGA'27 rebuttal E1, reviewers A-5 / D-1): the same ports, descriptors,
// schedule, packets, pooling, writer and sequencing as the level engine (generated from it by
// experiments/int_engine/scripts/gen_engine_int.py); only the synapse, the accumulator width, the threshold compare and
// the readout bias differ.  Each row evaluates 16 synapses per clock, a signed WB-bit weight (the low WB bits of the
// synapse's 4-bit word field) times its 5-bit level m in 0..16, in LUTs (no DSP), and adds them in the same 16-input
// tree; the position's signed sum goes through the same 16 serial thresholds (signed, 22 bits) and level max pooling.
// Readout: argmax over the first 10 rows of sum + bias, bias = the readout layer's threshold entry 0 (signed).
//
"""
s = HEAD + s
rep("module cpsnn_vgg_engine_ld #(", "module cpsnn_vgg_engine_int #(")
rep("    parameter SEG      = 64         // lanes per copy of s(t), its R bit and the B2S comparators (timing only)\n) (",
    "    parameter SEG      = 64,        // unused (kept for the instantiation interface)\n"
    "    parameter WB       = 4,         // weight bits: 4 (INT4, -8..7) or 3 (INT3, -4..3)\n"
    "    parameter AW       = 22,        // signed accumulator / threshold width\n"
    "    parameter TW       = AW + 1     // threshold lane {dir, T}\n) (")
rep("    input  wire [P*18-1:0]     t_rdata,          // P x {dir, T[16:0]}, one clock later",
    "    input  wire [P*TW-1:0]     t_rdata,          // P x {dir, T[AW-1:0] signed}, one clock later")

rep_between("    // stage 2: 16 lane counts per row", "    // ---- accumulate over the position's words",
"""    // stage 2: 16 signed products per row; stage 3: four sums of four; stage 4: the row's clock sum
    localparam PW = WB + 6;                                                     // WB-bit signed x 6-bit {0, m}
    wire signed [PW+3:0] rowcount [0:P-1];
    genvar ri, li2, gi;
    generate
        for (ri = 0; ri < P; ri = ri + 1) begin : row
            reg signed [PW-1:0] c1 [0:15];
            reg signed [PW+1:0] c2 [0:3];
            reg signed [PW+3:0] c3;
            for (li2 = 0; li2 < 16; li2 = li2 + 1) begin : lane
                wire        [4:0]    m = e_act[5*li2 +: 5];
                wire signed [WB-1:0] w = e_gate[64*ri + 4*li2 +: WB];                 // two's complement weight
                (* use_dsp = "no" *) wire signed [PW-1:0] prod = w * $signed({1'b0, m});
                always @(posedge clk) c1[li2] <= prod;
            end
            integer k;
            always @(posedge clk) begin
                for (k = 0; k < 4; k = k + 1)
                    c2[k] <= c1[4*k] + c1[4*k+1] + c1[4*k+2] + c1[4*k+3];
                c3 <= c2[0] + c2[1] + c2[2] + c2[3];
            end
            assign rowcount[ri] = c3;
        end
    endgenerate

""")
rep("    reg [16:0] acc [0:P-1];\n    reg [16:0] tile_count [0:P-1];",
    "    reg signed [AW-1:0] acc [0:P-1];\n    reg signed [AW-1:0] tile_count [0:P-1];")
rep("            if (v_pipe[2]) acc[i] <= (f_pipe[2] ? 17'd0 : acc[i]) + rowcount[i];\n"
    "            if (v_pipe[2] && l_pipe[2]) tile_count[i] <= (f_pipe[2] ? 17'd0 : acc[i]) + rowcount[i];",
    "            if (v_pipe[2]) acc[i] <= (f_pipe[2] ? $signed({AW{1'b0}}) : acc[i]) + rowcount[i];\n"
    "            if (v_pipe[2] && l_pipe[2]) tile_count[i] <= (f_pipe[2] ? $signed({AW{1'b0}}) : acc[i]) + rowcount[i];")
rep("            cpsnn_threshold_serial #(.W(17)) u_n (", "            cpsnn_threshold_serial_s #(.W(AW)) u_n (")
rep(".beat(thr_beat), .thr(t_rdata[18*gi +: 17]), .dir_down(t_rdata[18*gi + 17]),",
    ".beat(thr_beat), .thr(t_rdata[TW*gi +: AW]), .dir_down(t_rdata[TW*gi + AW]),")

rep_between("    // ---- readout: argmax of counts 0..9", "    // ---- sequencing",
"""    // ---- readout: argmax over classes 0..9 of count + bias, lowest index on ties -----------------------------
    // The readout layer's threshold entry 0 of row j is class j's signed bias; t_raddr = {half, 0} on thr_start, so it
    // lands one clock later (rb_v), when the biased counts are formed.  One readout per image.
    reg        rb_v, am_act, am_v;
    reg [3:0]  am_i, am_si;
    reg signed [AW-1:0] rb [0:9];
    reg signed [AW-1:0] am_best, am_sc;
    always @(posedge clk) begin
        res_valid <= 1'b0;
        rb_v <= thr_start && readout;
        if (rb_v) begin
            for (i = 0; i < 10; i = i + 1) begin
                rb[i] <= tile_count[i] + $signed(t_rdata[TW*i +: AW]);
                res_counts[17*i +: 17] <= tile_count[i][16:0] + t_rdata[TW*i +: 17];
            end
            am_act <= 1'b1; am_i <= 4'd0;
        end
        am_v <= am_act; am_si <= am_i; am_sc <= rb[am_i];
        if (am_act) begin
            am_i <= am_i + 4'd1;
            if (am_i == 4'd9) am_act <= 1'b0;
        end
        if (am_v) begin
            if (am_si == 4'd0 || am_sc > am_best) begin am_best <= am_sc; res_pred <= am_si; end
            if (am_si == 4'd9) res_valid <= 1'b1;
        end
        if (rst) begin rb_v <= 1'b0; am_act <= 1'b0; am_v <= 1'b0; res_valid <= 1'b0; end
    end

""")
open(f"{out}/cpsnn_vgg_engine_int.v", "w").write(s)

t = open(src.replace("cpsnn_vgg_engine_ld.v", "cpsnn_threshold_serial.v")).read()
for a, b in [("module cpsnn_threshold_serial #(", "module cpsnn_threshold_serial_s #("),
             ("    input  wire [W-1:0] count,", "    input  wire signed [W-1:0] count,"),
             ("    input  wire [W-1:0] thr,", "    input  wire signed [W-1:0] thr,"),
             ("    reg [W-1:0] c;", "    reg signed [W-1:0] c;")]:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
t = "// Signed copy of cpsnn_threshold_serial (count and thresholds two's complement) for cpsnn_vgg_engine_int.\n" + t
open(f"{out}/cpsnn_threshold_serial_s.v", "w").write(t)
print("wrote", out)
