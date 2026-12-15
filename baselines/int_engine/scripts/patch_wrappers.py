"""Patch the copied core / fetcher / AXI top / testbench for ENGINE = 2 (cpsnn_vgg_engine_int, signed INTn weights).
Only adds a WB parameter, a threshold-lane width TW (18 for ENGINE 0/1 as before, 23 for ENGINE 2) and the third
engine branch; ENGINE 0/1 elaborate exactly as before.  Run once on hw/ (idempotent check: refuses a patched tree)."""
import re, sys
root = sys.argv[1]
def sub(path, pairs):
    s = open(path).read()
    assert "ENGINE == 2" not in s and "parameter TW" not in s, f"{path} already patched"
    for a, b in pairs:
        assert s.count(a) >= 1, (path, a)
        s = s.replace(a, b)
    open(path, "w").write(s)

sub(f"{root}/rtl/cpsnn_vgg_core.v", [
    ("    parameter ENGINE     = 0         // 0: gate streams (cpsnn_vgg_engine), 1: level domain (cpsnn_vgg_engine_ld)\n",
     "    parameter ENGINE     = 0,        // 0: gate streams (cpsnn_vgg_engine), 1: level domain (cpsnn_vgg_engine_ld),\n"
     "                                     // 2: signed INTn weights x levels (cpsnn_vgg_engine_int, rebuttal E1)\n"
     "    parameter WB         = 4,        // ENGINE 2: weight bits (3 or 4)\n"
     "    parameter TW         = ENGINE == 2 ? 23 : 18   // threshold lane: {dir, T}\n"),
    ("    wire [P*18-1:0] t_rdata;", "    wire [P*TW-1:0] t_rdata;"),
    ("    wire [17:0] t_wdata0, t_wdata1;", "    wire [TW-1:0] t_wdata0, t_wdata1;"),
    (".LANE_BITS(18)) u_thr0", ".LANE_BITS(TW)) u_thr0"),
    (".LANE_BITS(18)) u_thr1", ".LANE_BITS(TW)) u_thr1"),
    ("t_rdata[0 +: H*18]", "t_rdata[0 +: H*TW]"),
    ("t_rdata[H*18 +: H*18]", "t_rdata[H*TW +: H*TW]"),
    ("cpsnn_vgg_fetcher #(.ADDR_WIDTH(ADDR_WIDTH), .P(P)) u_fetch", "cpsnn_vgg_fetcher #(.ADDR_WIDTH(ADDR_WIDTH), .P(P), .TW(TW)) u_fetch"),
])
# third engine branch: the ld instantiation with the int module and WB
s = open(f"{root}/rtl/cpsnn_vgg_core.v").read()
m = re.search(r"    generate if \(ENGINE == 1\) begin : eng_ld\n(    cpsnn_vgg_engine_ld #\(\.ACT_ADDR\(ACT_ADDR\), \.P\(P\)\) u_eng \(.*?\);\n)", s, re.S)
inst = m.group(1).replace("cpsnn_vgg_engine_ld #(.ACT_ADDR(ACT_ADDR), .P(P))", "cpsnn_vgg_engine_int #(.ACT_ADDR(ACT_ADDR), .P(P), .WB(WB))")
s = s.replace("    generate if (ENGINE == 1) begin : eng_ld\n",
              "    generate if (ENGINE == 2) begin : eng_int\n" + inst + "    end else if (ENGINE == 1) begin : eng_ld\n", 1)
open(f"{root}/rtl/cpsnn_vgg_core.v", "w").write(s)

sub(f"{root}/rtl/cpsnn_vgg_fetcher.v", [
    ("    parameter P          = 32\n) (", "    parameter P          = 32,\n    parameter TW         = 18          // threshold lane {dir, T[TW-2:0]}\n) ("),
    ("    output reg  [17:0]           t_wdata0, t_wdata1,", "    output reg  [TW-1:0]         t_wdata0, t_wdata1,"),
    ("t_wdata0 <= {beat_data0[31], beat_data0[16:0]};", "t_wdata0 <= {beat_data0[31], beat_data0[TW-2:0]};"),
    ("t_wdata1 <= {beat_data1[31], beat_data1[16:0]};", "t_wdata1 <= {beat_data1[31], beat_data1[TW-2:0]};"),
])
sub(f"{root}/rtl/cpsnn_vgg_axil_top.v", [
    ("    parameter ENGINE           = 0      // 0: gate streams, 1: level-domain evaluation engine (cpsnn_vgg_engine_ld)\n",
     "    parameter ENGINE           = 0,     // 0: gate streams, 1: level-domain evaluation engine (cpsnn_vgg_engine_ld),\n"
     "                                        // 2: INTn weight engine (cpsnn_vgg_engine_int)\n"
     "    parameter WB               = 4      // ENGINE 2: weight bits\n"),
    (".P(P), .ENGINE(ENGINE)) u_core", ".P(P), .ENGINE(ENGINE), .WB(WB)) u_core"),
])
sub(f"{root}/sim/tb_vgg_top.v", [
    ("`ifndef FIX_ENGINE\n`define FIX_ENGINE 0\n`endif\n", "`ifndef FIX_ENGINE\n`define FIX_ENGINE 0\n`endif\n`ifndef FIX_WB\n`define FIX_WB 4\n`endif\n"),
    ("cpsnn_vgg_axil_top #(.BATCH(B), .ENGINE(`FIX_ENGINE)) dut", "cpsnn_vgg_axil_top #(.BATCH(B), .ENGINE(`FIX_ENGINE), .WB(`FIX_WB)) dut"),
])
print("patched", root)
