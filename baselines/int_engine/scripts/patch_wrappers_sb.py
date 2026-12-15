"""Add ENGINE = 3 (cpsnn_vgg_engine_sb, parameters NCOPY / PCK / ZREG) to the already patched core / top / testbench /
OOC script / file list of hw/.  ENGINE 0..2 elaborate exactly as before."""
import re, sys
root = sys.argv[1]
def sub(path, pairs):
    s = open(path).read()
    assert "ENGINE == 3" not in s and "NCOPY" not in s, f"{path} already patched"
    for a, b in pairs:
        assert s.count(a) == 1, (path, a)
        s = s.replace(a, b)
    open(path, "w").write(s)
c = f"{root}/rtl/cpsnn_vgg_core.v"
s = open(c).read()
m = re.search(r"    end else begin : eng_stream\n(    cpsnn_vgg_engine #\(\.ACT_ADDR\(ACT_ADDR\), \.P\(P\)\) u_eng \(.*?\);\n)", s, re.S)
inst = m.group(1).replace("cpsnn_vgg_engine #(.ACT_ADDR(ACT_ADDR), .P(P))",
                          "cpsnn_vgg_engine_sb #(.ACT_ADDR(ACT_ADDR), .P(P), .NCOPY(NCOPY), .PCK(PCK), .ZREG(ZREG))")
sub(c, [("    parameter WB         = 4,        // ENGINE 2: weight bits (3 or 4)\n",
         "    parameter WB         = 4,        // ENGINE 2: weight bits (3 or 4)\n"
         "    parameter NCOPY      = 1,        // ENGINE 3: B2S copies\n"
         "    parameter PCK        = 2,        // ENGINE 3: row-pair popcount (0 project, 2 compressor tree)\n"
         "    parameter ZREG       = 0,        // ENGINE 3: LUTRAM output register\n"),
        ("    generate if (ENGINE == 2) begin : eng_int\n",
         "    generate if (ENGINE == 3) begin : eng_sb\n" + inst + "    end else if (ENGINE == 2) begin : eng_int\n")])
sub(f"{root}/rtl/cpsnn_vgg_axil_top.v", [
    ("    parameter WB               = 4      // ENGINE 2: weight bits\n",
     "    parameter WB               = 4,     // ENGINE 2: weight bits\n"
     "    parameter NCOPY            = 1,     // ENGINE 3 (cpsnn_vgg_engine_sb): B2S copies\n"
     "    parameter PCK              = 2,     // ENGINE 3: row-pair popcount\n"
     "    parameter ZREG             = 0      // ENGINE 3: LUTRAM output register\n"),
    (".ENGINE(ENGINE), .WB(WB)) u_core", ".ENGINE(ENGINE), .WB(WB), .NCOPY(NCOPY), .PCK(PCK), .ZREG(ZREG)) u_core")])
sub(f"{root}/sim/tb_vgg_top.v", [
    ("`ifndef FIX_WB\n`define FIX_WB 4\n`endif\n",
     "`ifndef FIX_WB\n`define FIX_WB 4\n`endif\n`ifndef SB_NCOPY\n`define SB_NCOPY 1\n`endif\n"
     "`ifndef SB_PCK\n`define SB_PCK 2\n`endif\n`ifndef SB_ZREG\n`define SB_ZREG 0\n`endif\n`ifdef SB_ENGINE\n`undef FIX_ENGINE\n`define FIX_ENGINE 3\n`endif\n"),
    (".ENGINE(`FIX_ENGINE), .WB(`FIX_WB)) dut", ".ENGINE(`FIX_ENGINE), .WB(`FIX_WB), .NCOPY(`SB_NCOPY), .PCK(`SB_PCK), .ZREG(`SB_ZREG)) dut")])
t = f"{root}/fpga/microzed/synth_ooc.tcl"
s = open(t).read()
a = "} else {\n    set need [expr {$rows * 256}]"
assert s.count(a) == 1
s = s.replace(a, "} elseif {$engine == 3} {\n    # shared-B2S gate engine: the LUTRAM array (86 RAM32M per row pair)\n"
              "    set need [expr {$rows / 2 * 86}]\n"
              "    set eng_z [llength [get_cells -quiet -hierarchical -filter {REF_NAME == RAM32M && NAME =~ *u_eng*u_pair*}]]\n" + a)
open(t, "w").write(s)
f = f"{root}/fpga/vgg_axil_top.f"
s = open(f).read()
assert "engine_sb" not in s
s = s.replace("rtl/cpsnn_vgg_engine.v\n", "rtl/cpsnn_vgg_engine.v\nrtl/tern_add.v\nrtl/popcount_ct.v\nrtl/cpsnn_gate_pair_ct.v\nrtl/cpsnn_vgg_engine_sb.v\n")
open(f, "w").write(s)
print("patched", root)
