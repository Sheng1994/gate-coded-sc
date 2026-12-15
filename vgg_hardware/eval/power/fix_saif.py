#!/usr/bin/env python3
"""Make a Verilator SAIF readable by Vivado's read_saif and match its netlist names.

  * header: Vivado wants (DESIGN) right after (DIRECTION); Verilator writes PROGRAM_NAME there;
  * time: the testbench clock is 10 ns, the design runs at 7 ns; every duration is scaled by --scale (0.7) so a
    toggle count over the run becomes the same toggles per clock at 142.857 MHz;
  * hierarchy: Vivado names generate scopes into their parent (cell "eng_ld.u_eng", register "row[3].c3_reg[4]",
    net "row[3].c3[4]"), Verilator makes every generate scope an INSTANCE.  Instances whose name does not start with
    "u_" (module instances in this design all do) are merged into the parent with the prefix "<name>.".

    python3 eval/power/fix_saif.py in.saif out.saif [--scale 0.7] [--wrap system_i/accel/inst]

  * --wrap: nest the dut's contents under these instances, for a full-system checkpoint whose accelerator is
    system_i/accel/inst (read_saif then strips only the testbench's name).
"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 0.7
wrap = sys.argv[sys.argv.index("--wrap") + 1].split("/") if "--wrap" in sys.argv else []
TIME = re.compile(r"\((DURATION|T0|T1|TZ|TX) (\d+)\)")
text = "".join(l for l in open(src) if not l.lstrip().startswith("//"))
text = TIME.sub(lambda m: f"({m.group(1)} {int(int(m.group(2)) * scale)})", text)


def tokens(s):
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in "()":
            yield c
            i += 1
        elif c.isspace():
            i += 1
        elif c == '"':
            j = s.index('"', i + 1)
            yield s[i:j + 1]
            i = j + 1
        else:
            j = i
            while j < n and not s[j].isspace() and s[j] not in "()":
                j += 2 if s[j] == "\\" else 1
            yield s[i:j]
            i = j


def parse(it):
    out = []
    for t in it:
        if t == "(":
            out.append(parse(it))
        elif t == ")":
            return out
        else:
            out.append(t)
    return out


tree = parse(tokens(text))[0]                     # ['SAIFILE', [...], ...]


def esc(name):
    return name if "\\" in name else name.replace("[", "\\[").replace("]", "\\]")


def flatten(inst, prefix=""):
    """inst = ['INSTANCE', name, *items]; returns (nets, child instances) with generate scopes merged."""
    nets, kids = [], []
    for it in inst[2:]:
        if it[0] == "NET":
            for n in it[1:]:
                nets.append([prefix + n[0]] + n[1:])
        elif it[0] == "INSTANCE":
            name = it[1]
            if name.startswith("u_"):
                kids.append(rebuild(it, prefix + esc(name)))
            else:
                sub_nets, sub_kids = flatten(it, prefix + esc(name) + ".")
                nets += sub_nets
                kids += sub_kids
    return nets, kids


def rebuild(inst, name):
    nets, kids = flatten(inst)
    body = [["NET"] + nets] if nets else []
    return ["INSTANCE", name] + body + kids


def emit(node, ind=0):
    if isinstance(node, str):
        return node
    if all(isinstance(x, str) for x in node):
        return "(" + " ".join(node) + ")"
    return "(" + node[0] + (" " + node[1] if len(node) > 1 and isinstance(node[1], str) else "") + "\n" + \
        "\n".join(" " * (ind + 1) + emit(x, ind + 1) for x in node[(2 if len(node) > 1 and isinstance(node[1], str) else 1):]) + ")"


head = {x[0]: x for x in tree[1:] if isinstance(x, list) and x[0] != "INSTANCE"}
top = next(x for x in tree[1:] if isinstance(x, list) and x[0] == "INSTANCE")
kids = []
for it in top[2:]:
    if it[0] != "INSTANCE":
        continue
    if it[1] == "dut" and wrap:
        node = rebuild(it, wrap[-1])
        for name in reversed(wrap[:-1]):
            node = ["INSTANCE", name, node]
        kids.append(node)
    elif it[1].startswith("u_") or it[1] == "dut":
        kids.append(rebuild(it, it[1]))
tb = ["INSTANCE", top[1]] + [it for it in top[2:] if it[0] == "NET"] + kids
with open(dst, "w") as f:
    f.write("(SAIFILE\n(SAIFVERSION \"2.0\")\n(DIRECTION \"backward\")\n(DESIGN )\n(DATE \"\")\n(VENDOR \"Verilator\")\n"
            "(PROGRAM_NAME \"verilated_saif\")\n(VERSION \"5.050\")\n(DIVIDER / )\n(TIMESCALE 1 ps)\n")
    f.write(emit(head["DURATION"]) + "\n")
    f.write(emit(tb) + "\n)\n")
print("wrote", dst)
