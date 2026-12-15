"""Plan A, power: whole-accelerator PL power and energy per image versus L, anchored on the L = 16 SAIF estimates
(Vivado report_power with Verilator switching activity of one batch, reports/power_*/power.rpt).

Split of the L = 16 SAIF power (W) (best-case gate: its own SAIF run, NCOPY 1 + compressor tree, 1.155 W):
  gate engine 0.896 = 16 gate pairs 0.583 (by hierarchy) + rest 0.313, the rest split between the B2S copies / window
                      and the periphery by their LUT + FF counts (eng_part.tcl): B2S 0.654, periphery 0.346;
  INT engines (one flat module) split between array (lanes + tree) and periphery by LUT + FF counts:
                      INT4 array 0.668, INT3 array 0.608;
  outside the engine: gate buffer (u_gates0/1), activation store (u_act), the rest of the core, device static.
Scaling with L:
  array        x unit dynamic power(L) / unit dynamic power(16) (neuron_unit_compare sweep8_L.csv, same throughput);
  B2S copies   x comparator LUTs(L) / comparator LUTs(16) (estimate_engine_L.py model);
  gate buffer  x 16 / L (bits read per clock: 32 x 256 x 4 / L);  activation store x (256 / L) * AB / 80 (bits per clock);
  periphery, rest of the core, static: unchanged.
Energy per image = static and fixed parts x total time + L-dependent dynamic parts x compute time (the engine idles
while it waits for packets; roofline_L.csv), PL only (no PS, DDR, board).  An estimate, not a measurement.
"""
import csv, math, os
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
U = {(r["unit"], int(r["L"])): r for r in csv.DictReader(open(os.path.join(ROOT, "..", "neuron_unit_compare", "results", "sweep8_L.csv")))}
R = {int(r["L"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "roofline_L.csv")))}
E = {int(r["L"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "engine_L_estimate.csv")))}
F = 142.857e6
# L = 16 SAIF (W): total, static, engine, u_act, u_gates0+1, rest of core+top
S = {"gate": dict(total=1.557, static=0.141, engine=0.896, act=0.175, gbuf=0.235),
     "int4": dict(total=1.044, static=0.128, engine=0.430, act=0.177, gbuf=0.236),
     "int3": dict(total=0.911, static=0.125, engine=0.315, act=0.175, gbuf=0.232)}
for s in S.values():
    s["rest"] = s["total"] - s["static"] - s["engine"] - s["act"] - s["gbuf"]
pairs = 0.583
b2s_share = (8338 + 2891) / (8338 + 2891 + 2889 + 3064)
arr_share = {"int4": (13376 + 5120 + 1984) / (17443 + 13217), "int3": (8878 + 4096 + 1824) / (12922 + 11428)}
unit = {"gate": "gate", "int4": "par4", "int3": "par3"}
rows = []
for L in (4, 8, 12, 16, 20, 24, 28, 32):
    AB = math.ceil(math.log2(L + 1))
    cyc, comp = float(R[L]["cycles_per_img"]), float(R[L]["compute_only"])
    r = dict(L=L, config=R[L]["config"], img_s=float(R[L]["img_s"]))
    for d, s in S.items():
        ur = float(U[unit[d], L]["dyn_w"]) / float(U[unit[d], 16]["dyn_w"])
        if d == "gate":
            rest = s["engine"] - pairs
            arr = pairs * ur
            b2s = rest * b2s_share * float(E[L]["gate_b2s"]) / float(E[16]["gate_b2s"])
            per = rest * (1 - b2s_share)
        else:
            arr = s["engine"] * arr_share[d] * ur
            b2s = 0.0
            per = s["engine"] * (1 - arr_share[d])
        gbuf = s["gbuf"] * 16 / L
        act = s["act"] * (256 / L) * AB / 80
        dyn_var = arr + b2s + gbuf + act                      # active while computing
        fixed = s["static"] + s["rest"] + per                 # always on
        p_busy = dyn_var + fixed
        e_mj = (fixed * cyc + dyn_var * comp) / F * 1e3
        r.update({f"{d}_W": p_busy, f"{d}_engine_W": arr + b2s + per, f"{d}_mJ_per_img": e_mj})
        if d == "gate":   # best case (NCOPY 1, compressor tree), anchored on its own L = 16 SAIF run (power_gate_sb):
            #   total 1.155, static 0.131, engine 0.498 = 16 pairs 0.374 + one B2S copy + periphery (periphery as gate)
            gb = dict(total=1.155, static=0.131, engine=0.498, act=0.179, gbuf=0.232, pairs=0.374)
            per_b = per
            b2s16 = gb["engine"] - gb["pairs"] - per_b
            arr_b = gb["pairs"] * ur
            b2s_b = b2s16 * float(E[L]["gate_b2s"]) / float(E[16]["gate_b2s"])
            rest_b = gb["total"] - gb["static"] - gb["engine"] - gb["act"] - gb["gbuf"]
            dv = arr_b + b2s_b + gb["gbuf"] * 16 / L + gb["act"] * (256 / L) * AB / 80
            fx = gb["static"] + rest_b + per_b
            r.update(gate_best_W=dv + fx, gate_best_engine_W=arr_b + b2s_b + per_b,
                     gate_best_mJ_per_img=(fx * cyc + dv * comp) / F * 1e3)
    rows.append(r)
chk = {d: round(rows[3][f"{d}_W"], 3) for d in S}
print("L=16 reconstruction (busy power) :", chk, " SAIF:", {d: s["total"] for d, s in S.items()})
with open(os.path.join(ROOT, "results", "power_L_estimate.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'L':>3} {'img/s':>6} | PL W gate gate* INT4 INT3 | engine W gate gate* INT4 INT3 | mJ/img gate gate* INT4 INT3")
for r in rows:
    print(f"{r['L']:3d} {r['img_s']:6.1f} | {r['gate_W']:.3f} {r['gate_best_W']:.3f} {r['int4_W']:.3f} {r['int3_W']:.3f} | "
          f"{r['gate_engine_W']:.3f} {r['gate_best_engine_W']:.3f} {r['int4_engine_W']:.3f} {r['int3_engine_W']:.3f} | "
          f"{r['gate_mJ_per_img']:.2f} {r['gate_best_mJ_per_img']:.2f} {r['int4_mJ_per_img']:.2f} {r['int3_mJ_per_img']:.2f}")
