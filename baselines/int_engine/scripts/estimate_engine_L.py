"""Plan A: whole-accelerator LUT estimate versus stream length L, at the SAME throughput for every engine (they share
the schedule, packets and cycle count; img/s from roofline_L.csv).

  accelerator(L) = array(L) + engine periphery(L) + core outside the engine          (LUT, P = 32, 142.857 MHz)

  array(L)      gate: LUTRAM synapses + popcount, independent of L (unit sweep: 5504 + 6976 at every L); the routed
                engine at L = 16 has 5504 + 8480 (it uses the original popcount, not the compressor tree), so the
                engine value 13,984 is used at every L.  INT: lut_syn + lut_red of the bit-parallel unit at L
                (neuron_unit_compare sweep8_L.csv), x the engine / unit ratio at L = 16 (INT4 1.012, INT3 1.007),
                x (256/L) / ceil(256/L) (the unit has ceil(256/L) lanes, i.e. slightly more throughput at L = 12, 20..28).
  B2S (gate)    the routed engine replicates the de Bruijn state and the 256 B2S comparators in each of its 16 row pairs
                (timing); 8,338 LUT at L = 16 = 4,096 comparators x ~2 LUT + ~150 for the activation window.
                Comparator s < m on K = clog2(L) and K + 1 bits: 2K + 1 inputs -> 1 LUT for L = 4 (K = 2), 2 LUT for
                K = 3..5 (as at L = 16).  "shared" variant: one copy for all rows = the unit's measured activation-
                encoding LUTs (timing at 142.857 MHz NOT verified; the project replicated it to close 125 MHz).
  periphery     measured at L = 16 (eng_part.tcl): accumulator scaled by the unit's accumulator LUT ratio
                lut_acc(L) / lut_acc(16); thresholds, pooling / writer, readout, address / control unchanged
                (the thresholds are serial: L beats per position, never more than the position's n_ib * L clocks).
  core          measured at L = 16: accelerator minus engine (fetcher, lane memories, activation store, AXI).
Not modelled: BRAM.  The gate buffer must deliver 32 x 256 x 4 / L bits per clock (2,048 at L = 16, 4,096 at 8,
8,192 at 4); at L = 4 that is ~114 RAMB36 at 72 bits wide, beyond the 80 left beside the activation store: L = 4 does
not fit this device in either engine without restructuring the buffer.
"""
import csv, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sweep = list(csv.DictReader(open(os.path.join(ROOT, "..", "neuron_unit_compare", "results", "sweep8_L.csv"))))
U = {(r["unit"], int(r["L"])): r for r in sweep}
roof = {int(r["L"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "roofline_L.csv")))}
acc_int = {}
p = os.path.join(ROOT, "results", "accuracy_L.json")
if os.path.exists(p):
    acc_int = json.load(open(p))

# measured at L = 16 (reports/part/*.csv, reports/ooc_*_P32_20261123_194910)
M = {
    "gate": dict(array=5504 + 8480, b2s=8338, acc=846.5, thr=926.5, pool=655.0, rd=118.5, ctl=342.5, core=27292 - 25211, total=27292),
    "int4": dict(array=9728 + 3648, acc=1409.0, thr=1057.0, pool=731.5, rd=484.5, ctl=385.0, core=19653 - 17443, total=19653),
    "int3": dict(array=5646 + 3232, acc=1409.0, thr=1056.5, pool=718.0, rd=484.5, ctl=376.0, core=15128 - 12922, total=15128),
}
f = lambda r, k: float(r[k])
cal = {"int4": M["int4"]["array"] / (f(U["par4", 16], "lut_syn") + f(U["par4", 16], "lut_red")),
       "int3": M["int3"]["array"] / (f(U["par3", 16], "lut_syn") + f(U["par3", 16], "lut_red"))}
win16 = M["gate"]["b2s"] - 2 * 4096
rows = []
for L in (4, 8, 12, 16, 20, 24, 28, 32):
    K = math.ceil(math.log2(L))
    lut_per_cmp = 1 if 2 * K + 1 <= 6 else 2
    b2s = 16 * 256 * lut_per_cmp + win16
    g = M["gate"]
    gacc = g["acc"] * f(U["gate", L], "lut_acc") / f(U["gate", 16], "lut_acc")
    gp = gacc + g["thr"] + g["pool"] + g["rd"] + g["ctl"]
    gate = g["array"] + b2s + gp + g["core"]
    gate_best = 5504 + 6976 + f(U["gate", L], "lut_enc") + gp + g["core"]       # compressor tree + one shared B2S copy
    r = dict(L=L, config=roof[L]["config"], img_s=float(roof[L]["img_s"]), gate_lut=gate, gate_b2s=b2s, gate_best_lut=gate_best)
    for w in ("int4", "int3"):
        u = U["par" + w[-1], L]
        norm = (256 / L) / math.ceil(256 / L)
        arr = (f(u, "lut_syn") + f(u, "lut_red")) * cal[w] * norm
        m = M[w]
        acc = m["acc"] * f(u, "lut_acc") / f(U["par" + w[-1], 16], "lut_acc")
        r[f"{w}_array"] = arr
        r[f"{w}_lut"] = arr + acc + m["thr"] + m["pool"] + m["rd"] + m["ctl"] + m["core"]
    r["gate_array"] = g["array"]
    for k in ("gate", "gate_best", "int4", "int3"):
        r[f"{k}_img_s_per_kLUT"] = r["img_s"] / (r[f"{k}_lut"] / 1000)
    r["acc_gate"] = float(U["gate", L]["acc_vgg16"])
    for w in ("int4", "int3"):
        r[f"acc_{w}_deploy"] = acc_int.get(f"{w}_{L}")
    rows.append(r)
check = {k: (rows[3][f"{k}_lut"], M[k]["total"]) for k in ("gate", "int4", "int3")}
print("L=16 reconstruction vs measured:", {k: f"{a:.0f} / {b}" for k, (a, b) in check.items()})
out = os.path.join(ROOT, "results", "engine_L_estimate.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'L':>3} {'cfg':7s} {'img/s':>6} | {'gate':>6} {'gate*':>6} {'INT4':>6} {'INT3':>6} kLUT-free LUT | img/s/kLUT gate gate* INT4 INT3 | acc gate INT4 INT3")
for r in rows:
    a4, a3 = r["acc_int4_deploy"], r["acc_int3_deploy"]
    print(f"{r['L']:3d} {r['config']:7s} {r['img_s']:6.1f} | {r['gate_lut']:6.0f} {r['gate_best_lut']:6.0f} {r['int4_lut']:6.0f} {r['int3_lut']:6.0f} |"
          f" {r['gate_img_s_per_kLUT']:5.2f} {r['gate_best_img_s_per_kLUT']:5.2f} {r['int4_img_s_per_kLUT']:5.2f} {r['int3_img_s_per_kLUT']:5.2f} |"
          f" {r['acc_gate']:.2f} {a4 if a4 is None else f'{a4:.2f}'} {a3 if a3 is None else f'{a3:.2f}'}")
