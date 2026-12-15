"""Per-layer throughput model of the VGG16 accelerator versus stream length L (rebuttal plan A).

Per output block (layer, ob) of a batch of B images, the engine computes for B * positions * n_ib tiles of L clocks
(positions: the layer's input map, x4 sub-positions where it pools, as in the engine's counters), plus a fixed
preamble / drain; meanwhile the fetcher streams the NEXT block's packet into the other buffer half.  Block time =
max(compute, fetch of the next packet).  Packet bytes do not depend on L (one 4-bit code / weight per synapse).
The DDR rate (bytes per clock, both HP ports together) is the one free parameter, fitted so that L = 16 gives the
board-measured 770,131 cycles per image (VGG16 v7b, 185.50 img/s at 142.857 MHz).  The same model gives every engine
(gate, ld, INT4, INT3): they share the schedule, the packets and the cycle count (775,130..775,133 in simulation).
    python roofline_L.py --hw <hw dir> --model <any exported model dir> --out <csv>
"""
import argparse, os, sys, json
p = argparse.ArgumentParser()
p.add_argument("--hw", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=2)
a = p.parse_args()
sys.path.insert(0, os.path.join(a.hw, "tools"))
import numpy as np
from pack_model import load_model, plan
cfg, layers = load_model(a.model)
plans, _ = plan(cfg, layers, a.batch)
B, LEAD, DRAIN = a.batch, 5, 61
F = 142.857e6
BOARD = 770131                      # cycles / image measured on board at L = 16


def model(Ls, bw):
    """Cycles per image; Ls[li] = input stream length of layer li (tile = L clocks); bw in bytes / clock."""
    tot, comp_only, rows = 0.0, 0.0, []
    flat = []
    for li, pl in enumerate(plans):
        pos = pl["hw"] * pl["hw"]                    # input positions (pooling layers walk 4 sub-positions each)
        c = B * pos * pl["n_ib"] * Ls[li] + (Ls[li] + LEAD) + DRAIN
        for ob in range(pl["n_ob"]):
            flat.append((li, c, pl["pkt"]))
    for k, (li, c, pkt) in enumerate(flat):
        nxt = flat[(k + 1) % len(flat)][2]           # the next block's packet streams meanwhile
        t = max(c, nxt / bw)
        tot += t; comp_only += c
        rows.append((li, c, nxt / bw))
    return tot / B, comp_only / B, rows


# fit the DDR rate at L = 16
lo, hi = 1.0, 64.0
for _ in range(60):
    mid = (lo + hi) / 2
    if model([16] * 16, mid)[0] > BOARD: lo = mid
    else: hi = mid
bw = hi
cyc16, comp16, _ = model([16] * 16, bw)
print(f"fitted DDR rate {bw:.2f} B/clk = {bw * F / 1e6:.0f} MB/s  (L=16: model {cyc16:.0f}, compute-only {comp16:.0f} cyc/img)")
pk = sum(pl["pkt"] * pl["n_ob"] for pl in plans) / B
print(f"packet bytes per image {pk / 1e6:.3f} MB; pure-DDR bound {pk / bw:.0f} cyc/img")
cfgs = {4: [16] + [4] * 15, 8: [16] + [8] * 15, 12: [16] + [12] * 15, 16: [16] * 16, 20: [20] * 16, 24: [24] * 16,
        28: [28] * 16, 32: [32] * 16}
out = []
for L, Ls in cfgs.items():
    cyc, comp, rows = model(Ls, bw)
    ddr_layers = sorted({li for li, c, f in rows if f > c})
    out.append(dict(L=L, config=("I16_%d" % L) if Ls[0] != Ls[1] else "U%d" % L, cycles_per_img=round(cyc),
                    compute_only=round(comp), img_s=F / cyc, img_s_compute_only=F / comp, speedup_vs_L16=cyc16 / cyc,
                    ddr_bound_share=1 - comp / cyc if cyc > comp else 0.0, ddr_bound_layers=" ".join(plans[i]["name"] for i in ddr_layers)))
    o = out[-1]
    print(f"L={L:2d} {o['config']:7s} {o['cycles_per_img']:8d} cyc/img  {o['img_s']:6.1f} img/s  (compute-only {o['img_s_compute_only']:6.1f})"
          f"  x{o['speedup_vs_L16']:.2f}  stall {100 * o['ddr_bound_share']:4.1f}%  DDR-bound: {o['ddr_bound_layers']}")
import csv
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
json.dump(dict(ddr_bytes_per_clk=bw, ddr_MBps=bw * F / 1e6, packet_MB_per_img=pk / 1e6,
               layers=[dict(name=pl["name"], hw=pl["hw"], n_ib=pl["n_ib"], n_ob=pl["n_ob"], pkt=pl["pkt"]) for pl in plans]),
          open(a.out.replace(".csv", ".json"), "w"), indent=1)
