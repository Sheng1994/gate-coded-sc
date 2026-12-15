"""Cycle / DDR / area model of vgg_hardware v7b with a stream length per layer (the throughput and area axes of the
per-layer stream-length study).

Engine (docs/ARCHITECTURE.md section 0): P = 32 output channels x Q = 256 lanes per tile; loop per layer
for ob: [packet ob+1 fetched meanwhile over HP0 + HP2] for image in batch B: for position: for ib (256-lane block).
A tile of layer li runs Ls[li] clocks (its input stream length).  Two floors keep a tile from getting shorter:
  * gate load: the next tile's 16 truth-table words are written into the idle LUTRAM slot at W words per clock
    (v7b: W = 1), so a tile lasts at least 16 / W clocks;
  * thresholds: each of the P serial threshold units compares Ls[li + 1] thresholds, one per clock, per output
    position; it overlaps the next position's n_ib tiles, so a position lasts at least Ls[li + 1] clocks.
    With T thresholds per clock (T = 1 now) that floor is Ls[li + 1] / T.
Per output block the engine takes max(compute, packet fetch of the next block); the packet is n_ib x 16 x P x 8 bytes
of gates plus P x Ls[li + 1] x 8 bytes of thresholds (v7b: 16 threshold beats per channel).

Area (per engine, in the v7b structure; only what depends on the lengths): the de Bruijn register and the P x 64
B2S comparator copies are log2(Lmax) bits wide, activation words are 16 x ceil(log2(Lmax + 1)) bits, the APC /
count registers ceil(log2(4608 Lmax + 1)) bits, and a threshold buffer holds Lmax thresholds per channel.  Gates, the
popcount tree and the lane memories do not depend on L.  Lanes at fixed throughput: how many P x Q lanes a
compute-bound engine needs to reach the same img/s as the all-16 network.

    ../.venv/bin/python experiments/vgg_stream_length_cost.py                        # all 16, calibration vs board
    ../.venv/bin/python experiments/vgg_stream_length_cost.py --Ls 8,16,...          # 16 values: inputs of conv0..OUT
"""
import argparse
import math

CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
NAMES = [f"conv{i}" for i in range(13)] + ["fc1", "fc2", "OUT"]
P, Q = 32, 256
MHZ = 142.857
BOARD_CYCLES_PER_IMG = 770_130                    # v7b board run, 1,000 images (docs/STATUS.md)
SIM_CYCLES_PER_IMG = 775_133


def layers(P=P):
    out, c, hw = [], 3, 32
    for i, v in enumerate(CFG):
        if v == "M":
            continue
        pool = i + 1 < len(CFG) and CFG[i + 1] == "M"
        out.append(dict(name=f"conv{len(out)}", cin=c, cout=v, hw=hw, one=False))
        c = v
        if pool:
            hw //= 2
    out += [dict(name="fc1", cin=512, cout=512, hw=1, one=True), dict(name="fc2", cin=512, cout=512, hw=1, one=True),
            dict(name="OUT", cin=512, cout=10, hw=1, one=True)]
    for e in out:
        n_in16 = -(-e["cin"] // 16) * 16 * (1 if e["one"] else 9)
        e["n_ib"] = -(-n_in16 // Q)
        e["n_ob"] = -(-e["cout"] // P)
        e["macs"] = e["cin"] * (1 if e["one"] else 9) * e["cout"] * e["hw"] ** 2
    return out


def model(Ls, B=2, W=1, T=1, ddr_bytes_per_clk=15.8, ob_overhead=60, mhz=MHZ, gate_bits=4, P=P):
    """Per-layer and total cycles per image.  Ls: 16 stream lengths (inputs of conv0..fc2, OUT).  gate_bits: bits per
    stored gate in DDR and the gate buffer (v7b: 4, the truth table); a smaller gate set stores a ceil(log2 n)-bit code
    that a decoder expands to the truth table before the LUTRAM, so the gate part of a packet scales by gate_bits / 4."""
    rows, tot = [], 0.0
    for li, e in enumerate(layers(P)):
        L_in = Ls[li]
        L_out = Ls[li + 1] if li + 1 < len(Ls) else 0                               # OUT: argmax, no thresholds
        tile = max(L_in, 16 / W)
        pos_time = max(e["n_ib"] * tile, L_out / T)
        compute = e["n_ob"] * (B * e["hw"] ** 2 * pos_time + ob_overhead)
        pkt = e["n_ib"] * 16 * P * 8 * gate_bits / 4 + P * max(L_out, 16) * 8
        fetch = e["n_ob"] * pkt / ddr_bytes_per_clk
        t = max(compute, fetch)
        rows.append(dict(name=e["name"], L=L_in, compute=compute / B, fetch=fetch / B, cycles=t / B,
                         bound="DDR" if fetch > compute else "calc", bytes=e["n_ob"] * pkt / B,
                         bitops=e["macs"] * L_in))
        tot += t / B
    return dict(rows=rows, cycles=tot, img_s=mhz * 1e6 / tot, bitops=sum(r["bitops"] for r in rows),
                ddr_mb=sum(r["bytes"] for r in rows) / 1e6)


def area(Ls):
    """Width-dependent parts of the engine, in bits of state / comparator width, for the longest stream used."""
    Lmax = max(Ls)
    return dict(Lmax=Lmax, sbits=int(math.log2(Lmax)), act_bits=16 * math.ceil(math.log2(Lmax + 1)),
                count_bits=math.ceil(math.log2(4608 * Lmax + 1)), thr_per_ch=Lmax,
                b2s_comparator_bits=P * 64 * int(math.log2(Lmax)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", default=",".join(["16"] * 16))
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--W", type=float, default=1, help="gate words written per clock (v7b: 1)")
    ap.add_argument("--T", type=float, default=1, help="thresholds compared per clock per unit (v7b: 1)")
    ap.add_argument("--gate_bits", type=int, default=4)
    ap.add_argument("--ddr", type=float, default=15.8, help="sustained DDR bytes per clock over both ports (fit to the board run; peak 16)")
    a = ap.parse_args()
    Ls = [int(v) for v in a.Ls.split(",")]
    assert len(Ls) == 16
    r = model(Ls, a.B, a.W, a.T, a.ddr, gate_bits=a.gate_bits)
    print(f"{'layer':6s} {'L':>3s} {'compute':>10s} {'fetch':>10s} {'cycles':>10s} {'bound':>5s}")
    for x in r["rows"]:
        print(f"{x['name']:6s} {x['L']:3d} {x['compute']:10,.0f} {x['fetch']:10,.0f} {x['cycles']:10,.0f} {x['bound']:>5s}")
    print(f"total {r['cycles']:,.0f} cycles/img -> {r['img_s']:.1f} img/s at {MHZ} MHz; DDR {r['ddr_mb']:.2f} MB/img; "
          f"board all-16 {BOARD_CYCLES_PER_IMG:,} (sim {SIM_CYCLES_PER_IMG:,})")
    print("area terms:", area(Ls))


if __name__ == "__main__":
    main()
