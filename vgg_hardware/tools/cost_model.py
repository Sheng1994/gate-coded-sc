"""Cycle, DDR and memory model of the gate VGG16 accelerator (docs/ARCHITECTURE.md).

Engine: P = 16 output channels x Q = 256 patch lanes per tile, 16 clocks per tile.  Loop per layer:
for ob (16-channel output block): [packet ob+1 fetched from DDR meanwhile] for image in batch: for position:
for ib (256-lane input block).  Activations are 16-channel words (80 bits); input channels are rounded up
to 16 and the patch is ordered (ky, kx, channel) so a 256-lane block is 16 consecutive words.

    python3 tools/cost_model.py [--batch 2] [--mhz 100] [--ddr_eff 0.6]
"""
import argparse, math

CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
P, Q, L = 16, 256, 16
OB_OVERHEAD = 60          # drain + preamble clocks at every output-block boundary


def layers():
    out, c, hw = [], 3, 32
    cfg = CFG + ["OUT"]
    for i, v in enumerate(cfg):
        if v == "M":
            continue
        if v == "OUT":
            out.append(dict(name="OUT", cin=512, cout=16, hw=1, k=1, pool=False)); break
        out.append(dict(name=f"conv{len(out)}", cin=c, cout=v, hw=hw, k=3, pool=cfg[i + 1] == "M"))
        c = v
        if cfg[i + 1] == "M":
            hw //= 2
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--mhz", type=float, default=100.0)
    p.add_argument("--ddr_eff", type=float, default=0.6, help="fraction of one 64-bit beat per clock actually sustained")
    a = p.parse_args()
    B = a.batch
    print(f"{'layer':7s} {'in':>4s} {'hw':>3s} {'out':>4s} {'n_in16':>6s} {'n_ib':>4s} {'n_ob':>4s} {'compute/batch':>13s} {'fetch/batch':>11s} {'bound':>5s} {'util':>5s} {'gate MB':>7s}")
    tot_c = tot_bytes = tot_time = 0
    for e in layers():
        G = max(1, -(-e["cin"] // 16))                      # 16-channel groups
        n_in = G * 16 * e["k"] ** 2
        n_ib = -(-n_in // Q)
        n_ob = -(-e["cout"] // P)
        pos = e["hw"] ** 2
        compute = n_ob * (B * pos * n_ib * L + OB_OVERHEAD)
        pkt = n_ib * 16 * 128 + 16 * 16 * 8                   # bytes per output block
        beats = n_ob * pkt / 8
        fetch = beats / a.ddr_eff
        real = e["cin"] * e["k"] ** 2 * e["cout"] * pos * L * B
        util = real / (compute * P * Q)
        t = max(compute, fetch)
        tot_c += compute; tot_bytes += n_ob * pkt; tot_time += t
        print(f"{e['name']:7s} {e['cin']:4d} {e['hw']:3d} {e['cout']:4d} {n_in:6d} {n_ib:4d} {n_ob:4d} {compute:13,d} {fetch:11,.0f} "
              f"{'DDR' if fetch > compute else 'calc':>5s} {util:5.0%} {n_ob * pkt / 1e6:7.2f}")
    f = a.mhz * 1e6
    print(f"\nbatch {B}: compute {tot_c:,d} clocks = {tot_c / f * 1e3:.1f} ms; gate stream {tot_bytes / 1e6:.2f} MB per batch "
          f"({tot_bytes / B / 1e6:.2f} MB/img); with DDR at {a.ddr_eff:.0%} of a beat/clock, per-block overlap: "
          f"{tot_time / f * 1e3:.1f} ms per batch -> {B * f / tot_time:.1f} img/s; compute-only bound {B * f / tot_c:.1f} img/s")
    # activation memory map (16-level words) for one batch: host input double buffer + three ping-pong regions
    words = lambda c, hw: (-(-c // 16)) * hw * hw
    print(f"\nactivation words per image: input {words(3, 32):,d}, conv1/2 out {words(64, 32):,d}, pool1 {words(64, 16):,d}, "
          f"conv3/4 {words(128, 16):,d}, ...; batch {B}: input x2 slots {2 * B * words(3, 32):,d} + regions "
          f"{B * words(64, 32):,d} + {B * words(128, 16):,d} + {B * words(64, 16):,d} = "
          f"{2 * B * words(3, 32) + B * (words(64, 32) + words(128, 16) + words(64, 16)):,d} words of 80 bits")


if __name__ == "__main__":
    main()
