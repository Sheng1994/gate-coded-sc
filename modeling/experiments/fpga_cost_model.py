"""Cycle and resource model of the bit-serial CPSNN accelerator on a MicroZed 7020 (xc7z020clg400-1).
See docs/stage12_fpga_accelerator.md.  Reads the two completed models; numpy only; runs in about a second.

    .venv/bin/python experiments/fpga_cost_model.py                      # the proposed configuration
    .venv/bin/python experiments/fpga_cost_model.py --fc_p 16 --fc_q 128 --c1_pos 8 --c3_pos 1 --mhz 100

Per-lane costs are from yosys `synth_xilinx -family xc7` of one behavioural gate row (Q = 128 and 150 lanes:
4-bit truth table in ping-pong registers, z = TT[{X,R}], popcount, accumulator), not from Vivado.
Everything outside the lanes is an estimate and is marked as such.
"""
import argparse
import json
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = 16
Z7020 = {"LUT": 53200, "FF": 106400, "BRAM36": 140, "DSP": 220}
LUT_PER_LANE = 3.3            # yosys: 422 LUT / 128 lanes, 488 / 150
FF_PER_LANE_PINGPONG = 9.1    # 8 truth-table bits (active + shadow) + registered z  (FC engine)
FF_PER_LANE_STATIC = 5        # 4 truth-table bits + registered z  (conv engines: gates never change)
CONST_GATES = {0, 5, 10, 15}  # FALSE, Y, ~Y, TRUE: 16-clock count does not depend on the input


def hexgates(path):
    return np.array([[int(c, 16) for c in s.strip()] for s in open(path) if s.strip()], dtype=np.uint8)


def layers():
    out = []
    mlp = os.path.join(ROOT, "completed_cpsnn_mlp", "model")
    for i, (nin, nout) in enumerate(((784, 256), (256, 10))):
        out.append(dict(net="MLP", name=f"L{i}", type="fc", n_in=nin, n_out=nout, positions=1,
                        gates=hexgates(os.path.join(mlp, f"layer{i}_gates.hex"))))
    le = os.path.join(ROOT, "completed_cpsnn_lenet5", "model")
    cfg = json.load(open(os.path.join(le, "network.json")))
    for e in cfg["layers"]:
        pos = {"C1": 28 * 28, "C3": 10 * 10}.get(e["name"], 1)
        out.append(dict(net="LeNet", name=e["name"], type=e["type"], n_in=e["n_in"], n_out=e["n_out"],
                        positions=pos, gates=hexgates(os.path.join(le, e["gate_file"]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fc_p", type=int, default=16, help="FC engine: neurons per tile")
    p.add_argument("--fc_q", type=int, default=128, help="FC engine: inputs per tile")
    p.add_argument("--c1_pos", type=int, default=8, help="C1 engine: output positions per tile (2x4 block)")
    p.add_argument("--c3_pos", type=int, default=1, help="C3 engine: output positions per tile")
    p.add_argument("--mhz", type=float, default=100.0, help="PL clock; the board's FSBL fixes FCLK0 at 100 MHz")
    a = p.parse_args()
    P, Q = a.fc_p, a.fc_q

    print(f"{'net':5s} {'layer':5s} {'gate cfgs':>9s} {'gate bits':>9s} {'const %':>7s} {'syn-clk/img':>12s} "
          f"{'engine':6s} {'cycles':>7s} {'lane util':>9s}")
    cyc, fc_gate_bits = {}, 0
    for e in layers():
        g = e["gates"]
        n_cfg, sc = g.size, g.size * e["positions"] * L
        const = np.isin(g, list(CONST_GATES)).mean()
        if e["type"] == "fc":
            eng, lanes = "FC", P * Q
            c = math.ceil(e["n_out"] / P) * math.ceil(e["n_in"] / Q) * L
            fc_gate_bits += n_cfg * 4
        elif e["name"] == "C1":
            eng, lanes = "C1", a.c1_pos * n_cfg
            c = math.ceil(e["positions"] / a.c1_pos) * L
        else:
            eng, lanes = "C3", a.c3_pos * n_cfg
            c = math.ceil(e["positions"] / a.c3_pos) * L
        c += L                                                    # last tile's serial threshold drain
        cyc[(e["net"], e["name"])] = (eng, c)
        print(f"{e['net']:5s} {e['name']:5s} {n_cfg:9,d} {n_cfg * 4:9,d} {100 * const:6.1f}% {sc:12,d} "
              f"{eng:6s} {c:7,d} {sc / (c * lanes):8.0%}")

    mlp_cycles = sum(c for (n, _), (_, c) in cyc.items() if n == "MLP")
    stage = {"C1": 0, "C3": 0, "FC": 0}
    for (n, _), (eng, c) in cyc.items():
        if n == "LeNet":
            stage[eng] += c
    ii, lat = max(stage.values()), sum(stage.values())
    f = a.mhz * 1e6
    print(f"\nclock {a.mhz:.0f} MHz")
    print(f"MLP   : one FC engine, layers in sequence: {mlp_cycles:,d} cycles  "
          f"-> {mlp_cycles / f * 1e6:.1f} us, {f / mlp_cycles:,.0f} img/s")
    print(f"LeNet : 3-stage image pipeline C1 | C3 | FC = {stage['C1']:,d} | {stage['C3']:,d} | {stage['FC']:,d} cycles;"
          f" II {ii:,d} -> {f / ii:,.0f} img/s, latency {lat / f * 1e6:.1f} us")

    lanes = {"FC": P * Q, "C1": a.c1_pos * 150, "C3": a.c3_pos * 2400}
    res = []
    for k in ("C1", "C3", "FC"):
        ff = FF_PER_LANE_PINGPONG if k == "FC" else FF_PER_LANE_STATIC
        res.append((f"{k} lanes x {lanes[k]:,d} (yosys per-lane)", lanes[k] * LUT_PER_LANE, lanes[k] * ff, 0))
    fc_bram_width = math.ceil(P * Q * 4 / L / 72)               # 72-bit SDP ports to refill one tile in 16 cycles
    fc_bram = max(fc_bram_width, math.ceil(fc_gate_bits / 36864))
    fc_bram = math.ceil(fc_bram / fc_bram_width) * fc_bram_width
    res += [
        ("B2S comparators (estimate)", 2 * (Q + 48 + 150 * a.c3_pos), 0, 0),
        ("serial threshold units x (P + 6*c1_pos + 16*c3_pos) (estimate)",
         9 * (P + 6 * a.c1_pos + 16 * a.c3_pos), 20 * (P + 6 * a.c1_pos + 16 * a.c3_pos), 0),
        ("window gather + pooling, C1/C3 (estimate)", 2500, 3000, 0),
        (f"FC gate store: {fc_gate_bits:,d} bits, both nets resident, {fc_bram_width} x 72-bit wide", 200, 0, fc_bram),
        ("threshold store, 16 x BRAM18 (FC) + registers (conv)", 100, 0, 8),
        ("activation ping-pong buffers + image FIFO (estimate)", 400, 200, 6),
        ("AXI4-Lite slave, control, counters, AXI4 read master (estimate)", 3000, 3500, 2),
    ]
    tot = [sum(r[i] for r in res) for i in (1, 2, 3)]
    print(f"\n{'resource item':66s} {'LUT':>7s} {'FF':>7s} {'BRAM36':>6s}")
    for name, lut, ff, br in res:
        print(f"{name:66s} {lut:7,.0f} {ff:7,.0f} {br:6d}")
    print(f"{'TOTAL':66s} {tot[0]:7,.0f} {tot[1]:7,.0f} {tot[2]:6d}")
    print(f"{'xc7z020 share':66s} {tot[0] / Z7020['LUT']:7.0%} {tot[1] / Z7020['FF']:7.0%} "
          f"{tot[2] / Z7020['BRAM36']:6.0%}   DSP 0")


if __name__ == "__main__":
    main()
