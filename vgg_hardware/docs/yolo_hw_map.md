# YOLOv3-tiny 416 on the CPSNN gate accelerator: hardware map and plan

**Audience.** The engineer who will extend `cpsnn/vgg_hardware` to run darknet YOLOv3-tiny at 416×416, converted post-training into the same gate form. `vgg_hardware` is the gate VGG16 accelerator on the MicroZed 7020, board-verified bit-exact at 142.857 MHz.

**Hard constraint.** The gate, threshold and de Bruijn computation does not change:
- a 4-bit gate code per synapse on (X = [s(t) < m], R = ~s[3]);
- L = 16 clocks per tile;
- exact popcount;
- 16 integer thresholds per channel, 17 activation levels;
- max-pool on levels.

**Sources.** Everything was read from the repository on 2026-09-12. Numbers marked *est.* are estimates. All other numbers come from the RTL rules, the implementation reports, the board logs, or the arithmetic in §2.1.

## Anchor legend

Paths are relative to `/Users/sheng/Downloads/vgg/cpsnn/vgg_hardware/` unless a prefix says otherwise.

| Short name | Path |
|---|---|
| engine.v | rtl/cpsnn_vgg_engine.v |
| core.v | rtl/cpsnn_vgg_core.v |
| act_mem.v | rtl/cpsnn_vgg_act_mem.v |
| lane_mem.v | rtl/cpsnn_lane_mem.v |
| fetcher.v | rtl/cpsnn_vgg_fetcher.v |
| reader.v | rtl/cpsnn_axi4_reader.v |
| axil_top.v | rtl/cpsnn_vgg_axil_top.v |
| regs.vh | rtl/cpsnn_vgg_regs.vh |
| thr.v | rtl/cpsnn_threshold_serial.v |
| gate_row.v, popcount.v, debruijn4.v, quantizer.v | rtl/cpsnn_gate_row.v, rtl/cpsnn_popcount.v, rtl/debruijn4.v, rtl/cpsnn_quantizer.v |
| pack_model.py, cost_model.py | tools/pack_model.py, tools/cost_model.py |
| tb.v, ram_model.v, gen_fixture.py | sim/tb_vgg_top.v, sim/axi4_ram_model.v, sim/gen_fixture.py |
| run.c | sw/cpsnn_vgg_run.c |
| board_run.sh, bd_vgg.tcl | fpga/board_run.sh, fpga/microzed/bd_vgg.tcl |
| ARCH.md, STATUS.md | docs/ARCHITECTURE.md, docs/STATUS.md (both in Chinese) |
| util.rpt, tsum.rpt, paths.rpt | artifacts/reports/microzed_vgg_f142.857143_v5_fetch_20260912_1941/{utilization,timing_summary,timing_paths}.rpt |
| f143.log | build/board_run_converted_f143_1000.log |
| modeling/… | /Users/sheng/Downloads/vgg/cpsnn/modeling/… |
| cfg | modeling/data/darknet/yolov3-tiny.cfg |
| REMOTE_BUILD.md | /Users/sheng/Downloads/vgg/hardware/docs/REMOTE_BUILD.md |

Layer names follow darknet indices, as in cfg: L0 … L22. L1, L3, L5, L7 and L9 are the 2×2/2 pools, L11 is the 2×2/1 pool, L16 and L23 are the yolo layers, L17 and L20 are routes, and L19 is the upsample.

---

## 0. Bottom line

- **The compute fits the engine unchanged.**
  - At batch 1, with native 1×1 layers and G = 24 for L21: 14,990,976 compute clocks + 231 output blocks × 84 clocks = **15.01 M clocks = 105.1 ms = 9.52 fps** at 142.857 MHz.
  - Gate stream: 4,952,064 B per frame. Lane utilisation: 72.5%.
- **What does not fit today:**
  - Geometry: 13·2^k sizes, coordinates above 255, and G = 24.
  - Four layer types: native 1×1 with thresholds, 2×2/1 pool, dual output, and upsample.
  - The linear heads and the pad level.
  - Activation capacity: the image is 173,056 words and L0's pooled output is 43,264 words, against a 24,576-word store.
  - There is no PL-to-DDR write path, and the engine cannot stall inside an output block.
- **Recommendation: architecture B, hybrid (§3.2).**
  - The store grows to 32,768 words, so L4 to L22 run on chip with today's dataflow.
  - Only L0's input (the image) and L2's input (L0's output) stream through DDR. They use 8-row rings behind row-segment barriers.
  - Heads go to DDR as u16 counts.
  - Budget: about **114/140 BRAM36**, +2.5k LUT *est.*, **8.15 MB of DDR traffic per frame**, and **about 105 ms per frame**.

---

## 1. The current design on one page

### 1.1 Dataflow

```
 ARM (Linux, mem=768M)                PL: one clock, FCLK0 = 142.857 MHz
 GP0 AXI-Lite 64 KB ──► axil_top: registers · descriptor table (16 layers x 8 words) · image window · result regs
                           │ pixel {b,g,r} ─► 3 quantizers ─► 1-deep holding reg ─┐
                           │                                                    ▼  (one write port, engine first)
 HP0 64-bit, AR/R only ◄── reader ◄── fetcher ─ gate beats ─► u_gates 1024 x 1024 b    u_act 24,576 x 80 b
   16-beat bursts, <=4 in flight   │          (2 halves = 2 ob packets)   │ 1 row/clk        │ 1 word/clk
                                   └─ threshold beats ─► u_thr 32 x 16 x 18 b                  ▼
             engine: issue (LEAD = 5) ─► shadow g_sh/l_sh ─► swap at t = 15 ─► gact/lact
             ─► 16 rows x 256 lanes: X = [s(t) < m], R = ~s[3], z = g[3 - {X,R}] ─► popcount
             ─► acc 17 b over ib ─► 16 serial thresholds (16 beats) ─► 2x2/2 max on levels ─► act write
             readout layer instead: argmax of counts 0..9 ─► 16-entry result FIFO ─► AXI-Lite
```

### 1.2 Loops and pipelines

**Loop nest** (engine.v:2, 75-93)

```
for ob                      (state machine; engine.v:311-314)
  for image b               (4-bit batch index)
    for yo
      for xo
        for s               (2x2 sub-position; pool layers only)
          for ib            (256-lane input block)
            one 16-clock tile
```

Two copies of the counters walk the same sequence:
- The **issue** copy (engine.v:66-68, 318-325) steps every 16 clocks.
- The **compute** copy (engine.v:70-72, 289-303) steps at t == 15.
- The issue copy runs 21 clocks ahead (LEAD + 16).
- p_* holds the coordinates of the tile that just finished (engine.v:73, 294).

**Issue-to-shadow timing.** A word issued at clock n goes through these stages:
1. Stage A registers (engine.v:112-117).
2. Stage B, combinational: yy/xx, plane, address (engine.v:118-128). Its result is registered inside act_mem, one register per bank (act_mem.v:29-34).
3. BRAM read, then the output register (act_mem.v:35, 39-43). The data is valid at n+4.
4. The shadow slot is written on edge n+5 by the one-hot `sh_we`, which is decoded from v_d3/w_d3 (engine.v:130-151).

The gate row follows the same path. Its address is {half, ib[4:0], w} (engine.v:129), and it passes through core.v:108 and 129-132.

The swap happens at t == 15 (engine.v:136, 152-155). Tile k's last word lands on the same edge that swaps tile k in. So **LEAD = 5 must equal the delay-chain depth exactly (zero slack)** (engine.v:18, 143-151, 287). Any added address stage must lengthen the v_d/w_d/ok_d/sh_we chains and the gate address by the same amount.

**Compute**
- **de Bruijn source:** 16 copies of s(t), each held in reset while `run` is low (engine.v:160-183; debruijn4.v:4-21).
- **B2S:** X = s(t) < level (engine.v:176).
- **Gate row:** z is registered (gate_row.v:18-23), then a 3-stage popcount follows (popcount.v:1-5). The result is a 9-bit rowcount, 4 clocks after x.
- **Accumulation:** acc and tile_count are 17 bits (engine.v:185-200).
- **Thresholds:** 16 serial units, each counting passes over 16 beats. They sustain one position per 16 clocks (thr.v:1-6, 24-40; engine.v:202-232).
- **Pooling:** a running max on levels, written at s == 3 (engine.v:234-249).
- **Readout:** argmax of counts 0..9 into the result FIFO (engine.v:251-267; core.v:205-220).

**Output-block boundary**
- The cost is 84 clocks: S_WAIT ≥ 1 + S_PRE 20 (cnt 0..LEAD+14) + a dummy t = 15 clock + S_DRAIN 61 (cnt 0..60) + S_NEXT 1 (engine.v:278-314).
- The only stall point is S_WAIT on `half_full` (engine.v:279). **Nothing can stall inside an output block** (engine.v:10-11).

**Gather address**
- Word index and geometry: gw = ib·16 + w; o = gw >> log2G; cg = gw & (G−1). (ky, kx) comes from a 9-entry table, and o_ok = o < 9 (engine.v:98-108).
- Readout mode forces o = 4 and ok = gw < G.
- Coordinates: yy = y+ky−1 and xx = x+kx−1, checked against 2^log2 (engine.v:118-120).
- Address: in_base + b·in_stride + (cg << log2HW) + (yy << log2W) + xx (engine.v:116, 127-128). This is the channel-group-planar layout: word(cg, y, x) = base + (cg·H + y)·W + x (pack_model.py:133-148).
- **Padding:** an out-of-bounds word becomes `80'd0`, i.e. level 0 on all 16 channels (engine.v:150).
- **Write address:** out_base + b·out_stride + (ob << log2HoWo) + (yo << log2Wo) + xo (engine.v:213-214, 245).

### 1.3 Memories

| Memory | Size | Implementation | Access | Anchor |
|---|---|---|---|---|
| Activation store `u_act` | 24,576 × 80 b (16 ch × 5 b); 3 banks × 8,192 | 60 RAMB36 (8k×4 mode) | 1 write port (engine has priority over the host holding register); 1 read port; data 2 clk after the registered address | act_mem.v:1-44; core.v:6-7, 84-94, 136-138 |
| Gate buffer `u_gates` | 1,024 rows × 1,024 b = 2 halves × 512 rows (one ob packet each); row {half, ib[4:0], w}, so n_ib ≤ 32 | 32 RAMB36 (16 lanes × 64 b) | per-lane address registers; writes registered (REG_WRITE) | core.v:129-132; lane_mem.v:7-16, 42-47; engine.v:129; fetcher.v:72 |
| Threshold buffer `u_thr` | 32 × 16 × 18 b: {half, k} × output channel r, value {dir, T[16:0]} | 48 RAM32M | 1-clk read | core.v:133-135; fetcher.v:73-75; engine.v:209 |
| Descriptor table | 128 × 32 b (16 layers × 8 words) | flip-flops (no RAM primitive left over in util.rpt:192) | 6 reads at B_START, 2 live fetcher reads | core.v:57-68, 123, 189-190 |
| Result FIFO | 16 × 174 b (pred + 10 × 17-b counts) | 29 RAM32M | push per image; pop via CONTROL | core.v:205-220 |
| Shadow + active registers | g_sh 16×1024 + gact 16,384 + l_sh 16×80 + lact 1,280 ≈ 35k FF | FF | one slot per clk; swapped every 16 clk | engine.v:137-140 |

### 1.4 Descriptor (8 words per layer, as the RTL decodes them)

| Word | Fields | Anchor |
|---|---|---|
| w0 | [2:0] log2 G, [5:3] log2 H, [8:6] log2 W, [9] pool 2×2/2, [10] readout (1×1 gather + argmax, no thresholds). [11] "last" is documented but never read | core.v:142-143; ARCH.md:65 |
| w1 | [7:0] n_ob, [15:8] n_ib, [18:16] log2 Ho, [26:24] log2 Wo. The RTL reads 3 bits; the document says 8-bit fields | core.v:142-143; ARCH.md:66 |
| w2 | in_base [14:0] | core.v:103 |
| w3 | per-image in_stride [14:0]; input-slot stride [30:16] (layer 0 only) | core.v:81, 103, 144 |
| w4, w5 | out_base [14:0], per-image out_stride [14:0] | core.v:144 |
| w6 | packet bytes [23:0]; read only by the fetcher | core.v:123, 153 |
| w7 | reserved | pack_model.py:77 |

- The packer builds these words at pack_model.py:73-77.
- `n_layers` is 4 bits, so 16 layers are written as 0 and rely on the wrap (core.v:17, 194; STATUS.md:19).
- Bases and strides are 15-bit word addresses into the on-chip store only.

### 1.5 Host interface

- **Control port.** GP0 AXI4-Lite, 64 KB at 0x43c00000 (bd_vgg.tcl:20, 138; axil_top.v:8).
  - Register map (regs.vh:2-19): CONTROL, STATUS, CYCLES, IMAGES, CAPABILITY ("VG16" | B), IMG_COMMIT, RESULT_PRED, N_LAYERS, RESULT_CNT ×10, GATE_BASE, ENABLE, FETCH_BEATS, WAIT_CYCLES, AXI_ERROR.
  - Descriptors live at 0x1000; the image window is at 0x8000.
  - Descriptors can be written only while idle. GATE_BASE and N_LAYERS can be written only while disabled (axil_top.v:81-84).
- **Images.**
  - Each 32-bit write carries one pixel {0, b, g, r} and goes through the three quantizers.
  - The quantized word waits in a one-deep holding register for a clock without an engine write. The AXI write response is held meanwhile (axil_top.v:59-60, 90; core.v:70-94; quantizer.v:1-15).
  - IMG_COMMIT marks the slot full and flips the write slot (core.v:183).
  - A batch starts when the accelerator is enabled, a slot is full, and the result FIFO has room for B results (core.v:185).
- **Results.** RESULT_PRED and RESULT_CNT show the FIFO head; CONTROL bit 0 pops it (axil_top.v:142, 149-150). `irq` = results waiting (axil_top.v:100); the driver does not use it.
- **HP0.** A 64-bit AXI4 master, read channel only, through `hp_ic`, which converts AXI4 to AXI3 (bd_vgg.tcl:92-98, 111-117; axil_top.v:36-48).
  - The reader issues 16-beat INCR bursts at 128-B-aligned addresses, with at most 4 in flight and at most one AR every 2 clocks.
  - RREADY is tied high (reader.v:1-5, 35-40, 57-69).
- **Fetcher.**
  - Walks the packets in (layer, ob) order and wraps to GATE_BASE after the last layer, so it prefetches the next batch (fetcher.v:44-92).
  - Beats i < n_ib·256 go to gate rows; the rest go to thresholds, which keep bits {31, 16:0} (fetcher.v:71-76).
  - Engine and fetcher stay aligned only by toggling halves from reset. There is no tag (engine.v:58-59; fetcher.v:79).
  - The fetcher never checks `req_ready` (fetcher.v:67).
- **Driver.**
  - Maps /dev/mem with O_SYNC and memcpys the gates into reserved DDR at 0x30000000 (mem=768M). Then it writes the descriptors and enables the accelerator (run.c:76, 100-122).
  - Per batch it does B×1,024 pixel writes plus a commit (run.c:127-136), then drains and checks the results (run.c:138-151).
  - Rates are printed at `--mhz`, default 100 (run.c:78, 155-158), and board_run.sh never passes it (board_run.sh:44).
- **Board flow.**
  - Sequence: reboot → login → JTAG program → FCLK_DIV devmem write → run (board_run.sh:24-46).
  - The HP master works only on the first PL configuration after a boot (REMOTE_BUILD.md:214-228; run.c:108).

### 1.6 Baseline resources, timing and measured rates

- **Utilisation** (util.rpt:35, 40, 76, 106, 120, 192):
  - LUT 20,756 (39%); FF 51,095 (48%); DSP 0/220.
  - BRAM36 92/140: 60 store + 32 gates.
  - **Slices 12,697/13,300 (95.5%)**. This is the binding physical resource.
  - LUTRAM 308 = 77 RAM32M = 48 for the threshold buffer + 29 for the result FIFO.
- **Timing.** WNS +0.094 ns at 7.000 ns; WHS +0.012 ns (tsum.rpt:145). The 20 worst paths:

  | Paths | Count | What | Anchor |
  |---|---|---|---|
  | #1-4, #8-17 | 14 | argmax: tile_count → res_pred / am_best | paths.rpt:15-1009 |
  | #5 | 1 | AXI-Lite rdata mux on an unregistered address | paths.rpt:259-268 |
  | #6, #7, #18 | 3 | stage-B activation address | paths.rpt:318-392, 1061-1070 |
  | #19 | 1 | threshold compare | paths.rpt:1123-1132 |
  | #20 | 1 | sh_we fanout | paths.rpt:1183-1192 |

- **Measured on the board** (converted VGG, 1,000 images): 1,673,221,182 cycles, 15.6% of them waiting for packets. 652,673,024 beats ≈ 446 MB/s; the driver prints 312 MB/s because it assumes 100 MHz (f143.log:29-30; STATUS.md:48-50).
- **Reports that are not generated:** power, and hierarchical utilisation (bd_vgg.tcl:166-170).
- **Stale documentation.**
  - ARCH.md:47 says LEAD = 3 and a 19-clock preamble; the RTL has LEAD = 5 and 20 + 1 clocks (engine.v:18, 287).
  - cost_model.py:14 uses 60 clocks per output block; the RTL takes 84.
  - ARCH.md:66-67 gives field widths that differ from the RTL.
  - ARCH.md:72 swaps the region sizes relative to pack_model.py:47.

---

## 2. YOLOv3-tiny requirements

### 2.1 Per-layer numbers under the current engine rules (B = 1)

Definitions:
- G = ceil(Cin/16); n_ib = ceil(G·16·k²/256); n_ob = ceil(Cout/16).
- clk = n_ob · conv positions · n_ib · 16. Pooled layers compute all 4 sub-positions.
- Packet bytes = n_ob · (n_ib·2048 + 2048) (pack_model.py:74).
- Words are 16-channel words.
- "pkt/clk" = packet beats per ob ÷ compute clocks per ob. This is the gate DDR demand in beats per clock.

| Layer | conv map | Cin→Cout, k | G | n_ib | n_ob | clk | % frame | packet B | in words | out words | pkt/clk | max count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (+L1 pool) | 416² | 3→16, 3 | 1 | 1 | 1 | 2,768,896 | 18.5 | 4,096 | 173,056 | 43,264 | 0.000 | 432 |
| L2 (+L3) | 208² | 16→32, 3 | 1 | 1 | 2 | 1,384,448 | 9.2 | 8,192 | 43,264 | 21,632 | 0.001 | 2,304 |
| L4 (+L5) | 104² | 32→64, 3 | 2 | 2 | 4 | 1,384,448 | 9.2 | 24,576 | 21,632 | 10,816 | 0.002 | 4,608 |
| L6 (+L7) | 52² | 64→128, 3 | 4 | 3 | 8 | 1,038,336 | 6.9 | 65,536 | 10,816 | 5,408 | 0.008 | 9,216 |
| L8 (+L9) | 26² | 128→256, 3 | 8 | 5 | 16 | 865,280 | 5.8 | 196,608 | 5,408 | 2,704 pooled + 10,816 unpooled | 0.028 | 18,432 |
| L10 (+L11 s1) | 13² | 256→512, 3 | 16 | 9 | 32 | 778,752 | 5.2 | 655,360 | 2,704 | 5,408 | 0.105 | 36,864 |
| L12 | 13² | 512→1024, 3 | 32 | 18 | 64 | 3,115,008 | 20.8 | 2,490,368 | 5,408 | 10,816 | 0.100 | 73,728 |
| L13 | 13² | 1024→256, 1 | 64 | 4 | 16 | 173,056 | 1.2 | 163,840 | 10,816 | 2,704 | 0.118 | 16,384 |
| L14 | 13² | 256→512, 3 | 16 | 9 | 32 | 778,752 | 5.2 | 655,360 | 2,704 | 5,408 | 0.105 | 36,864 |
| L15 head | 13² | 512→255, 1 | 32 | 2 | 16 | 86,528 | 0.6 | 98,304 | 5,408 | 169×256 counts | 0.142 | 8,192 |
| L18 (+L19 up) | 13² | 256→128, 1 | 16 | 1 | 8 | 21,632 | 0.1 | 32,768 | 2,704 | 5,408 (26²) | 0.189 | 4,096 |
| L21 (in = L20 route) | 26² | 384→256, 3 | 24 | 14 | 16 | 2,422,784 | 16.2 | 491,520 | 16,224 | 10,816 | 0.025 | 55,296 |
| L22 head | 26² | 256→255, 1 | 16 | 1 | 16 | 173,056 | 1.2 | 65,536 | 10,816 | 676×256 counts | 0.047 | 4,096 |
| **Total** | | | | | **231** | **14,990,976** | | **4,952,064** | | | ≤ 0.19 | ≤ 73,728 |

Observations:
- **Frame time.** Adding 231 obs × 84 clk = 19,404 gives 15,010,380 clk = 105.07 ms = 9.52 fps.
- **Variants:**
  - G padded to a power of two (L21 at G = 32, n_ib = 18): +692,224 clk (+4.6%).
  - 1×1 layers written as 3×3 with FALSE side taps, as the VGG exporter did: 19.3 M clk. For L13 this is not merely slow but impossible, because it needs n_ib = 36 > 32.
  - Stride-1 pool by 4× recompute: +2,336,256 clk.
- **No packet waits expected.**
  - Every ob computes at least 5× longer than its packet takes to fetch (pkt/clk ≤ 0.19). The fetcher's half ping-pong therefore always hides the fetch.
  - VGG's 15.6% packet wait came from B = 2 on 2×2 and 1×1 maps and does not transfer.
- **Widths are sufficient.** Every count fits the 17-bit accumulator and thresholds (engine.v:187-188, 227); n_ob and n_ib fit 8 bits (engine.v:27, 57).
- **Head counts fit u16:** at most 8,192 (L15) and 4,096 (L22).

### 2.2 Requirements table

Difficulty is trivial / moderate / hard. "BE risk" is the risk to bit-exactness. "Timing" is the risk to 142.857 MHz closure.

| # | YOLOv3-tiny feature | Exists today | Must change | Module(s) | Difficulty | BE risk | Timing |
|---|---|---|---|---|---|---|---|
| R1 | Sizes 416/208/104/52/26/13, not powers of two | 3-bit log2 H/W/Ho/Wo. Bounds, plane, row and write addresses are all shifts (engine.v:24, 61-62, 120, 122-128, 214, 245; core.v:142; pack_model.py:73-76) | Explicit 9-bit extents plus plane sizes. To keep LEAD = 5: (1) a per-layer **row table** rowtab[r] = r·W in LUTRAM, ≤ 128 entries (8 in ring mode), filled in H clocks at layer start; (2) a **cg-plane accumulator** stepped with gw (+PLANE per cg, reset at the cg wrap). addr = in_base + rowtab[yy′] + cg_off + xx, arranged so stage B stays a single 3-input add. Writer: per-ob base += HoWo, per-row base += Wo. Fallback: DSP48E1 multiplies with LEAD +3 and every chain lengthened | engine, core (descriptor), pack_model | moderate | medium: errors are deterministic and the per-word tb monitor catches them; the LEAD chain must stay consistent (engine.v:18, 130-151, 287) | **high**: stage B is already 3 of the 20 worst paths (paths.rpt:318-392, 1061-1070), and it was the 125 MHz critical path (STATUS.md:45-46) |
| R2 | Coordinates up to 415 | i_yo, i_xo, c_\*, p_\*, thr_yo are 8 bits; pooled y = {yo[6:0], s} (engine.v:66, 70, 73, 96-97, 205); the address uses yy[7:0] (engine.v:127) | Widen to 9 bits | engine | trivial | low | low |
| R3 | G = 24 (L21 input 128 + 256 = 384 ch) | o = gw >> log2G, cg = gw & (G−1) (engine.v:98-102) | Issue-side (o, cg) counters: cg++ up to G−1, then cg = 0 and o++. ok = o < 9 for 3×3; for 1×1, o starts at 4 and ok = (o == 4). The packer emits G explicitly (pack_model.py:54-56, 75). Fallback: pad to 32 groups (+4.6%) | engine, pack_model | moderate | low | low (removes a barrel shift) |
| R4 | Native 1×1 with thresholds (L13, L18) | Readout mode gathers a 1×1 patch at any H×W (o = 4, ok = gw < G) but is bundled with argmax and has no thresholds (engine.v:26, 100-101, 211, 220, 228, 257; core.v:143). The VGG fc layers ran as 3×3 with FALSE side taps (modeling/experiments/build_converted_vgg16.py:7-9, 53-55); L13 cannot, since it needs n_ib = 36 > 32 (engine.v:129) | Split w0[10] into a 1×1-gather bit and an output-mode field: {thresholds → store, thresholds → DDR, counts → DDR}. The packer uses its fc branch (pack_model.py:98-100) | engine, core, pack_model | trivial | low | none |
| R5 | Linear heads L15 (13×13×255) and L22 (26×26×255) to the ARM | Argmax over counts 0..9 → 16-entry FIFO → AXI-Lite; batch start is gated on FIFO room (engine.v:251-267; core.v:185, 205-220; axil_top.v:142, 149-150). 216,320 counts per frame would take ~63 ms over AXI-Lite at ~0.29 µs per access (STATUS.md:116) | **Head mode:** at thr_start, copy tile_count[0..15] as 16 × u16 into the write FIFO. tile_count is stable for ≥ 16 clk (engine.v:188, 197). Records are ob-major [ob][y][x][16], 32 B each: 86,528 + 346,112 = 432,640 B per frame; peak 0.25 write beat/clk at L22. n_ob = 16 with row 255 FALSE; the threshold tail can be dropped (fetcher.v:71). Delete the argmax and the result FIFO | engine, core, new writer, axil_top | moderate | low (exact integers) | **positive**: removes 14 of the 20 worst paths (paths.rpt:15-1009) |
| R6 | Pad level ≠ 0 for leaky layers | Out-of-bounds word = 80'd0 = level 0 (engine.v:150; ARCH.md:23). The goldens pad with level 0 (modeling/conversion/vgg.py:256; modeling/stochastic/exact_inference_cnn.py:64-67) | Either (a) a 5-bit per-layer level broadcast to 16 channels, or (b) a per-input-group 80-bit **pad table**, ≤ 32 groups (L12's input), double-buffered per gate half. The table is filled from the unused bits [63:32] of threshold beats (fetcher.v:75 keeps only {31, 16:0}) and indexed by a_cg delayed to the ok_d4 stage. L0 keeps level 0: darknet pads the image with 0 = black. 1×1 layers never pad: with size 1, pad = 1 gives 0 (cfg:112, 126, 170) | engine, fetcher, pack_model; converter and golden | trivial (a) / moderate (b) | **high**: must equal the converter's zero level exactly (Q1) | low-medium: a new mux on the l_sh capture, next to the sh_we fanout path (paths.rpt:1183-1192) |
| R7 | 2×2/2 pools (L1, L3, L5, L7, L9) | Fused: s is innermost after ib, running max on levels, one write at s == 3 (engine.v:60-62, 96-97, 234-249). Exact for any monotone activation, leaky included | None | – | – | none | none |
| R8 | 2×2/1 pool with the right/bottom rule (L11; cfg:93-95) | Nothing | Writer-side, raster order, per ob: a 13 × 80-bit line buffer holds the previous conv row and a register holds the previous vertical max. conv(y, x) emits out(y−1, x−1) as a max of 4; the right column and bottom row emit 2-element maxima, the corner 1 element. At most 4 writes per 144-clock position (L10 n_ib = 9). The in-bounds max equals padding with level 0 (levels ≥ 0), **not** with the zero level k. Alternatives: clamped 4× recompute (+15.6%), or a separate pass (~27k clk; needs a read-port mux and a packet-less descriptor, and fetcher.v:80-84 assumes ≥ 1 packet) | engine writer | moderate | medium (edge cases) | low |
| R9 | L8 dual output: pooled to L10, unpooled 26×26×256 to the route | One write per pooled position (engine.v:243-246) | A second output generator. Every sub-position writes lv to out2_base + ob·676 + (2yo+s1)·26 + 2xo+s0; s == 3 also writes the max to out_base. A 2-4-entry write queue sits in front of the single port (core.v:137). 80 clk per sub-position | engine writer, core | moderate | medium (the tb assumes one destination per layer, tb.v:95-116) | low |
| R10 | Upsample ×2 nearest (L19; cfg:153-154) | Nothing | The L18 writer replicates each word to (2y+dy)·26 + 2x+dx in route groups 0-7. The output geometry is separate from the compute geometry. 4 writes per 16-clock position | engine writer | moderate | low-medium | low |
| R11 | Route L20 = [L19, L8] (cfg:156-157); L13 fan-out (cfg:142-143) | Channel-group-planar layout (pack_model.py:133-148; engine.v:127) | Placement only: upsampled L18 at RB (groups 0-7), L8 unpooled at RB + 5,408 (groups 8-23). L21 reads RB with G = 24. L14 and L18 both read L13's region | pack_model plan() | trivial (given R3, R9, R10) | low | none |
| R12 | n_ob ≤ 64, n_ib ≤ 18, count ≤ 73,728 | 8-bit n_ob and n_ib (engine.v:27, 57); n_ib ≤ 32 (engine.v:129); 17-bit acc and T (engine.v:187-188, 227) | None (ob << log2HoWo is covered by R1) | – | – | none | none |
| R13 | Activation capacity | 24,576 words in 3 × 8k banks; ACT_ADDR 15 (core.v:6-7; act_mem.v:20-21, 33) | Depends on the architecture (§3). For B: ACT_WORDS = 32,768, a 4th bank of +20 RAMB36. Bank select is already addr[14:13] (act_mem.v:33) | act_mem, core, pack_model plan() | trivial (RTL) / moderate (plan) | low | low-medium (4:1 read mux, more BRAM spread) |
| R14 | 416×416 image input | AXI-Lite window of B × 4 KB, 12-bit word index, 2 slots × B × 1,024 words, one write per pixel (axil_top.v:59, 65, 90; core.v:20-27, 70-94; regs.vh:18). About 50 ms of ARM time per frame at the measured rate (STATUS.md:116) | Letterboxed RGBX frames in DDR: 1,664 B per row = 13 bursts; 692,224 B per frame. A fill unit feeds them through the existing quantizer (quantizer.v:1-15) into an 8-row ring of 3,328 words. A slot pair and a FRAME_COMMIT doorbell replace the window | new fill unit, core, axil_top, driver | moderate | medium (letterbox rounding must match the golden, Q5) | low |
| R15 | Flow control for DDR-fed inputs | No stall inside an ob: issue and compute run in lock-step, and the only wait is S_WAIT between obs (engine.v:278-284, 318-325). The swap has zero slack (engine.v:136, 145-155) | **Row segments.** Split an ob into one-output-row segments. At a segment's last tile, stop issuing as at the ob's last tile, and go back to S_WAIT. S_WAIT now also requires `ring_ready`, i.e. the fill unit has delivered the rows this segment reads. The gate half is kept; then S_PRE runs again. Cost ≈ 25 clk per boundary: no drain, because the half is not released. The LFSR resets while `run` is low (engine.v:166, 173), so every segment restarts at s = START and stays bit-exact. The engine publishes the lowest row it still needs, so the fill unit does not overwrite live rows | engine sequencer, fill unit | **hard** | **high** if replaced by a rate-margin argument (an underrun is silent corruption); low with barriers | low |
| R16 | PL writes to DDR | m_axi has only AR/R (axil_top.v:36-48; core.v:42-55); HP0's write channel is unused (bd_vgg.tcl:95-96, 111-117) | `cpsnn_axi4_writer`, mirroring the reader: sequential streams at 128-B alignment, AWLEN = 15, AW issued only once 16 beats are buffered, ≤ 4 outstanding, a sticky BRESP error, and `writes_idle` for fences. One 512 × 64 FIFO. In B it carries only sequential streams: L0's pooled output (2 beats per word, 16-B slots) and head records (4 beats) | new module, axil_top, bd_vgg.tcl | moderate | medium: a RAW fence is needed before a spilled tensor is read back, and FRAME_DONE must follow the last write response | low |
| R17 | Second read stream | One sequential reader with RREADY = 1 (reader.v:4-5, 40). The fetcher assumes it owns the reader and ignores `req_ready` (fetcher.v:67) | A second reader instance on its own HP port (HP2 or HP1), with credit-based AR issue: FIFO room ≥ 16·(inflight+1) beats. The alternative is a burst arbiter on HP0, in which case the fetcher must honour `req_ready` | new instance, core, bd_vgg.tcl:92-98 | moderate | low | low |
| R18 | Descriptor format and count | 8 words × 16 layers in FFs, 15-bit bases, 4-bit n_layers, fields read through 16:1 muxes (core.v:14-17, 57-68, 97-103, 123, 142-144, 189-190; axil_top.v:64, 71, 122; util.rpt:195) | 16 words per layer (field list in §3.2), latched at B_START (engine) and at request time (fetcher). Table in LUTRAM with one read port. 13 descriptors suffice, because pool, upsample and route are attributes | core, fetcher, axil_top, pack_model | moderate | low | medium: v4 failed on an unlatched per-beat fetcher lookup (STATUS.md:57), so latching every field is mandatory |
| R19 | Frame handshake, status, IRQ | A batch starts when a slot is full and res_count ≤ 16 − B (core.v:185); irq = res_count ≠ 0 (axil_top.v:100); CYCLES is 32 bits (axil_top.v:102-108) and wraps after 30 s. The unregistered read address is worst path #5 (axil_top.v:130-153) | IMG_BASE[2], HEAD_BASE[2], FRAME_COMMIT, FRAME_DONE (after the last write response), HEAD_CONSUMED, WRITE_BEATS, a write-error bit, 64-bit cycles. Register the read address before decoding | core, axil_top, regs.vh, run.c | trivial-moderate | low | low |
| R20 | Batch 1 | BATCH build parameter = 2; i_b·in_stride and thr_b·out_stride multiplies (engine.v:29, 116, 214; core.v:5, 145) | B = 1: every layer is compute-bound already (pkt/clk ≤ 0.19). Drop the image multiplies and the slot strides | engine, core | trivial | none | positive |
| R21 | Gate stream | Packets per (layer, ob) (pack_model.py:3-7, 86-119; fetcher.v:63-86), wrap prefetch (fetcher.v:80-84), 24-bit size (fetcher.v:20) | No change needed: largest packet 38,912 B. Recommended: stamp (layer, ob, frame) into bits [63:32] of a threshold beat and check it in S_WAIT, setting a sticky error (today alignment is by order only: engine.v:58; fetcher.v:79) | pack_model, fetcher, engine | trivial | positive (detects desync) | none |
| R22 | L0 lane utilisation | 27 of 256 lanes are real; padding lanes are FALSE (pack_model.py:4-6). 2,768,896 clk = 18.5% of the frame | Leave for v1. A denser im2col input with split popcounts would need 8× the threshold throughput | – | hard | – | – |
| R23 | Verification | The tb checks every act_we against goldens keyed by out_base/out_stride (tb.v:95-116) and results over AXI-Lite (tb.v:121-139). The DDR model is read-only, 16 MB (ram_model.v:1-8; tb.v:42). The goldens only handle a chain of layers (modeling/conversion/vgg.py:249-270; modeling/stochastic/exact_inference_cnn.py:103-177) | An address → (tensor, offset) map from the fixture; an AXI write monitor; a RAW-hazard check; a DDR model of ≥ 32 MB; a DAG golden with pad levels, stride-1 pool, upsample, route and heads. About 2 min of Verilator per frame at ~124k clk/s (build/sim_completed_cpsnn_vgg16_converted.log) | sim, modeling | moderate-hard | – | – |
| R24 | Cost model and docs | OB_OVERHEAD = 60 (cost_model.py:14) against 84 in the RTL; ARCH.md:47, 66-67, 72 are stale (§1.6) | Update | tools, docs | trivial | – | – |

---

## 3. Candidate activation dataflows

### 3.0 What drives the choice

Tensor sizes in 16-channel words (B = 1):

| Tensor | Words |
|---|---|
| Image (3 ch in 1 group) | 173,056 |
| L0 pooled | 43,264 |
| L2 | 21,632 |
| L4 | 10,816 |
| L6 | 5,408 |
| L8 pooled | 2,704 |
| L8 unpooled "U" | 10,816 |
| L10 | 5,408 |
| L12 | 10,816 |
| L13 | 2,704 |
| L14 | 5,408 |
| L18 upsampled | 5,408 |
| Route (L18-up + U) | 16,224 |
| L21 | 10,816 |

1. **The ob-outer loop re-reads the whole input once per ob.** If a layer's input lives in DDR, it is read n_ob times.
   - That is cheap for the early layers, at most 0.33 beat/clk.
   - The 1×1 layers need more than 2 beats/clk, which is above the ~1 beat/clk the board delivered on HP0. That ceiling is inferred from the VGG packet-wait behaviour, not measured directly (f143.log:30; STATUS.md:50).
2. **A band-outer loop is impossible for the deep layers.** It would need every ob's gates resident: L12 alone is 64 × 288 rows = 18,432 rows (18.9 Mb), against the 1,024-row gate buffer (core.v:130).
3. **Only two tensors cannot be on chip under any plan:** the image (173,056 words) and L0's pooled output (43,264 words). The engine cannot pause mid-ob (R15), so whatever streams from DDR needs row-segment barriers.

### 3.1 Architecture A: every activation in DDR, row-streamed

**Plan.** Every layer reads its input through a small on-chip ring (8 rows × W × G, or the whole tensor where that is smaller), refilled from DDR once per ob. Every output goes to DDR. The store shrinks to one 8k bank (the largest ring is 4,992 words, for L21).

| Layer | On-chip ring (words) | DDR read per frame (n_ob × input, 16 B/word) | DDR write | Read demand (beat/clk, incl. gates) | Extra clk (at 1 beat/clk) |
|---|---|---|---|---|---|
| L0 | 8×416 = 3,328 | 692 KB (image, 4 B/px) | 692 KB | 0.03 | 0 |
| L2 | 8×208 = 1,664 | 1,384 KB | 346 KB | 0.13 | 0 |
| L4 | 8×104×2 = 1,664 | 1,384 KB | 173 KB | 0.13 | 0 |
| L6 | 8×52×4 = 1,664 | 1,384 KB | 87 KB | 0.17 | 0 |
| L8 | 8×26×8 = 1,664 | 1,384 KB | 43 + 173 KB | 0.23 | 0 |
| L10 | whole, 2,704 | 1,384 KB | 87 KB | 0.33 | 0 |
| L12 | 8×13×32 = 3,328 | 5,538 KB | 173 KB | 0.32 | 0 |
| L13 | 2×13×64 = 1,664 | 2,769 KB | 43 KB | **2.12** | 193,536 |
| L14 | whole, 2,704 | 1,384 KB | 87 KB | 0.33 | 0 |
| L15 | 2×13×32 = 832 | 1,384 KB | 87 KB (head) | **2.14** | 98,816 |
| L18 | 2×13×16 = 416 | 346 KB | 87 KB | **2.19** | 25,728 |
| L21 | 8×26×24 = 4,992 | 4,153 KB | 173 KB | 0.24 | 0 |
| L22 | 2×26×16 = 832 | 2,769 KB | 346 KB (head) | **2.05** | 181,248 |
| **Total** | ≤ 5k words | **25.96 MB** + 4.95 MB gates | **2.60 MB** | | **499,328** |

- **Resources *est.*:**
  - BRAM36 ≈ 55: one 20-RAMB36 store bank + 32 gates + 2-3 FIFOs; 40 fewer than today.
  - LUT ≈ 24k: rings and barriers for all 13 layers; 2-row DDR write staging for the non-raster writers (L8 unpooled, upsample, stride-1 pool); a fence at every layer boundary.
- **DDR per frame:** ≈ 33.5 MB, about 300 MB/s.
- **Frame time:** 14.99 M + 0.50 M (1×1 layers DDR-bound) + ≈ 0.10 M (about 4,056 row segments × ~25 clk) + 0.02 M ≈ **15.6 M clk ≈ 109 ms ≈ 9.2 fps**. It gets worse if the HP ceiling is below the inferred 1 beat/clk. Packing 4 words into 5 beats cuts the reads by 37.5%, but the 1×1 layers still need ~1.3 beat/clk.
- **Variant A′, "DDR home without re-reads":**
  - Load each layer's whole input into the unchanged 24,576-word store before the layer runs. The largest input is L4's 21,632 words; L2 still needs a ring.
  - Cost: 3.6 MB reads + 2.6 MB writes + 4.95 MB gates = 11.1 MB; +189k clk of serial loads, giving 15.21 M clk = 106.5 ms = 9.4 fps; about 94 BRAM36.
  - The loads cannot overlap compute: the next layer's input is this layer's output.
- **Verdict: not recommended.**
  - Every layer's correctness would rest on the new ring, barrier and fence machinery.
  - The 1×1 layers become DDR-bound.
  - The BRAM this frees has no other use in this project.
  - A's one real advantage, that every intermediate tensor is visible in DDR, can be had in B with a debug mirror (§3.5).

### 3.2 Architecture B: hybrid, 104×104 down to 13×13 on chip (recommended)

**Plan.**
- Only L0's and L2's inputs pass through DDR, via 8-row rings in the store fed by a fill unit.
- Everything from L4 on stays in a **32,768-word store** and uses today's dataflow: ob-outer, read and write the store, fused writer.
- The heads go to DDR.

Per-layer plan, with a concrete memory map (word addresses [start, end)):

| Layer | Input from | Output to | Store contents during the layer | Live / peak words | DDR per frame |
|---|---|---|---|---|---|
| L0 | image ring [27,040, 30,368), 8 × 416, filled from DDR RGBX via the quantizers | pooled 208²×16 → DDR, 2 beats per word | image ring only | 3,328 | R 692 KB, W 692 KB |
| L2 | ring [27,040, 28,704), 8 × 208, filled from DDR, **streamed twice** (n_ob = 2) | [0, 21,632) | ring + L2 out | 23,296 | R 1,384 KB |
| L4 | [0, 21,632) | [21,632, 32,448) | L2 out + L4 out | **32,448** (tightest) | 0 |
| L6 | [21,632, 32,448) | [16,224, 21,632) | | 16,224 | 0 |
| L8 | [16,224, 21,632) | pooled → P [27,040, 29,744); unpooled → U = [5,408, 16,224) = route groups 8-23 | | 18,928 | 0 |
| L10 + L11 | P | [16,224, 21,632); stride-1 pool fused in the writer | U held | 18,928 | 0 |
| L12 | [16,224, 21,632) | [21,632, 32,448) | U held | **27,040** | 0 |
| L13 (1×1) | [21,632, 32,448) | [16,224, 18,928) | U held | 24,336 | 0 |
| L14 | [16,224, 18,928) | [21,632, 27,040) | U + L13 held | 18,928 | 0 |
| L15 head | [21,632, 27,040) | DDR head 1: 16 planes × 169 × 32 B | U + L13 held | 18,928 | W 86.5 KB |
| L18 (1×1) + L19 up | [16,224, 18,928) (L13) | 4 copies per position → [0, 5,408) = route groups 0-7 | U held | 18,928 | 0 |
| L21 (G = 24) | route [0, 16,224) | [16,224, 27,040) | | **27,040** | 0 |
| L22 head | [16,224, 27,040) | DDR head 2: 16 planes × 676 × 32 B | | 10,816 | W 346 KB |

**Frame timeline**
1. L0: 2.77 M clk. After L0 the image slot can be released, so the ARM can write frame n+1 during L2 to L22.
2. Fence on `writes_idle`.
3. L2: 1.38 M clk.
4. L4 to L22: 10.84 M clk, all on chip.
5. The head writes happen during L15 and L22.
6. Fence, then FRAME_DONE.

**New mechanisms**

In addition to the common items R1-R12 and R18-R21:
- **Fill unit (R14, R17).**
  - A second reader with credit-based AR issue.
  - Format 1: RGBX, two pixels per beat, through three quantizers, one word per pixel.
  - Format 2: 16-B activation slots, two beats → 80 bits.
  - Ring address: ring_base + (cg·8 + (y & 7))·W + x.
  - Writes through the single store port; engine writes win. During L0 the engine writes go to DDR, so the port is free. During L2 the engine writes once per 64 clk.
- **Row segments (R15).** One segment = one pooled output row. S_WAIT gains `ring_ready`.
  - L0: 208 segments of 13,312 clk. Each segment reads 2 new image rows = 416 beats (3% duty).
  - L2: 104 segments of 6,656 clk per ob. Each reads 2 rows × 208 words × 2 beats = 832 beats (12.5% duty).
  - An 8-row ring lets the fill unit run up to two segments ahead.
- **Writer to DDR (R16).** It sees sequential streams only; every non-raster write (L8-U, upsample, stride-1 pool) stays on chip. This is a structural advantage over A.
- **4th store bank (R13).**
- **Descriptor fields** (16 words; widths are the minimum needed):
  - Modes: kernel {3×3, 1×1}; pool {none, 2×2/2, 2×2/1-rb}; in_src {store, ring from DDR activations, ring from DDR image}; out_dst {store, DDR activations, DDR counts}; upsample ×2; dual output; pad mode {level, table}; debug mirror.
  - Block and pad: n_ob 8, n_ib 8, G 7, pad level 5.
  - Geometry: H, W, Ho, Wo (9 bits each).
  - Store addressing: in_base 15, in_plane 16, ring log2 rows 3; out_base 15, out_plane 16; out2_base 15, out2_plane 16, out2_W 9.
  - DDR addressing: ddr_in base 32, row pitch 16, plane pitch 24; ddr_out base 32, plane pitch 24.
  - Other: packet bytes 24; segment rows 8; tag 16.
  - This comes to about 13 words.

**Resource estimate *est.*** (baseline LUT 20,756, FF 51,095, BRAM36 92; free 32.4k LUT, 55.3k FF, 48 BRAM36, 220 DSP, 603 slices)

| Item | LUT | FF | BRAM36 |
|---|---|---|---|
| 4th 8k store bank (+ 4:1 read mux) | +100 | – | +20 |
| Addressing: row table, cg accumulator, 9-bit counters, (o, cg) counters | +500 | +300 | – |
| Pad table (2 × 32 × 80 b LUTRAM) | +120 | +80 | – |
| Writer modes: stride-1 line buffer, dual output, upsample, write queue | +600 | +500 | – |
| Head capture | +150 | +300 | – |
| AXI writer + 512 × 64 FIFO | +350 | +400 | +1 |
| Fill unit: reader, credit, gearbox, ring bookkeeping (quantizers exist) | +500 | +600 | +1 (or LUTRAM) |
| Segment barrier | +100 | +60 | – |
| Descriptor table → LUTRAM + latched fields | +100 | −1,700 | – |
| Remove argmax + result FIFO | −300 | −250 | – |
| New AXI-Lite registers, registered read address | +250 | +300 | – |
| **Total** | **≈ +2.5k → ~23.3k (44%)** | **≈ +0.6k → ~51.7k (49%)** | **+22 → ~114 (81%)** |

DSP stays at 0, or about 6 if the DSP address variant is chosen instead of the row table. Slice occupancy stays the binding resource; the removals roughly offset the new flip-flops.

**DDR per frame**
- Reads: 4.95 MB gates + 0.69 MB image + 1.38 MB L2 input = 7.03 MB.
- Writes: 0.69 MB L0 output + 0.43 MB heads = 1.13 MB.
- **Total 8.15 MB**, about 77 MB/s at 9.5 fps.
- Peak: ≤ 0.19 read beat/clk (L18 gates) and 0.25 write beat/clk (L22 heads).

**Frame time.** 14,990,976 + 19,404 (obs) + 416 segment boundaries × ~25 ≈ **15.02 M clk → 105.1 ms → 9.5 fps**. With full 84-clock boundaries it is 15.05 M clk = 105.3 ms.

**Fallbacks**
- **B′, no 4th bank:**
  - Spill L2's output and stream L4 through a ring (4 obs → 1.38 MB read).
  - Spill U and L21's output, and reload them before L21 and L22.
  - Cost: +2.4 MB per frame, about +50k clk, three more ring/reload users. Saves 20 RAMB36.
- **Store in 4k × 80 banks:** these may map to 9 RAMB36 each (4k×9 mode), giving 32,768 words in 72 RAMB36 instead of 80. Verify in synthesis.

### 3.3 Architecture C: fused front end (L0 and L2 row-interleaved on chip), rest as B

**Plan.** L0 and L2 are interleaved per L2 output row (104 bands). Band b runs three segments:
1. L0 segment for pooled rows 2b+1 and 2b+2: 26,624 clk.
2. L2 ob0, row b: 6,656 clk.
3. L2 ob1, row b: 6,656 clk.

Supporting details:
- L0 writes its pooled output into an on-chip 8-row ring (8 × 208 = 1,664 words) that L2 reads. It never goes to DDR.
- The image still streams through an 8-row DDR ring (3,328 words).
- L2 writes [0, 21,632); from L4 on everything is as in B.
- Store use during the front end: 3,328 + 1,664 + 21,632 = 26,624 words. That exceeds 24,576, so the 4th bank is needed here too.

**Changes beyond B**
- The engine switches descriptors at segment granularity and needs resume rows for each (layer, ob).
- A band loop is needed in both the core sequencer and the fetcher. The alternative is to duplicate the L0 and L2 packets in the stream, 103 extra × 12 KB = 1.24 MB per frame; the fetcher's descriptor walk must still follow the segment order.
- **Removed:** activation writes to DDR, and the L2 fill from DDR.

**Budget**
- **Resources *est.*:** as B, plus ~0.4k LUT for the loop logic; about 114 BRAM36.
- **DDR per frame:** 4.95 gates + 1.24 duplicated packets + 0.69 image + 0.43 heads = **7.3 MB**.
- **Frame time:** (312 band segments + 228 obs) × 84 + 14.99 M ≈ **15.04 M clk → 105.3 ms → 9.5 fps**.

**Verdict.** Same speed as B, and about 0.85 MB less DDR traffic per frame, which does not matter at 77 MB/s. But C rewrites the one protocol that has no error check today, the implicit packet order between fetcher and engine (fetcher.v:79; engine.v:58). It also interleaves the tb's per-layer write attribution. Keep C as a later optimisation.

### 3.4 Comparison and pick

| | A: all-DDR rows | **B: hybrid (pick)** | C: fused front end |
|---|---|---|---|
| Store | 1 × 8k bank | 4 × 8k banks | 4 × 8k banks |
| BRAM36 *est.* | ~55 | ~114 | ~114 |
| LUT *est.* | ~24k | ~23.3k | ~23.7k |
| DDR MB/frame | ~33.5 | 8.15 | 7.3 |
| Worst DDR read (beat/clk) | 2.2: DDR-bound on 4 layers | 0.19 | 0.19 |
| Layers depending on ring/barrier | all 13 | L0, L2 | L0, plus the L0/L2 interleave |
| Frame clk | ~15.6 M | ~15.02-15.05 M | ~15.04 M |
| ms / fps at 142.857 MHz | ~109 / 9.2 | ~105.2 / 9.5 | ~105.3 / 9.5 |
| Bit-exact exposure | every layer depends on DDR ordering and ring timing | only L0 → L2 | L0/L2 scheduling + packet order |

**Pick B. Reasons:**
1. **It changes the proven core the least.** From L4 on, the dataflow is today's, board-verified bit-exact. Only the addressing, the output modes and the memory map change.
2. **Everything B adds is needed by every option anyway.** The DDR image stream with its ring and segment barrier is needed for L0, and the write master is needed for the heads. B reuses both once more, for L2.
3. **It is the fastest and the easiest to verify.**
   - 8 MB of DDR traffic per frame, and no DDR-bound layer.
   - Bit-exactness never depends on DDR latency, because of the barriers.
   - Every write to DDR is sequential.
   - L0's output lands in DDR, where the ARM can check it.
4. **It fits the measured headroom:** +22 RAMB36 (114/140), about +2.5k LUT, FF roughly flat, no DSP.

### 3.5 Suggested build order for B

Each step keeps a bit-exact regression.

0. **Refactor on VGG first.** The existing 20-image Verilator regression and the board run must stay bit-exact through this step.
   - 16-word descriptors in LUTRAM, with latched fields.
   - Real-extent addressing (row table + cg accumulator) with LEAD unchanged.
   - A B = 1 build option.
   - A registered AXI-Lite read address.
   - This proves the address rewrite, the riskiest timing change, on a model that is known to be good.
1. **The tail, L4 to L22.**
   - Native 1×1, G = 24, pad table, stride-1 pool, dual output, upsample.
   - Head mode with the AXI writer; the 4th bank.
   - L4's input is loaded from DDR by the fill unit in whole-tensor mode.
   - This needs the DAG golden from the conversion side (R23).
2. **The front end.** Frames in DDR; the fill unit, quantizers and ring for L0; row segments; L0 → DDR; the L2 ring. Frame doorbell, IRQ, and head slots.
3. **Board.**
   - A new driver: letterbox, CRC32 of the heads against the golden, decode and NMS on the second core.
   - The reboot-before-program rule also applies to the new HP masters.
4. **Optional:** C's fusion, the 4k-bank store, L0 lane packing.

Add a **debug mirror** early: an out_dst bit that also writes any layer's output (L2 to L21) to DDR, for bring-up only.

---

## 4. Open questions

### 4.1 For the conversion side

- **Q1. Pad and zero level of the leaky layers.**
  - Is FP 0 mapped to one level k per layer, or to a per-channel level k_c?
  - Is FP 0 placed exactly on the level grid, i.e. lo_c = −k_c·step_c? If not, padding cannot be exact. The golden must then model exactly what the hardware pads with.
  - Hardware options: a per-layer 5-bit level, or a per-group 80-bit table (≤ 32 groups for the 3×3 inputs).
  - L21's input concatenates two producers (L19 and L8) that may have different zero levels. That alone forces the table unless they share k.
- **Q2. Stride-1 pool semantics in the golden.** It should be the max over the in-bounds part of the window (cfg:93-95, darknet). With levels ≥ 0 this equals padding with level 0, **not** with k.
- **Q3. Head format.**
  - Raw popcount as u16. Records are ob-major [ob][y][x][16]; channel = ob·16 + r = anchor·85 + k (cfg:132-134, 174-176); channel 255 is FALSE.
  - Export the per-channel affine that turns a count into a logit, e.g. A_c·(2c/L − n_in) + B_c, together with n_in and L.
  - Should the PL pre-filter by an integer objectness-count threshold per channel? That would cut the ARM's work but lose generality.
  - The current exporter asserts a single positive OUT scale shared by all classes (modeling/conversion/vgg.py:124). The heads need per-channel scales.
- **Q4. Threshold range.** fold_thresholds can emit T = ge − 1 = −1 for dir = −1 (modeling/stochastic/exact_inference_cnn.py:37-38). The packer writes T as unsigned 17 bits with no range check (pack_model.py:117). Agree an explicit "never pass" encoding, and have the packer assert 0 ≤ T < 2^17.
- **Q5. Input levels.**
  - Letterbox semantics: pjreddie or AlexeyAB. Resize method. Whether the letterboxed image is rounded to uint8 before quantizing.
  - The PL rule, #{k : 255(2k+1) < 32p} (quantizer.v:9-14), equals to_level_p(p/255) (modeling/conversion/vgg.py:36-38) only when both start from the same uint8 image.
  - The letterbox fill 127 or 128 gives level 8 either way.
- **Q6. Route channel order.** L21's gate matrix must use [upsampled L18 (0..127), L8 (128..383)] (cfg:156-157) within the (ky, kx, c) patch order (pack_model.py:4-6, 94-97).
- **Q7. Goldens.** The exact DAG runner, the per-image CRC32 of the head counts, and per-layer words for the first N images. The chunked run_bit memory at 416 is noted in R23.

### 4.2 Measurements needed

- **M1. HP throughput** with gate reads (HP0), fill reads (HP2 or HP1) and writes (HP0) running concurrently. The ~1 beat/clk per port is inferred, not measured. B needs ≤ 0.2 read and 0.25 write beat/clk. HP2 is reported to sit on a different DDR port from HP0 (UG585); this is not verified in this repo.
- **M2. ARM cost per frame.**
  - Letterbox.
  - memcpy of 692 KB into the O_SYNC mapping: about 8 ms at the measured ~88 MB/s (run.c:115-116).
  - Uncached read of 433 KB of heads: not measured.
  - Decode and NMS.
  - The goal is to hide all of this behind the 105 ms frame with two cores and double buffers.
- **M3. Early OOC synthesis** of the refactored address path and writer at 7.0 ns with slices at 95.5%. The fallback is 125 MHz: 15.05 M clk → 120 ms → 8.3 fps.
- **M4. BRAM mapping** of a 4th 8k bank, and of 4k × 80 banks.
- **M5. Power and hierarchical utilisation.** Add `report_power` and `report_utilization -hierarchical` next to bd_vgg.tcl:166-170.
- **M6. Logistics for the 5,000-image evaluation.**
  - Inputs are 1.73 GB packed, or 787 MB as JPEG.
  - The board has only a 115,200-baud console, about 1.4 min/MB (fpga/microzed/bundle_sync.sh:3; REMOTE_BUILD.md:243-246).
  - The run timeout is 900 s (board_run.sh:46).
  - This needs an SD-card copy or Ethernet.

### 4.3 Hardware decisions to record

- **D1.** Architecture: B recommended; C as a later option.
- **D2.** Address generation: row table + accumulators, keeping LEAD = 5 and the zero-slack chains untouched. The alternative is DSP48E1 with LEAD 8.
- **D3.** Flow control: row-segment barriers (recommended) rather than a rate-margin argument plus an underrun flag.
- **D4.** Second read port: HP2, HP1, or a burst arbiter on HP0 (which also means fixing the fetcher to honour `req_ready`, fetcher.v:67).
- **D5.** DDR activation container: 16-B slots (recommended; 128-B-aligned rows at W = 208) or 4 words packed into 5 beats.
- **D6.** Pad: per-layer level or per-group table. This follows from Q1.
- **D7.** Stride-1 pool: writer-side line buffer (recommended) or a separate pass.
