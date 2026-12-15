# Fact sheet: gate LeNet-5 accelerator (MicroZed 7020)

Path abbreviations:
- `LH` = `/Users/sheng/Downloads/vgg/cpsnn/lenet_hardware`
- `BRD` = `LH/artifacts/reports/microzed_lenet_f100_v1_20260911_1840` (routed build, bitstream tag `v1_20260911_1840`)
- `OOC` = `LH/artifacts/reports/ooc_lenet_20260911_183833` (out-of-context build, **synthesis only**: `OOC/utilization.rpt:10` "Design State : Synthesized")
- `S12` = `/Users/sheng/Downloads/vgg/cpsnn/modeling/docs/stage12_fpga_accelerator.md`

Labels: BOARD, SIM, EXACT, MODEL, SYNTH, DOC. "Derived" means computed by me with the formula shown (a python one-liner run with `.venv/bin/python`).

## 1. Architecture

### 1.1 Engines

| Engine | Tile | Lanes/tile | Tiles/img | RUN cycles/img | Gate codes | Source |
|---|---|---|---|---|---|---|
| C1 (1->6 ch, 5x5, pad 2) + threshold + 2x2 pool | 2x4 output block x 6 ch = 48 rows x 25 lanes | 1,200 | 98 | 98x16 = 1,568 | 150 codes in registers (`reg [607:0] gates`, 19 words; 600 bits used), shared by the 8 positions | `LH/rtl/cpsnn_c1_engine.v:4-8,40-43`; rows `gate_row #(.Q(25),.W(5))` :115 |
| C3 (6->16 ch, 5x5, no pad) + threshold + 2x2 pool | 1 output position x 16 ch = 16 rows x 150 lanes | 2,400 | 100 | 100x16 = 1,600 | 2,400 codes = 9,600 bits in registers (`reg [9599:0] gates`) | `LH/rtl/cpsnn_c3_engine.v:4-11,40-43`; `gate_row #(.Q(150),.W(8))` :102 |
| FC (C5 400->120, F6 120->84, OUT 84->10 argmax), run in sequence | 16 neurons x 128 inputs | 2,048 | C5 8x4=32, F6 6x1=6, OUT 1x1=1 (39) | 39x16 = 624 | BRAM: `cpsnn_lane_mem #(.WORDS(1024),.LANES(16),.LANE_BITS(32))` = 16 x (1024x32); rows C5 0..511, F6 512..607, OUT 608..623; 512-bit row/clock into a shadow register one tile ahead | `LH/rtl/cpsnn_fc_engine.v:1-21,55-58,66-68,97-99`; `gate_row #(.Q(128),.W(8))` :128 |

- Loop order in FC: neuron block outer, input block inner (`cpsnn_fc_engine.v:5`). Padded lanes and rows carry gate code 0 (FALSE) (`cpsnn_fc_engine.v:18-19`; `LH/docs/ARCHITECTURE.md:79`). OUT has no threshold; argmax with ties going to the lowest index (`ARCHITECTURE.md:80`).
- De Bruijn generator: one `debruijn4` per engine, enabled only in RUN (`c1:97`, `c3:91`, `fc:118`; `ARCHITECTURE.md:59`). Sequence 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0, R = ~state[3] (`LH/rtl/debruijn4.v:4,21`).
- The lane utilisation is 416,520 useful / 437,472 lane-slots per image = 95.2% (derived; §5). FC alone: 58,920 / 79,872 = 73.8%.

### 1.2 Pipeline, II, per-engine busy cycles

Three-stage image pipeline. Each double buffer has full flags, so each engine starts on its own flag (`ARCHITECTURE.md:46-48`). Per-engine busy cycles, derived from the FSMs (`busy = state != S_IDLE`):

| Engine | FSM terms (source) | Busy cycles/img (MODEL, from RTL) |
|---|---|---|
| C1 | PRE 13 (drain 0..12, `c1:205-211`) + RUN 1,568 + DRAIN 49 (0..48, `c1:228-232`) + FLIP 1 | **1,631** |
| C3 | PRE 13 (`c3:189-196`) + RUN 1,600 + DRAIN 65 (0..64, `c3:212-216`) + FLIP 1 | **1,679** |
| FC | per layer SETUP 1 + PRE 17 (`fc:223-231`) + tiles x16 + DRAIN 65 (`fc:242-249`); C5 595 + F6 179 + OUT 99 + FLIP 1 | **874** |

- II = the C3 busy time, **1,679 cycles** (MODEL). This matches the measured 16,792,505 busy cycles / 10,000 = **1,679.25 cycles/img** (SIM, `LH/build/sim10k.log:3`).
- The serial latency, C1+C3+FC = 1,631+1,679+874 = 4,184 cycles (MODEL), is close to the board busy count of 4,144.7 cycles/img (§4). Pixel writes starve the board, so it runs about one image at a time.
- S12's estimate was II 1,616, 61,881 img/s, 38.7 µs latency (MODEL, `S12:183`). It left out the 64-clock drains (`S12:257`).

### 1.3 Buffers (inter-layer data = 5-bit levels only; `ARCHITECTURE.md:46`)

| Buffer | Shape (`cpsnn_lane_mem` WORDS x LANES x BITS) | Copies | Bits | Source |
|---|---|---|---|---|
| Image levels (28x28) | 28 x 28 x 5 | 2 (ping-pong) | 2 x 3,920 | `LH/rtl/cpsnn_lenet_core.v:56-58` |
| pool1 (6x14x14) | 14 x 14 x 5 per channel, 6 ch | 2 | 2 x 5,880 | `core.v:94-97` |
| X = pool2 (400 levels) | 64 x 8 x 5 | 2 | 2 x 2,560 | `core.v:135-137` |
| Y (C5 out), Z (F6 out) | 64 x 8 x 5 each | 1 each | 2 x 2,560 | `core.v:144,148` |
| Result FIFO | 16 x 144 bits (pred 4 + 10x14-bit counts) | 1 | 2,304 | `core.v:168-171`; counts `fc:46` |
| C1 / C3 windows | C1: 6 rows x 40-bit shadow; C3: 750-bit shadow + win | - | - | `c1:70`, `c3:73` |

Window prefetch: C1 reads 6 rows during the current tile. Padding is done with row and column masks on read (`ARCHITECTURE.md:64`; `c1:67-69`). C3 reads 5 rows of all 6 channels (`c3:7-9`; `ARCHITECTURE.md:71`). FC reads 8 levels per clock (`ARCHITECTURE.md:77`). Distributed RAM is 1,456 LUTs (`BRD/utilization.rpt:38`). Every buffer above is LUTRAM (DOC inference from the `cpsnn_lane_mem` header, `LH/rtl/cpsnn_lane_mem.v:3-4`).

### 1.4 Gate-code storage (EXACT from shapes; storage from RTL)

| Layer | Gates (synapses) | Bits (x4) | Storage |
|---|---|---|---|
| C1 | 6x25 = 150 | 600 (608-bit reg) | FFs |
| C3 | 16x150 = 2,400 | 9,600 | FFs |
| C5 | 400x120 = 48,000 | 192,000 | BRAM |
| F6 | 120x84 = 10,080 | 40,320 | BRAM |
| OUT | 84x10 = 840 | 3,360 | BRAM |
| **FC subtotal** | 58,920 | **235,680** | 16 RAMB36 (allocated 1024x512 = 524,288 bits; 624 rows used = 319,488 bits incl. padding) |
| **Total** | **61,470** (matches `ARCHITECTURE.md:3`) | **245,880 bits = 30,735 B** | all on chip |

The figure "235,680 bits" is the **FC gates only**, not the whole network (see Open questions).

### 1.5 Thresholds (16 per neuron, serially compared; `{dir, T}` words)

| Layer | Neurons | Thresholds | T width | Memory (WORDS x LANES x BITS) | Source |
|---|---|---|---|---|---|
| C1 | 6 | 96 | 9 | 16x6x10 | `c1:11,49-52` |
| C3 | 16 | 256 | 12 | 16x16x13 | `c3:13,49-53` |
| C5, F6 | 120, 84 | 1,920 + 1,344 (3,584 words incl. padding to 14 blocks x16) | 14 | 256x16x15 | `fc:20-21,71` |
| OUT | 10 | none (argmax) | - | - | `ARCHITECTURE.md:80` |

`cpsnn_threshold_serial`: latches the count on `start`, then takes 16 beats, one threshold per beat, and counts the passes (c >= T, or c <= T if dir_down). It is not a search, because C5 neuron 50 has a descending list (`LH/rtl/cpsnn_threshold_serial.v:1-6,24`). The 16 beats overlap the next tile (`ARCHITECTURE.md:28`). Instances: 48 (C1) + 16 (C3) + 16 (FC) = 80 (count from `c1:155`, `c3:144`, `fc:170` generate loops).

### 1.6 Host interface (AXI4-Lite slave only, M_AXI_GP0, 128 KB at 0x43c00000, AXI_ADDR_WIDTH 17)

Sources: `LH/rtl/cpsnn_lenet_axil_top.v:1-9`; `LH/fpga/microzed/bd_lenet.tcl:2-3` ("No HP port: the model is on chip and images go through the register window").

| Item | Words | Source |
|---|---|---|
| Model: C1 gates 19 + C1 thr 96 + C3 gates 300 + C3 thr 256 + FC thr 3,584 + FC gates 9,984 (624 rows x16) | **14,239** (sum checked) | `LH/rtl/cpsnn_lenet_regs.vh:11-17`; `LH/tools/pack_model.py:6-11` |
| model.bin on board | 57,004 B = 14,251 words = 14,239 + 6 records x 2 header words (addr, n) | `BRD/board_run_10k.log:18`; `pack_model.py:116-122` |
| Image | 196 words (4 raw uint8 pixels each) + 1 IMG_COMMIT write; quantised in PL (4 `cpsnn_quantizer`s) | `regs.vh:8,16`; `core.v:46-49` |
| Result | RESULT_PRED 1 + RESULT_CNT 10 words, then a pop via CONTROL | `regs.vh:3,9-10`; `ARCHITECTURE.md:85` |
| Counters | CYCLES (clocks with any engine busy), IMAGES, CAPABILITY 0x4c4e3501 "LN5 v1" | `regs.vh:5-7,18`; `BRD/board_run_10k.log:28` |

No AXI master and no DDR traffic. The top has only `s_axi_*` ports (`axil_top.v:13-28`), and the header says "nothing goes through DDR" (`axil_top.v:3`).

## 2. Primitives

| Module | Parameters | Behaviour | Source |
|---|---|---|---|
| `cpsnn_gate_row` | Q (lanes; 25/150/128), W (count width; 5/8/8) | `z[i] <= gate[4i+3-{x[i],r}]` feeds the popcount; latency x->count 4 clk | `LH/rtl/cpsnn_gate_row.v:1-21` |
| `cpsnn_popcount` | N, W | 3 register stages: groups of 6 bits -> 3-bit sums; groups of 4 -> 5-bit sums; chained add (max 7 terms at N=150); latency 3 | `LH/rtl/cpsnn_popcount.v:1-30` |
| `cpsnn_threshold_serial` | W (9/12/14) | see §1.5 | `LH/rtl/cpsnn_threshold_serial.v` |
| `cpsnn_lane_mem` | WORDS, LANES, LANE_BITS | per-lane write enable, whole-word synchronous read; zero-initialised | `LH/rtl/cpsnn_lane_mem.v:1-35` |
| `cpsnn_quantizer` | - | m0 = #{k in 0..15 : 255(2k+1) < 32*pixel}, 16 constant comparisons | `LH/rtl/cpsnn_quantizer.v:1-15` |
| `debruijn4` | START=1 | Fibonacci LFSR x^4+x+1 plus a NOR term, period 16 | `LH/rtl/debruijn4.v:1-22` |

Gate select (`cpsnn_gate_row.v:17-19`), with the 4-bit code used directly as the truth table:
```verilog
always @(posedge clk)
    for (i = 0; i < Q; i = i + 1)
        z[i] <= gate[4*i + 3 - {x[i], r}];
```
Popcount structure (`cpsnn_popcount.v:22-25,27-28`):
```verilog
for (i = 0; i < 4*G2; i = i + 1)
    s1[i] <= (i < G1) ? (pb[6*i] + pb[6*i+1] + pb[6*i+2] + pb[6*i+3] + pb[6*i+4] + pb[6*i+5]) : 3'd0;
for (j = 0; j < G2; j = j + 1)
    s2[j] <= s1[4*j] + s1[4*j+1] + s1[4*j+2] + s1[4*j+3];
for (j = 0; j < G2; j = j + 1) acc = acc + s2[j];
count <= acc;
```
The engine accumulators (`acc` 9/12/14 bits) add row counts over the 16 clocks, and FC also adds them over the ib blocks (`c1:124,133`; `c3:110,119`; `fc:136,145`).

## 3. Implementation (Vivado v.2026.1, xc7z020clg400-1)

| Metric | OOC (SYNTH, post-synthesis, 10 ns) | Board build (SYNTH, routed, 100 MHz, PS7 included) |
|---|---|---|
| Slice LUTs | 26,057 (48.98%) | 26,167 (49.19%) |
| LUT as logic | 24,592 | 24,646 |
| LUTRAM | 1,465 (= 1,456 dist. RAM + 9 SRL) | 1,521 (= 1,456 dist. RAM + 65 SRL) |
| FF | 45,848 (43.09%) | 46,633 (43.83%) |
| BRAM tiles ("BRAM36") | 24 = 16 RAMB36E1 + 16 RAMB18E1 (17.14%) | 24 = 16 RAMB36E1 + 16 RAMB18E1 (17.14%) |
| DSP | 0 | 0 |
| Slices | n/a | 11,657 (87.65%) |
| WNS / TNS / WHS | +3.369 / 0 / +0.189 ns | +0.308 / 0 / +0.007 ns (summary: 0.307828) |
| fmax | 150.807 MHz (summary) = 1/(10-3.369) | derived 1/(10-0.308) = 103.2 MHz; run at 100 MHz (fixed by FSBL) |
| Critical path | FC `t_reg[3]` -> gate BRAM `ADDRBWRADDR[14]`: 5.806 ns (logic 1.845 / route 3.961), 6 levels (CARRY4 x2, LUT3-6) | FC `u_seq/state_reg[3]` -> `row[6].u_row/z_reg[11]/D`: 9.387 ns (logic 0.642 / route 8.745 = 93.2%), 1 LUT6: the de Bruijn state fans out to 2,048 comparators |
| DRC | - | "Checks found: 0" |
| Bitstream | - | "write_bitstream Complete!" |

Sources: `OOC/summary.txt:1-10`; `OOC/utilization.rpt:34-39,77-81,92`; `OOC/utilization.rpt` primitives section (RAMB36E1 16, RAMB18E1 16); `OOC/timing_summary.rpt:141`; `OOC/timing_paths.rpt:15-25`. `BRD/summary.txt:1-13`; `BRD/utilization.rpt:10,35-40,76,106-110,121`; `BRD/timing_summary.rpt:145`; `BRD/timing_paths.rpt:15-25`; `BRD/drc.rpt:27`. The top-10 routed paths are 10x FC seq->z_reg, 5x C3 seq->z_reg, 4x AXI wdata -> FC gate BRAM, and 1x -> FC thr BRAM (grep of `BRD/timing_paths.rpt`).

BRAM mapping (MODEL inference from the RTL shapes): the 16 RAMB36 are the FC gate store (16 lanes x 1024x32 = 32 Kb each). The 16 RAMB18 are the FC threshold store (16 lanes x 256x15). No hierarchical (per-engine) utilisation report exists: `grep -ci hierarch` on both utilization.rpt files returns 0. STATUS lists which registers survived synthesis: FC 2,048 lane registers, C3 9,600 gate bits, C1 1,200 lanes (`LH/docs/STATUS.md:12`, DOC). S12's per-block estimate (MODEL, `S12:185-197`) is LUT 26,210, FF 44,937, BRAM36 48.

## 4. Verification

| Check | Value | Label | Source |
|---|---|---|---|
| Verilator, 10,000 images, model + images via AXI4-Lite | pool1 11,760,000 (0 bad), pool2 4,000,000 (0 bad), C5 1,200,000 (0 bad), F6 840,000 (0 bad), OUT counts 100,000 (0 bad), pred 0 bad; pred==golden 10000/10000; PASS | SIM | `LH/build/sim10k.log:3-5` |
| Per-boundary counts check | 10k x 6x14x14 = 11.76M; 10k x 400; 10k x 120; 10k x 84; 10k x 10 | EXACT | derived |
| Sim busy cycles | 16,792,505 total = 1,679 per image; wall 16,803,496 cycles (1,680.3/img) | SIM | `sim10k.log:3` |
| Sim runtime | walltime 156.258 s, Verilator 5.050 | SIM | `sim10k.log:7-8` |
| iverilog 20 images (`make`) | PASS | SIM/DOC | `STATUS.md:8` |
| Board accuracy | **9896/10000 = 98.96%**; predictions differing from golden: 0; count vectors differing: 0 | BOARD | `BRD/board_run_10k.log:32` |
| Model load | 14,239 words in 2.8 ms (derived: 5.09 Mword/s = 20.3 MB/s) | BOARD | `board_run_10k.log:29` |
| End-to-end | 10,000 images in 415.6 ms wall = **24,060 img/s** (41.56 µs/img) | BOARD | `board_run_10k.log:30` |
| Accelerator busy | 41,446,641 busy cycles = 41.4 µs/img = 4,144.7 cycles/img (24,127 img/s while busy) | BOARD | `board_run_10k.log:31` |
| Compute-bound throughput | 100e6 / 1,679.25 = **59,550 img/s**; STATUS quotes 59,560 (= 100e6/1,679), i.e. 16.8 µs/img | SIM-derived | `STATUS.md:9`; `sim10k.log:3` |
| Input hashes | sha256 golden/images/labels/model/driver listed | BOARD | `board_run_10k.log:20-24` |

The end-to-end rate is limited by the PS writing 196 pixel words per image over AXI4-Lite (`STATUS.md:29,35`). At 24,060 img/s that is 784 B x 24,060 = 18.9 MB/s of image data (derived).

## 5. Derived metrics

| Quantity | Formula / inputs | Value | Label |
|---|---|---|---|
| Synapse evaluations (MAC-equivalents)/img | C1 28x28x6x25 = 117,600; C3 10x10x16x150 = 240,000; C5 48,000; F6 10,080; OUT 840 | **416,520** | EXACT |
| Hardware lane-slots/img | 98x1,200 + 100x2,400 + 39x2,048 | 437,472 (utilisation 95.2%) | EXACT |
| Gate-bit evaluations/img | 416,520 x 16 clocks | 6,664,320 | EXACT |
| Equivalent GOPS, compute-bound | 2 x 416,520 x 59,560 | **49.6 GOPS** (49.62) | derived (SIM rate) |
| Equivalent GOPS, end-to-end | 2 x 416,520 x 24,060 | **20.0 GOPS** (20.04) | derived (BOARD rate) |
| Equivalent GOPS, while busy | 2 x 416,520 x 24,127 | 20.1 GOPS | derived (BOARD) |
| Gate-code bytes | 61,470 x 4 bit / 8 | 30,735 B (FC only 29,460 B) | EXACT |
| Model bytes loaded once | 14,239 x 4 | 56,956 B (57,004 B file incl. headers) | EXACT |
| Off-chip parameter traffic per image | no AXI master, no HP port; model loaded once at boot | **0 B/img** | DOC + RTL (`axil_top.v:3`, `bd_lenet.tcl:2-3`) |
| Per-image host traffic | 196 image words + 1 commit + 11 result reads + 1 pop | ~209 AXI-Lite accesses/img (`STATUS.md:35` says "196 + 12") | DOC |

## 6. Power

**No power data.** No `report_power` output exists in `BRD/` or `OOC/`. The only "power" hits in `LH/fpga` are comments about board power cycling (`probe_hw.tcl:3`, `program_microzed.tcl:6,24`). There are no board power measurements in `board_run_10k.log`. A paper power number would need a new Vivado `report_power` run on the routed checkpoint, or a board measurement. Both are outside this read-only task.

## Self-check (re-opened the source for each)

| # | Number | Re-verified at |
|---|---|---|
| 1 | 98.96% (9896/10000), 0 pred / 0 count mismatches | `BRD/board_run_10k.log:32` |
| 2 | 24,060 img/s, 415.6 ms | `board_run_10k.log:30` |
| 3 | 41,446,641 busy cycles, 41.4 µs/img | `board_run_10k.log:31` |
| 4 | 14,239 words, 2.8 ms | `board_run_10k.log:29`; sum in `regs.vh:11-17` |
| 5 | 1,679 cycles/img (16,792,505) | `build/sim10k.log:3` |
| 6 | Sim per-boundary counts, all 0 bad | `sim10k.log:4` |
| 7 | Board LUT 26,167 / LUTRAM 1,521 / FF 46,633 / BRAM 24 / DSP 0 | `BRD/summary.txt:5-9`; `BRD/utilization.rpt:35,40,106,121` |
| 8 | Board WNS 0.307828 | `BRD/summary.txt:10`; `timing_summary.rpt:145` (0.308) |
| 9 | OOC LUT 26,057 / FF 45,848 / WNS 3.369 / fmax 150.807 | `OOC/summary.txt:4-10` |
| 10 | Routed critical path 9.387 ns, route 8.745 | `BRD/timing_paths.rpt:23` |
| 11 | OOC critical path 5.806 ns, 6 levels | `OOC/timing_paths.rpt:23-24` |
| 12 | 61,470 gates; 235,680 FC bits | `ARCHITECTURE.md:3,26`; recomputed |
| 13 | Lanes 1,200 / 2,400 / 2,048; tiles 98 / 100 / 39 | `c1:4-5`, `c3:4-5`, `fc:1-3,55-57` |
| 14 | 196 image words | `regs.vh:16`; `pack_model.py:13` |
| 15 | DRAIN/PRE lengths (II derivation) | `c3:189-216`, `c1:205-232`, `fc:223-249` |

## Open questions / inconsistencies

1. **235,680 bits is not the total.** `ARCHITECTURE.md:26` says "4 bits/synapse, all 235,680 bits on chip". That equals FC only (58,920 x 4, also `S12:148`). The full network is 61,470 x 4 = **245,880 bits**. The extra 10,200 bits are C1/C3 codes held in FFs. Use 245,880 bits (30.7 KB) for "all gate codes on chip".
2. **Throughput rounding.** STATUS gives 59,560 img/s = 100e6/1,679. With the unrounded 1,679.25 cycles/img from `sim10k.log:3` the rate is 59,550. The difference is negligible; quote "1,679 cycles/img, ~59.6k img/s".
3. **II wording.** `ARCHITECTURE.md:48` says C3 takes "about 1,700 cycles/img". The FSM gives 1,679 exactly (13+1,600+65+1), which matches the simulation. S12's 1,616 II / 61,881 img/s was a pre-RTL MODEL.
4. **BRAM count.** S12 planned 48 BRAM36, with 32 BRAM36 for both networks' FC gates (`S12:147,197`). The build uses 24 tiles (16 RAMB36 + 16 RAMB18), holding only the LeNet FC gates. The "bram36 24" in summary.txt counts block-RAM tiles, not RAMB36 primitives.
5. **OOC is post-synthesis, not post-route.** Its 150.8 MHz fmax is a synthesis estimate. After routing, the critical path moves to the de Bruijn state fan-out (routing is 93% of the delay). At 100 MHz the routed slack is only +0.31 ns (~103 MHz implied). For a paper, report 100 MHz routed and treat 150.8 MHz as OOC synthesis only.
6. **Board busy (41.4 µs) vs compute (16.8 µs).** The CYCLES counter counts clocks with any engine busy. On the board, pixel writes starve the pipeline, so it runs near single-image latency: 4,145 measured vs 4,184 from the FSM sum. The 41.4 µs is therefore not a compute metric. The compute-bound 59.6k img/s comes only from simulation. **No board measurement at full pipeline occupancy exists.**
7. **Stale S12 details.** S12 describes a padded 32x32 C1 buffer (`S12:130`) and dual-port reads over 15 clocks for C3 (`S12:137-138`). It also estimates FC busy at 672/1,616 cycles (`S12:162`). The RTL uses an unpadded 28x28 buffer with masks, 5 row reads, and an FC busy time of 874 cycles.
8. **No per-engine utilisation.** No hierarchical utilisation report exists, so an engine-level LUT/FF breakdown would need `report_utilization -hierarchical` on `OOC/post_synth.dcp`. That requires Vivado, which was not run.
9. **Power** is unavailable (see §6).
10. The result read per image is "1 + 10 words then pop" (`ARCHITECTURE.md:85`) but "12 words" in `STATUS.md:35`. It is 11 reads + 1 CONTROL write, so both agree once the pop write is counted.
