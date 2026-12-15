# VGG16 gate accelerator (cpsnn/vgg_hardware) — fact sheet

Root `R = /Users/sheng/Downloads/vgg/cpsnn/vgg_hardware`; paths below are relative to R unless absolute.
`REP = artifacts/reports`. Kinds: BOARD, SIM, EXACT, MODEL, SYNTH, DOC, DERIVED (formula shown).
Scratch scripts (read-only reuse of `tools/pack_model.py` `load_model/plan/packets` + the `cost_model.py` formulas):
`/private/tmp/claude-501/-Users-sheng-Downloads-vgg/c2e28b64-f85d-406c-8f19-8acf2428c7f9/scratchpad/{perlayer.py,derived.py}`.

## 1. Architecture parameters

| item | value | kind | source |
|---|---|---|---|
| Engine array | P = 16 output channels x Q = 256 patch lanes = 4,096 gate lanes; one tile = 16 clocks (L = 16) | RTL/DOC | tools/cost_model.py:13; docs/ARCHITECTURE.md:12; rtl/cpsnn_vgg_engine.v:1-2, 170-181 (`cpsnn_gate_row #(.Q(256), .W(9))`) |
| Loop order | for ob (16-ch output block): for image b: for position: for ib (256-lane input block) | RTL | rtl/cpsnn_vgg_engine.v:2; docs/ARCHITECTURE.md:13 |
| Batch | B = 2 (build parameter); capability reg reports "VG16, batch 2" | RTL/BOARD | rtl/cpsnn_vgg_axil_top.v:10; rtl/cpsnn_vgg_core.v:5; build/board_run_converted_f143_1000.log:27 |
| Gate lane | z = 4:1 mux on constant bit indices of the 4-bit code: `x ? (r ? g[0] : g[1]) : (r ? g[2] : g[3])`, registered, then popcount | RTL | rtl/cpsnn_gate_row.v:1-7, 19-23 |
| s(t)/B2S replication | B2S_COPIES = 16: one debruijn4 + 256 comparators `s < m` per row (dont_touch/keep) | RTL | rtl/cpsnn_vgg_engine.v:19, 160-181 |
| Accumulator | 17 bit (max count 4,608 x 16 = 73,728); 16 serial threshold units, 16 clocks | DOC | docs/ARCHITECTURE.md:24, 49 |
| Activation word | 16 channels x 5 bit = 80 bit; patch order (ky, kx, channel) so a 256-lane block = 16 consecutive words | RTL/DOC | rtl/cpsnn_vgg_act_mem.v:28; docs/ARCHITECTURE.md:16; tools/pack_model.py:4-6 |
| Activation store | 24,576 words x 80 bit = 3 banks x 8,192 (block RAM); batch-2 map needs 18,432 words (input 2 slots x 2 x 1,024 + regions 8,192 + 4,096 + 2,048) | RTL / EXACT | rtl/cpsnn_vgg_core.v:6; rtl/cpsnn_vgg_act_mem.v:20-21, 28; `cost_model.py` output last line; perlayer.py "act words 18432" |
| Activation BRAM | 60 RAMB36 (3 x 8,192 x 80 b; 8Kx4 mode -> 20 per bank) | DOC + DERIVED | docs/ARCHITECTURE.md:37; derived 3 x 80/4 = 60 (no hierarchical utilization report exists) |
| Gate buffer | 1,024 rows x 1,024 bit (16 lanes x 64 bit), ping-pong halves of 512 rows (`g_waddr = {half, i[12:4]}`); largest packet n_ib = 18 -> 288 rows; 16 x n_in x 4 b <= 294,912 b per ob | RTL | rtl/cpsnn_vgg_core.v:129-132 (`cpsnn_lane_mem #(.WORDS(1024), .LANES(16), .LANE_BITS(64), .REG_ADDR(1), .REG_WRITE(1))`); rtl/cpsnn_vgg_fetcher.v:44-93 (line 29 of the excerpt); docs/ARCHITECTURE.md:13 |
| Gate-buffer BRAM | 32 RAMB36 (1 Mbit) | DOC + DERIVED | docs/ARCHITECTURE.md:33; 60 + 32 = 92 = measured BRAM36 (REP/*/summary.txt:9) |
| Threshold buffer | 32 words x 16 lanes x 18 b (= 2 halves x 16 rows x 16 thresholds), distributed RAM | RTL | rtl/cpsnn_vgg_core.v:133-135; docs/ARCHITECTURE.md:34 |
| Packet (per layer, per ob) | n_ib x 16 rows x 1,024 b gates (lane q nibble at bits 4q; padded lanes/rows/channels = gate 0 FALSE) + 16 x 16 x 64-b threshold beats `{dir<<31 | T}`; bytes = n_ib x 2,048 + 2,048 | EXACT | tools/pack_model.py:3-7, 74, 104-118; rtl/cpsnn_vgg_fetcher.v:1-7 |
| Descriptor (8 x 32-b words/layer, AXI4-Lite at 0x1000, 16 layers max) | w0 log2G[2:0], log2H[5:3], log2W[8:6], pool[9], 1x1 readout[10], last[11]; w1 n_ob[7:0], n_ib[15:8], log2Ho[23:16], log2Wo[31:24]; w2 in_base; w3 image stride[15:0] / input-slot stride[31:16]; w4 out_base; w5 out image stride; w6 packet bytes; w7 reserved | DOC/EXACT | docs/ARCHITECTURE.md:62-69; tools/pack_model.py:75-77; rtl/cpsnn_vgg_regs.vh:16 |
| AXI read master | HP0, 64-bit; ARLEN = 15 (16 beats), ARSIZE = 3 (8 B), INCR -> 128-B bursts; MAX_OUTSTANDING = 4; RREADY held high | RTL | rtl/cpsnn_axi4_reader.v:1-5, 35-37; rtl/cpsnn_vgg_axil_top.v:11 |
| Fetcher | sequential; packets stored in (layer, ob) order; wraps layers so the next batch's first packets prefetch | RTL | rtl/cpsnn_vgg_fetcher.v:1-7, 82 |
| Issue lead | LEAD = 5 (2 address pipeline + 2 memory + 1 slack); ob/layer preamble 16 + LEAD = 21 clocks | RTL | rtl/cpsnn_vgg_engine.v:9, 18, 285-287 |
| Cost-model ob overhead | 60 clocks per ob (drain + preamble) | MODEL | tools/cost_model.py:14 |
| Image input | AXI4-Lite window 0x8000, 1,024 words/img `{b,g,r}`; 3 on-chip quantizers to 0..16 | RTL | rtl/cpsnn_vgg_regs.vh:17; rtl/cpsnn_vgg_core.v:77-79 |
| Gate stream load | 10.44 MB into DDR 0x30000000 in 119 ms (converted); 7.95 MB in 94 / 91 ms (trained/probe) | BOARD | build/board_run_converted_f143_1000.log:28; REP/microzed_vgg_f100_v1_20260911_2006/board_run_1000.log:50; deploy_completed_cpsnn_vgg16_1000.log:44 |

## 2. Per-layer table — CONVERTED model (16 descriptors), B = 2

`n_in16` = hardware fan-in (channels rounded up to 16, x9 taps); compute = n_ob x (B x pos x n_ib x 16 + 60); fetch = bytes/8/0.6 clocks (cost_model.py:47-53).
Util = real slots / (compute x 4096); fc1/fc2 are 3x3 on 1x1 with only the centre tap non-FALSE, so their effective util is 1/9 of the slot util.
Kind: MODEL (cost_model formulas) on EXACT geometry from `pack_model.plan` (perlayer.py output).

| layer | Cin->Cout | HW in | pool | n_in16 | n_ib | n_ob | pkt B | bytes/batch | compute clk/batch | fetch clk @0.6 | bound | util | gates stored | MACs/img |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|
| conv0 | 3->64 | 32 | 0 | 144 | 1 | 4 | 4,096 | 16,384 | 131,312 | 3,413 | calc | 0.105 | 1,728 | 1,769,472 |
| conv1 | 64->64 | 32 | 1 | 576 | 3 | 4 | 8,192 | 32,768 | 393,456 | 6,827 | calc | 0.750 | 36,864 | 37,748,736 |
| conv2 | 64->128 | 16 | 0 | 576 | 3 | 8 | 8,192 | 65,536 | 197,088 | 13,653 | calc | 0.748 | 73,728 | 18,874,368 |
| conv3 | 128->128 | 16 | 1 | 1,152 | 5 | 8 | 12,288 | 98,304 | 328,160 | 20,480 | calc | 0.899 | 147,456 | 37,748,736 |
| conv4 | 128->256 | 8 | 0 | 1,152 | 5 | 16 | 12,288 | 196,608 | 164,800 | 40,960 | calc | 0.895 | 294,912 | 18,874,368 |
| conv5 | 256->256 | 8 | 0 | 2,304 | 9 | 16 | 20,480 | 327,680 | 295,872 | 68,267 | calc | 0.997 | 589,824 | 37,748,736 |
| conv6 | 256->256 | 8 | 1 | 2,304 | 9 | 16 | 20,480 | 327,680 | 295,872 | 68,267 | calc | 0.997 | 589,824 | 37,748,736 |
| conv7 | 256->512 | 4 | 0 | 2,304 | 9 | 32 | 20,480 | 655,360 | 149,376 | 136,533 | calc | 0.987 | 1,179,648 | 18,874,368 |
| conv8 | 512->512 | 4 | 0 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 296,832 | 259,413 | calc | 0.994 | 2,359,296 | 37,748,736 |
| conv9 | 512->512 | 4 | 1 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 296,832 | 259,413 | calc | 0.994 | 2,359,296 | 37,748,736 |
| conv10 | 512->512 | 2 | 0 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 75,648 | 259,413 | DDR | 0.975 | 2,359,296 | 9,437,184 |
| conv11 | 512->512 | 2 | 0 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 75,648 | 259,413 | DDR | 0.975 | 2,359,296 | 9,437,184 |
| conv12 | 512->512 | 2 | 1 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 75,648 | 259,413 | DDR | 0.975 | 2,359,296 | 9,437,184 |
| fc1 | 512->512 | 1 | 0 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 20,352 | 259,413 | DDR | 0.906 slot / 0.101 eff | 2,359,296 (262,144 real) | 262,144 |
| fc2 | 512->512 | 1 | 0 | 4,608 | 18 | 32 | 38,912 | 1,245,184 | 20,352 | 259,413 | DDR | 0.906 slot / 0.101 eff | 2,359,296 (262,144 real) | 262,144 |
| OUT | 512->10 | 1 | 0 | 512 | 2 | 1 | 6,144 | 6,144 | 124 | 1,280 | DDR | 0.323 | 5,120 | 5,120 |
| **total** | | | | | | 329 | | **10,442,752** | **2,817,372** (1,408,686/img) | | | 0.8816 slot / **0.8700 eff** | 19,434,176 | **313,725,952** |

Converted model, modelled throughput with per-ob overlap `max(compute, fetch)` = 3,847,947 clk/batch: 51.98 img/s @100 MHz, 64.97 @125, 74.25 @142.857; compute-only bound 70.99 img/s @100 MHz (MODEL, perlayer.py).
The packet-stream bytes that `pack_model.packets()` produces (10,442,752) equal board/gates.bin (`ls -la build/board/gates.bin` -> 10442752) and the upload size (build/board_run_converted_1000.log:26). EXACT.

**TRAINED model** (`completed_cpsnn_vgg16`, 14 descriptors). conv0–conv12 and OUT have the same geometry, packet sizes, compute and bound as the rows above; there is no fc1/fc2. OUT util in cost_model.py is 52% because it assumes cout = 16 (cost_model.py:24); with the 10 real outputs it is 0.323.

| quantity | value | kind | source |
|---|---|---|---|
| compute clk/batch | 2,776,668 = 27.8 ms @100 MHz (1,388,334/img) | MODEL | `python tools/cost_model.py` (default) total line; docs/STATUS.md:102 |
| gate stream | 7.95 MB/batch (7,952,384 B), 3.98 MB/img | MODEL/EXACT | cost_model output; perlayer.py `packet stream bytes 7952384` |
| overlap time | 33.3 ms/batch -> 60.1 img/s @100 MHz; compute-only 72.0 img/s | MODEL | cost_model output |
| @142.857 MHz | 23.3 ms/batch -> 85.8 img/s; compute-only 102.9 img/s | MODEL | `cost_model.py --mhz 142.857143` |
| B = 1 | 42.7 img/s @100 MHz (7.95 MB/img) | MODEL | `cost_model.py --batch 1` |
| avg lane util | 0.8812 (ARCHITECTURE "88%") | MODEL | perlayer.py; docs/ARCHITECTURE.md:84 |
| DDR-bound layers | conv10, conv11, conv12, OUT | MODEL | cost_model output |

## 3. Workload and gate counts

| quantity | converted | trained | kind | source |
|---|--:|--:|---|---|
| MACs/img (true synapses x positions) | 313,725,952 | 313,201,664 | EXACT | perlayer.py (fc1/fc2 counted as 512x512 centre tap) |
| Gate configurations stored (network.json) | 19,434,176 | 14,715,584 | EXACT | modeling/completed_cpsnn_vgg16*/model/network.json `gate_configurations` |
| Real synapses (fc as 512x512) | 15,239,872 = 19,434,176 - 2 x (2,359,296 - 262,144) | 14,715,584 | DERIVED | derived.py |
| Non-FALSE gates (stored) | 11,909,596 (FALSE 38.72%) | 13,756,198 (FALSE 6.52%) | EXACT | perlayer.py; network.json gate '0' fraction 0.38718 / 0.06520 |
| Output blocks (sum n_ob) | 329 | 265 | EXACT | derived.py |
| Packet bytes per batch | 10,442,752 | 7,952,384 | EXACT | perlayer.py |
| Packet bytes per image (B = 2) | 5,221,376 | 3,976,192 | DERIVED | /2 |
| Measured DDR bytes per image | 5,221,384 (652,673,024 beats x 8 / 1,000) | 3,976,200 (497,025,024 x 8 / 1,000) | BOARD | build/board_run_converted_f143_1000.log:30; REP/microzed_vgg_f100_v1_20260911_2006/deploy_completed_cpsnn_vgg16_1000.log:46 |
| Network accuracy, exact integer closed form, 10k | 91.35% | 80.10% | EXACT | network.json `accuracy_on_10000_test_images`; docs/STATUS.md:11, 23 |

Stream composition, converted: 9,717,088 B of 4-bit codes (of which 2,097,152 B are the FALSE off-centre fc taps) + 673,792 B of thresholds (329 x 2,048) + 51,872 B of lane/row padding (conv0 7,328; conv1 6,144; conv2 12,288; conv3 8,192; conv4 16,384; OUT 1,536) = 10,442,752. Trained: 7,357,792 + 542,720 + 51,872 = 7,952,384. DERIVED, checked exactly.

## 4. Implementation per bitstream (xc7z020clg400-1, top cpsnn_vgg_axil_top)

| bitstream | clk MHz | LUT (%) | LUTRAM | FF (%) | BRAM36 | DSP | F7/F8 | WNS ns | TNS ns | WHS ns | board |
|---|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|---|
| v1_20260911_2006 | 100 | 31,452 (59.12) | 369 | 49,243 (46.28) | 92 | 0 | 8,250 / 3,237 | +0.100 (0.099910) | 0 | 0.013 | yes |
| v2_b2s16_20260912_1854 | 125 | 39,387 | 373 | 49,407 | 92 | 0 | – | **-0.922** | -1,847.688 | 0.013 | no (failed timing) |
| v3_mux_20260912_1909 | 125 | 20,672 (38.86) | 368 | 49,715 (46.72) | 92 | 0 | 328 / 164 | +0.089 (0.089157) | 0 | 0.009 | yes |
| v4_addr_20260912_1933 | 142.857 | 20,710 | 368 | 51,080 | 92 | 0 | – | **-0.122** | -3.967 | 0.012 | no (failed timing) |
| **v5_fetch_20260912_1941** | **142.857** | **20,756 (39.02)** | 368 | **51,095 (48.02)** | **92 (65.71%)** | **0** | 330 / 165 | **+0.094** (0.093949) | 0 | 0.012 | yes |

Kind SYNTH. Sources: REP/microzed_vgg_*/summary.txt:3-12; utilization.rpt:35-44 (LUT/FF/F7/F8), 106-109 (BRAM: all RAMB36E1, 0 RAMB18), 120 (DSP); timing_summary.rpt:143-145.
TNS endpoints: 99,636 (v1) / 100,309 (v3) / 100,362 (v5).
v5 primitives: FDRE 51,017, LUT6 16,565, RAMD32 462, CARRY4 438, RAMB36E1 92 (REP/microzed_vgg_f142.857143_v5_fetch_20260912_1941/utilization.rpt, "8. Primitives").
Static fmax implied by WNS (DERIVED 1000/(T - WNS)): v1 101.0, v3 126.4, v5 144.8 MHz.

Worst setup path (timing_paths.rpt:15-24 in each dir):

| bitstream | source -> destination | data path | levels |
|---|---|---|---|
| v1 | u_eng/u_seq/state_reg[1] -> row[10].u_row/z_reg[211] (s(t) -> B2S -> gate mux) | 9.636 ns (logic 2.270, route 7.366 = 76%) | 8 (LUT2/3/4/6, MUXF7, MUXF8) |
| v2 | u_eng/lact_reg[1087] -> b2s[10].row[0].u_row/z_reg[217] | 8.920 ns | 9 (incl. 2 MUXF7 + 2 MUXF8) |
| v3 | u_core/d3_reg[3] -> u_act/bank[2].ra_reg[12] (activation address arithmetic) | 7.546 ns | 9 (CARRY4 = 5) |
| v4 | u_fetch/f_layer_reg[1] -> g_wlane_reg[6]/CE (fetcher descriptor lookup) | 6.232 ns | 7 |
| v5 | u_eng/tile_count_reg[15][10] -> res_pred_reg[0]/CE (readout argmax) | 6.333 ns | 7 |

Timing-closure changes (DOC: docs/STATUS.md:27-58; RTL confirms each):
1. v1 -> v3 (125 MHz). (a) `cpsnn_gate_row.v`: constant-index 4:1 mux replaces the part-select `gate[4*i + 3 - {x,r}]`, which Vivado built as a fanout-35 decode plus a MUXF7/F8 chain (rtl/cpsnn_gate_row.v:5-7, 22). **Effect: LUT 31,452 -> 20,672 (-10,780, -34.3%), F7 8,250 -> 328, F8 3,237 -> 164.** STATUS:37-38 calls this "about 10k LUT". (b) B2S_COPIES = 16 plus a one-hot shadow write enable and `max_fanout` on the tile swap, `half` and `g_rdata` (engine.v:19, 59, 134-136; core.v:108). (c) The last read-address register is replicated inside each memory bank or lane (act_mem.v:23-29; lane_mem.v:9-16 REG_ADDR). v2 had (b) without (a): LUT 39,387, WNS -0.922.
2. v3 -> v5 (142.857 MHz). (a) `in_base` is registered, and `in_base + i_b*in_stride` moves to address stage A (core.v:101-103). (b) Per-lane registered gate-buffer writes via REG_WRITE (core.v:130; lane_mem.v:15-16). (c) The fetcher latches n_ib*256 and n_ob per packet (fetcher.v line 22 of the excerpt: `gate_beats <= {f_n_ib, 8'd0}; n_ob_r <= f_n_ob`). (d) `log2_hw` and `log2_howo` are registered. v4 lacked (c): WNS -0.122, with the worst path in the fetcher.
3. Clock setting: the FSBL sets FCLK0 = 100 MHz. `FCLK_DIV=8/7` rewrites FPGA0_CLK_CTRL, and the logs read back 0x00100800 / 0x00100700 (build/board_run_converted_f125_1000.log:25-26; f143 log:25-26; STATUS:42-43).

Earlier OOC synthesis runs, 10 ns target (SYNTH; REP/ooc_vgg_*/summary.txt):
- #1 `195733`: LUT 31,525, BRAM36 112, WNS -2.199 ns, fmax 81.974 MHz.
- #2 `200135_piped`: 31,548 LUT, 112 BRAM36, fmax 108.096 MHz.
- #3 `200625_lead5`: LUT 31,656, FF 48,557, BRAM36 92, WNS +2.17 ns, fmax 127.714 MHz.

## 5. Verification

### 5.1 Verilator (20 images = 10 batches, every layer's output words + OUT counts + predictions)

| model | log | batch cycles (per img) | packet wait | DDR beats | checked | result |
|---|---|---|---|---|---|---|
| converted | build/sim_completed_cpsnn_vgg16_converted.log:1-2, 18-22 | 33,792,685 (1,689,634) | 5,539,525 (16.39%) | 13,053,600 (104 MB) | 229,760 layer words, 200 OUT counts, 20 preds: 0 bad | PASS; Verilator 5.050, 272.3 s walltime |
| trained | build/sim_completed_cpsnn_vgg16.log:1-2, 16-20 | 30,492,438 (1,524,621) | 2,661,738 (8.73%) | 9,940,641 (79 MB) | 228,480 words, 200 counts, 20 preds: 0 bad | PASS |

- The sim_timing{,2,3,4}_* re-runs after the timing edits give identical cycle counts and 0 bad words (build/sim_timing*_completed_cpsnn_vgg16*.log:1, 18). SIM.
- modeling/completed_cpsnn_vgg16_converted/results/verilator_20.log is byte-identical to the converted sim log (`cmp`).
- A first converted sim with an 8 MB DDR model failed: the 10.44 MB preload wrapped (build/sim_completed_cpsnn_vgg16_converted_FAIL_ddrmodel8MB.log; sim/tb_vgg_top.v:40-42, now 16 MB).

### 5.2 Board runs (MicroZed 7020; 1,000 CIFAR-10 test images each; all AXI error 0)

| run | model | bitstream | accuracy | pred / count-vector mismatches | wall ms | img/s end-to-end | batch cycles | cycles/img | packet wait | DDR beats (MB) | driver MB/s | true MB/s | measured clock |
|---|---|---|---|---|--:|--:|--:|--:|--:|---|--:|--:|--:|
| A | probe (untrained) | v1 100 | 170/1000 = 17.00% | 0 / 0 | 15,112.8 | 66.17 | 1,511,235,540 | 1,511,235.5 | 119,700,540 (7.9%) | 497,025,024 (3,976.2) | 263 | 263.1 | 100.0 |
| B | trained | v1 100 | **806/1000 = 80.60%** | 0 / 0 | 15,112.8 | **66.17** | 1,511,234,119 | 1,511,234.1 | 119,699,119 (7.9%) | 497,025,024 (3,976.2) | 263 | 263.1 | 99.997 |
| C | converted | v1 100 | **916/1000 = 91.60%** | 0 / 0 | 16,673.6 | **59.97** | 1,667,323,907 | 1,667,323.9 | 254,665,907 (15.3%) | 652,673,024 (5,221.4) | 313 | 313.2 | 99.998 |
| D | converted | v3 125 | **91.60%** | 0 / 0 | 13,359.6 | **74.85** | 1,669,904,430 | 1,669,904.4 | 257,246,430 (15.4%) | 652,673,024 (5,221.4) | 313* | **390.8** | 124.997 |
| E | converted | v5 142.857 | **91.60%** | 0 / 0 | 11,712.9 | **85.38** | 1,673,221,182 | 1,673,221.2 | 260,563,182 (15.6%) | 652,673,024 (5,221.4) | 312* | **445.8** | 142.853 |

Sources: A = REP/microzed_vgg_f100_v1_20260911_2006/board_run_1000.log:49-53; B = …/deploy_completed_cpsnn_vgg16_1000.log:43-47; C = build/board_run_converted_1000.log:30-34; D = build/board_run_converted_f125_1000.log:25-31; E = build/board_run_converted_f143_1000.log:25-31. BOARD.
Measured clock (DERIVED) = batch cycles / wall seconds, e.g. E: 1,673,221,182 / 11.7129 s = 142.853 MHz. True MB/s (DERIVED) = beats x 8 / wall seconds, e.g. E: 5,221,384,192 / 11.7129 = 445.8 MB/s.
\*The driver always converts at 100 MHz, so its "ms/img at 100 MHz" and "MB/s" fields are wrong for D and E (logs line 30).
Accelerator time per image: 16.67 / 13.36 / 11.71 ms (C/D/E); the latency of a batch of 2 is 2 x cycles/img (E: 23.4 ms, DERIVED).

**Cross-check (DERIVED, derived.py).** Cycles/img minus wait/img is 1,412,658 for the converted model in the sim and in all three board runs, and 1,391,535 for the trained model in the sim and on the board. Only packet wait differs between sim and board. These non-wait cycles exceed the cost-model compute by 0.28% (converted: vs 1,408,686) and 0.23% (trained: vs 1,388,334).
Average DDR rate is about 0.39 beats/clock (652,673,024 / 1,667,323,907 = 0.3914 at 100 MHz; 0.3901 at 142.857 MHz).

## 6. Derived metrics (DERIVED, formulas shown)

| metric | value | formula / inputs |
|---|---|---|
| Equivalent GOPS, converted | 37.63 (C) / 46.96 (D) / **53.57 (E)** | 2 x 313,725,952 MAC/img x img/s (59.97 / 74.85 / 85.38) |
| Equivalent GOPS, trained | 41.45 (B) | 2 x 313,201,664 x 66.17 |
| Peak array GOPS | 51.20 / 64.00 / 73.14 at 100 / 125 / 142.857 MHz | 2 x 4,096 lanes x f / 16 clocks |
| Achieved / peak | 73.5% / 73.4% / 73.2% (C/D/E); 81.0% (B) | GOPS / peak |
| Average lane utilization (compute cycles only) | converted 0.8700 effective (0.8816 counting FALSE fc taps); trained 0.8812 | Σ real slots x 16 x B / (Σ compute x 4,096), perlayer.py |
| Gate codes vs 8-bit weights, converted network | 7,619,936 B (4 b x 15,239,872) vs 15,239,872 B -> 0.50x | real synapses; the stored stream with padding, FALSE fc taps and thresholds is 10,442,752 B = 0.685x the 8-bit weights |
| Gate codes vs 8-bit weights, trained | 7,357,792 B vs 14,715,584 B -> 0.50x | |
| Off-chip parameter traffic per image | 5,221,376 B (B = 2) vs 7,619,936 B for 8-bit weights at the same B = 2 (15,239,872 at B = 1) | bytes/batch / B |
| Throughput vs clock | 59.97 -> 74.85 -> 85.38 img/s = 1.248x / 1.424x for a clock ratio of 1.25x / 1.4286x | cycles/img grows 0.16% / 0.35% through packet wait |

## 7. Power

None exists. `fpga/microzed/bd_vgg.tcl:166-171` emits only utilization, timing summary/paths/top200, DRC and the XSA; there is no `report_power` and no hierarchical utilization. docs/yolo_hw_map.md:206 and 552 confirm this.

## Self-check (re-opened after drafting)

| # | number | re-opened source | status |
|---|---|---|---|
| 1 | 85.38 img/s, 1,673,221,182 cycles, 260,563,182 wait, 91.60%, 0/0 | build/board_run_converted_f143_1000.log:29-31 | confirmed |
| 2 | 74.85 img/s, 1,669,904,430 cycles | build/board_run_converted_f125_1000.log:29-31 | confirmed |
| 3 | 59.97 img/s, 1,667,323,907 cycles, 652,673,024 beats | build/board_run_converted_1000.log:32-34 | confirmed |
| 4 | trained board 806/1000, 66.17 img/s, 1,511,234,119 cycles | REP/microzed_vgg_f100_v1_20260911_2006/deploy_completed_cpsnn_vgg16_1000.log:45-47 | confirmed |
| 5 | v5 LUT 20,756, LUTRAM 368, FF 51,095, BRAM36 92, DSP 0, WNS 0.093949 | REP/microzed_vgg_f142.857143_v5_fetch_20260912_1941/summary.txt:5-10 | confirmed |
| 6 | v3 LUT 20,672, FF 49,715, WNS 0.089157 | REP/microzed_vgg_f125_v3_mux_20260912_1909/summary.txt:5-10 | confirmed |
| 7 | v1 LUT 31,452, LUTRAM 369, FF 49,243, WNS 0.099910 | REP/microzed_vgg_f100_v1_20260911_2006/summary.txt:5-10 | confirmed |
| 8 | sim converted 1,689,634/img, 229,760 words 0 bad | build/sim_completed_cpsnn_vgg16_converted.log:1, 18 | confirmed |
| 9 | sim trained 1,524,621/img, 228,480 words 0 bad | build/sim_completed_cpsnn_vgg16.log:1, 16 | confirmed |
| 10 | P, Q, L = 16, 256, 16; OB overhead 60 | tools/cost_model.py:13-14 | confirmed |
| 11 | BATCH 2, MAX_OUTSTANDING 4, ACT_WORDS 24,576 | rtl/cpsnn_vgg_axil_top.v:10-11; rtl/cpsnn_vgg_core.v:5-6 | confirmed |
| 12 | ARLEN 15, ARSIZE 3; LEAD 5; B2S_COPIES 16 | rtl/cpsnn_axi4_reader.v:35-36; rtl/cpsnn_vgg_engine.v:18-19 | confirmed |
| 13 | gate configurations 14,715,584 / 19,434,176 | network.json (python read) | confirmed |
| 14 | packet stream 10,442,752 B = gates.bin | perlayer.py; `ls -la build/board/gates.bin` | confirmed |
| 15 | F7/F8 8,250/3,237 -> 328/164; BRAM 92 RAMB36E1, 0 RAMB18 | utilization.rpt:43-44, 106-109 (v1, v3, v5) | confirmed |

## Open questions / inconsistencies

1. **LEAD / preamble.** docs/ARCHITECTURE.md:47-48 says LEAD = 3 with a 19-clock preamble. The RTL has LEAD = 5 and a 16 + LEAD = 21-clock preamble (engine.v:9, 18, 285-287), and STATUS.md:97-99 records the 3 -> 4 -> 5 history. Resolved: use the RTL, LEAD = 5.
2. **Stale bytes and budget in ARCHITECTURE.md.** Lines 14 and 85 give "7.95 MB/batch"; that is the trained model only, and the converted model streams 10,442,752 B. The §4 BRAM budget "≈95/140" compares with 92 measured. Its "≈13.5k LUT array" cannot be checked because no hierarchical utilization report exists.
3. **Trained sim cycles/img.** STATUS.md:93 gives 1,524,457 (4 images, ideal DDR) and STATUS.md:114 gives 1,524,637. The primary 20-image log says 1,524,621 (build/sim_completed_cpsnn_vgg16.log:1). Use 1,524,621.
4. **Sim DDR settings are not recorded.** STATUS.md:94 claims "latency 20 clocks + 30% random bubbles". The testbench defaults are READ_DELAY 8 and RANDOM_BUBBLE 0 unless DDR_DELAY/DDR_BUBBLE are defined (sim/tb_vgg_top.v:42-43). The logs do not print the defines, and the Makefile has only an iverilog target (Makefile:30-32). Unresolved; don't quote the sim packet-wait % as a DDR-stress result without checking.
5. **Driver output at 125 / 142.857 MHz.** For runs D and E the driver's "ms/img at 100 MHz", "img/s" and "MB/s (313/312)" fields assume 100 MHz. The true rates are 390.8 and 445.8 MB/s, consistent with STATUS.md:36 (~391) and :50 (~446). Measured clock = cycles/wall assumes the batch-running counter spans the whole wall time; STATUS.md:112-116 says the image writes (~0.3 ms) are hidden.
6. **Extra DDR beats.** Board DDR beats exceed the packet stream by exactly 1,024 beats (8,192 B) per 1,000-image run for both models (converted: 652,673,024 - 500 x 1,305,344). This is consistent with prefetching the next batch's first two 4,096-B conv0 packets after the wrap (fetcher.v:6-7). Sim shows +8 beats/img for the same reason.
7. **The cost model is pessimistic and trained-only.** At 0.6 beat/clock it predicts 60.1 img/s (trained) and 51.98 img/s (converted, my extension) at 100 MHz; the board gives 66.17 and 59.97. `cost_model.py` hard-codes the trained CFG (line 12) with OUT cout = 16 (line 24), so it cannot model fc1/fc2; the converted table reuses its formulas via `pack_model.plan`. ARCHITECTURE.md:84 "compute bound 72 img/s" is for the trained model.
8. **n_layers / `last` bit.** The register comment says N_LAYERS = "(14)" (regs.vh:11). The converted model writes 16 into a 4-bit field (= 0); the last layer is detected as `n_layers - 1` = 15 by wraparound (core.v:194; fetcher.v:82; STATUS.md:19). Descriptor bit w0[11] "last" (ARCHITECTURE.md:65) is never set by pack_model.py:75 and is not read by the RTL.
9. **GOPS definition.** Equivalent GOPS count fc1/fc2 as their 512x512 true MACs, but the hardware spends 3x3 slots on them (effective util 0.101). With a slot-based count, converted MACs would be 317,920,256 per image (DERIVED: 313,725,952 + 2 x (2,359,296 - 262,144) = 313,725,952 + 4,194,304 FALSE off-centre taps). State which definition the paper uses.
10. **Accuracy subsets.** Board accuracy is on the first 1,000 test images (91.60% / 80.60%). The 10k exact accuracies are 91.35% / 80.10%, and the board matches golden bit-exactly on its subset. STATUS.md:72 notes that the trained checkpoint was selected on test accuracy (epochs 26-29).
11. **Duplicate logs.** modeling/completed_cpsnn_vgg16_converted/results/board_run_1000*.log differ from the build/ logs only in reboot-banner noise; the result lines are identical (diff). verilator_20.log is byte-identical to the converted sim log.
12. **Minor.** STATUS.md header is dated 2026-09-11 but contains 09-12 results. STATUS.md:100 gives OOC #3 LUT as "≈31.5k"; its summary.txt says 31,656.
13. **Power.** No power data (section 7). Any power or energy-efficiency claim needs a new `report_power` run (vectorless, low confidence) or a board measurement.
