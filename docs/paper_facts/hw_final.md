# Final hardware facts (2026-09-14) — supersedes the throughput/resource numbers in lenet_hw.md and vgg_hw.md

Sources: `lenet_hardware/docs/STATUS.md`, `lenet_hardware/docs/ARCHITECTURE.md` (§0 v2–v4),
`vgg_hardware/docs/STATUS.md`, `vgg_hardware/docs/ARCHITECTURE.md` (§0 v6, v7), board logs named below.
Tags: BOARD (measured on the MicroZed), SIM (Verilator), IMPL (post-route report), DERIVED (arithmetic on the above).

## LeNet-5 v4 (bitstream `microzed_lenet_f142.857143_v7d_poolpipe_20260914`, directly trained model 98.96 %)

| Item | Value | Tag / source |
|---|---|---|
| Clock | 142.857 MHz (1000 MHz / 7), default Vivado implementation strategy | IMPL |
| C1 engine | 4x6 output block x 6 channels = 144 rows x 25 lanes = 3,600 lanes; 35 tiles/img; gates in LUTRAM (pairs of channels 2p, 2p+1); each output row compares only its 5-row window | ARCHITECTURE §0 v4 |
| C3 engine | 3 adjacent positions of one output row x 16 channels = 48 rows x 150 lanes = 7,200 lanes; 40 tiles/img; 6x5x7 shared window; gates in LUTRAM, one slot, written once at model load | ARCHITECTURE §0 v3/v4 |
| FC engine | 24 neurons (12 row pairs) x 128 lanes = 3,072 lanes; C5 5, F6 4, OUT 1 neuron blocks, 25 tiles/img; gates in 2-slot LUTRAM, filled from a BRAM gate store one tile ahead | ARCHITECTURE §0 v3/v4 |
| Gate lanes total | 13,872 | DERIVED |
| Cycles per image per stage | C1 ~614, C3 657 (bottleneck), FC ~590 | ARCHITECTURE §0 v4 |
| Next image starts in C3 as soon as the last tile's counts latch (4-entry pooling queue) | | ARCHITECTURE §0 v4 |
| Image input / results | accelerator reads images from DDR over HP0 (896 B/img, one 112-beat burst) and writes 32 B/img of results back | ARCHITECTURE §0 v2 |
| SIM, all 10,000 images, batch DMA | 6,571,384 cycles = 657 cycles/img; pool1/pool2/C5/F6/OUT/predictions 0 mismatches; also with DDR latency 40 + 30 % random stalls | STATUS v4 |
| BOARD 10,000 images | 9,896/10,000 = 98.96 %, 0 prediction and 0 OUT-count-vector differences from golden | `build/board_v7d_10k.log` |
| BOARD accelerator cycles | 6,571,412 cycles = 657 cycles/img = 4.60 us/img -> 217,392 img/s | STATUS v4 |
| BOARD batch wall time | 10,000 images in 46.0 ms (DMA start to last result; images already in DDR) = **217,375 img/s** | STATUS v4 |
| Model load | 18,304 words in 2.9 ms (AXI4-Lite) | STATUS v4 |
| IMPL | LUT 42,784 (80.4 %), LUTRAM 10,978 (63 % of SLICEM), FF 48,976, Slice 12,595 (94.7 %), BRAM36 24, DSP 0, WNS +0.086 ns, TNS 0 | STATUS v4 |
| RAM32M | FC 516, C3 1,232 | STATUS v4 |
| Earlier versions on the board | v1 (100 MHz, AXI4-Lite pixels): 24,060 img/s end to end, 1,679 cycles/img SIM; v2d (batch DMA, gates in FFs): 166,070 img/s; v3 (C3/FC gates in LUTRAM): 166,067 img/s | STATUS |
| v2d vs v3 (same 860 cycles/img, 142.857 MHz) | LUT 40,807 -> 29,724; FF 57,996 -> 32,778; Slice 99.7 % -> 69.2 %; v2d needed Performance_ExplorePostRoutePhysOpt, v3 closes with the default strategy (WNS +0.091) | STATUS v3 |
| Synapse evaluations / img | 416,520 (unchanged, lenet_hw.md) | EXACT |
| Equivalent GOPS at 217,375 img/s | 2 x 416,520 x 217,375 = 181.1 | DERIVED |
| Array peak | 13,872 lanes x 142.857 MHz / 16 x 2 = 247.7 GOPS; useful share 73.1 % | DERIVED |
| Lane slots / img | C1 35x3,600 + C3 40x7,200 + FC 25x3,072 = 490,800; useful 416,520 = 84.9 % | DERIVED |
| GOPS per thousand LUTs | 181.1 / 42.784 = 4.23 | DERIVED |

## VGG16 v7b (bitstream `microzed_vgg_f142.857143_v7b_fc1x1_hp2_20260913`, converted model 91.35 % exact)

| Item | Value | Tag / source |
|---|---|---|
| Engine | P = 32 rows (output channels) x Q = 256 lanes = 8,192 gate lanes | ARCHITECTURE §0 v6 |
| Gate storage | dual-output RAM32M (`cpsnn_gate_pair`): rows 2p, 2p+1 share X and R, one LUT holds both truth tables at address {slot, X, R}; O6/O5 are the two synapses; 6 synapses per RAM32M; 2 slots (running / next tile); 1,376 RAM32M | ARCHITECTURE §0 v6, STATUS v6 |
| Gate words | truth-table bit planes, 16 words per tile; each word carries the slot of its tile | ARCHITECTURE §0 v6 |
| Gate buffer | 1024 words x 2048 bits, ~64 BRAM36, ping-pong halves; threshold buffer alongside | ARCHITECTURE §0 v6 |
| Activation store | 24,576 words x 80 bits (60 BRAM36), 16 channels per word | ARCHITECTURE §1 |
| fc1, fc2 | native 1x1 (only the centre tap is fetched, n_ib 18 -> 2); counts, thresholds and goldens unchanged | ARCHITECTURE §0 v7 |
| DDR readers | HP0 + HP2; each packet split in halves (lanes/rows 0-15, 16-31), one per port | ARCHITECTURE §0 v7 |
| Packets | 8.35 MB per batch of 2 (v6b: 10.45 MB) | STATUS v7 |
| B2S | s(t) and comparators replicated per row pair and 64 lanes (identical sequences) | ARCHITECTURE §0 v6 |
| SIM 20 images | 775,133 cycles/img, 0 mismatches | STATUS v7 |
| BOARD 1,000 images | 916/1,000 = 91.60 %, 0 prediction and 0 count-vector differences; **185.49 img/s**; repeated twice bit-identically | `build/board_run_v7b_f143_1000_retry.log`, `_retry2.log` |
| BOARD cycles | 770,132,953 batch cycles / 1,000 img = 770,133 cycles/img; packet wait 71,946,953 cycles = 9.3 % | retry.log |
| BOARD DDR | 521,986,048 beats x 8 B = 4,175.9 MB per 1,000 images = 4,175,888 B/img; ~774 MB/s at 142.857 MHz (the driver prints 542 MB/s scaled to 100 MHz) | retry.log, STATUS |
| First v7b board run | hung (994/1,024 beats, AXI error); recurred 2026-09-15 on a fresh reboot + program with the old script: FETCH_BEATS 994, AXI_ERROR 1, AFI0 and AFI2 read FIFOs at 10, the signature of LeNet v2's first run | STATUS v7, lenet STATUS v2 |
| AFI reset fix (2026-09-15) | `board_run.sh` pulses FPGA_RST_CTRL 0x00F0000F then 0 before every run; rerun 91.60 %, 0 differences, 185.49 img/s, 770,130,249 cycles, axi error 0 | `build/board_run_v7b_f143_1000_afireset_20260915.log` |
| IMPL | LUT 27,859 (52.4 %), LUTRAM 6,065, FF 29,929, BRAM36 124 (88.6 %), DSP 0, WNS +0.051 ns | STATUS v7 |
| Batch 4 | would need 154 BRAM36 of 140 | memory / STATUS |
| Evolution on the board (converted model, 1,000 images, all 91.60 %, 0 mismatches) | v1 100 MHz 59.97; v3 125 MHz 74.85; v5 142.857 MHz 85.38; v6b 136.29; v7b 185.49 img/s | STATUS |
| Synapse evaluations / img | 313,725,952 (fc1/fc2 as 512x512) | vgg_hw.md |
| Equivalent GOPS at 185.49 img/s | 116.4 | DERIVED |
| Array peak | 8,192 x 142.857 MHz / 16 x 2 = 146.3 GOPS; useful share 79.6 % | DERIVED |
| GOPS per thousand LUTs | 116.4 / 27.859 = 4.18 | DERIVED |

## Weighted SC baseline vs VGG16 v7b (DERIVED; baseline caveats in baseline.md still apply)

| Item | Weighted SC | v7b | Ratio |
|---|--:|--:|--:|
| Cycles / img | 12,888,914 | 770,133 | 16.7x fewer |
| img/s | 7.76 (100 MHz) | 185.49 (142.857 MHz) | 23.9x |
| Lanes | 1,600 | 8,192 | 5.12x |
| Lane-cycles / img | 2.06e10 | 6.31e9 | 3.27x fewer |
| LUT (whole design) / per lane | 37,193 / 23.2 | 27,859 / 3.40 | 25 % fewer / 6.8x fewer per lane |
| FF | 35,370 | 29,929 | 15 % fewer |
| BRAM36 (equivalent) | 84 (70 RAMB36 + 28 RAMB18) | 124 | +40 |
| Parameter bytes / img | 33.2 MB | 4.18 MB | 7.95x fewer |

## Peers (DERIVED from peer table numbers)
- LeNet-5: 217,375 / 170 (Muthappa) = 1,279x the images per second.
- VGG16: 185.49 vs Zhao BinaryNet 168 img/s (d) = 1.10x; FINN-R CNV 2.9k img/s (d) = 15.6x ours.

## VGG16 v7b, all 10,000 test images on the board (2026-09-25)

| Item | Value | Tag / source |
|---|---|---|
| Bitstream, clock | `microzed_vgg_f142.857143_v7b_fc1x1_hp2_20260913`, FCLK_DIV=7 (142.857 MHz) | BOARD |
| Bundle | 10,000 images, same gates.bin / desc.bin as the 1k bundle (sha256 equal); images, golden, labels copied to the SD card through a card reader | `vgg_hardware/build/board_10k` |
| Accuracy | 9,135 / 10,000 = **91.35 %**, 0 predictions and 0 OUT-count vectors differing from golden, AXI errors 0 | BOARD, `vgg_hardware/build/board_run_v7b_f143_10000_20260925.log` |
| Wall time | 10,000 images in 53,909.6 ms = **185.50 img/s** end to end | BOARD |
| Cycles | driver prints 3,406,345,946 (32-bit counter wrapped once): 7,701,313,242 cycles = 770,131 cycles/img; packet wait 719,453,242 cycles = 9.3 %; DDR beats wrapped likewise (924,874,752 + 2^32 = 5,219,842,048 beats = 4.18 MB/img) | BOARD + DERIVED |
