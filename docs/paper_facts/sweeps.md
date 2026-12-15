# Fault injection and VGG16 design-space sweeps (2026-09-23 .. 2026-09-25)

Sources (all under `../modeling/` unless noted; commits f0d8f3b, 9d92507 on branch cpsnn):
`results/fault_injection/{lenet,vgg}/sweep.json|log` (experiments/fault_injection.py),
`results/vgg_stream_lengths/` (scan.json, scan.log, runs/*.json), `results/vgg_gate_sets/` (summary.json, runs/*.json),
`results/vgg_array/sweep.json` + `../vgg_hardware/artifacts/reports/ooc_array_P{16,32,64}_20260925_004738/`,
`results/vgg_conversion/streams/*.json`, `results/lenet_conversion/streams/*.json`, `results/streams_summary.json`.
Tags: EXACT (closed-form integer model, identical to the hardware), MODEL (cycle / resource model), SIM-FAULT (fault
simulation on the integer model), OOC (Vivado out-of-context report), DERIVED.

## 1. Fault injection (SIM-FAULT)

Setup. One fault site at a time, every bit flipped independently with probability p. Transient sites are redrawn per
image, parameter faults are one fault map per trial shared by all images. LeNet-5: the deployed directly trained gate
LeNet-5, 10,000 MNIST test images, 2 trials per transient point, 50 fault maps per parameter point. VGG16: the deployed
converted VGG16, first 2,000 CIFAR-10 test images, 1 trial per transient point, 10 fault maps per parameter point (8 for
the protection schemes). The clean path of the fault simulator matches the golden counts (LeNet all 10k, VGG 2k: 0
mismatches). Binomial count model checked against literal bit flips on C1 (mean and variance agree: 12.28 vs 12.28,
7.35 vs 7.33).

Designs. sc = the gate network (16-bit streams per synapse, 5-bit level words in activation memory, 4-bit codes).
tern = the same function in binary: each synapse adds the 6-bit two's-complement term alpha*a + beta*b (same memories).
int8 = the FP32 teacher with BN folded, per-channel int8 weights, 8-bit activations (LeNet: int8 tanh*127; VGG: uint8
ReLU, per-layer scale from test images 5000-5511, labels unused) and raw uint8 pixels.
Clean accuracy: LeNet sc 98.96 %, int8 99.13 %; VGG (2k images) sc 91.40 %, int8 93.40 %.
Constant gates (alpha = beta = 0) are treated as folded into the thresholds (no stream, no partial product).

Sites: stream = every synapse output bit entering the APC; pp = every bit of every 6-bit partial product; b2s = every
bit of an operand stream as read for one window position (shared by the output channels reading it); read = every bit
of the 5-bit level word per read; act = stored activation words; param = stored parameters (gate codes: 4 bits; VGG
fc1/fc2 centre taps only, as stored by v7b; int8 weights: 8 bits). stream_comp = stream faults with the thresholds
moved to T' = (1-2p) T + p N (expected count under flips), N = 16 x active synapses.

Flip probability at which accuracy is 1 point below clean (log-linear interpolation between sweep points, DERIVED):

| Site | LeNet-5 sc | LeNet-5 reference | VGG16 sc | VGG16 reference |
|---|---|---|---|---|
| synapse output: stream vs 6-bit partial product | 3.15e-2 | 1.02e-3 (tern) | 3.09e-3 | 1.42e-4 (tern) |
| same, thresholds shifted | 3.31e-2 | | 6.76e-3 | |
| operand read: stream vs 5-bit word | 3.41e-2 | 5.04e-3 (tern) | 3.26e-3 | 1.03e-3 (tern) |
| activation memory: 5-bit level vs INT8 | 4.04e-3 | 6.97e-3 (int8) | 4.22e-4 | 4.04e-4 (int8) |
| parameter memory: 4-bit code vs INT8 weight | 1.73e-3 | 9.23e-4 (int8) | 3.71e-4 | 3.08e-3 (int8) |

Ratios (DERIVED): synapse output LeNet 31x, VGG 22x (48x with shifted thresholds); operand read LeNet 6.8x, VGG 3.2x.

Selected points (mean accuracy %, VGG16):
- stream: p = 1e-2 62.80, 3e-2 10.35; shifted thresholds: 1e-2 89.75, 3e-2 81.55, 1e-1 33.90.
- partial product: p = 1e-3 70.95, 3e-3 28.15, 1e-2 10.35.
- LeNet stream: 1e-1 83.89; shifted 1e-1 91.06. LeNet partial product 3e-3 86.68, 1e-2 43.37.

Gate-memory protection, VGG16 (per stored bit, check bits included; mean over 8 fault maps; p at -1 pt DERIVED):

| Scheme | Storage overhead | p = 1e-3 | p = 3e-3 | p = 1e-2 | p at -1 pt |
|---|---|---|---|---|---|
| unprotected 4-bit codes | 0 | 87.62 | 69.65 | 21.13 | 3.71e-4 |
| + known-p threshold offset only | 0 | 84.17 | 72.03 | 42.70 | 3.17e-4 |
| parity, detected code -> FALSE | +25 % | 9.90 | -- | -- | 1.0e-4 (90.24 % at 1e-4, 56.83 % at 3e-4) |
| SEC-DED (72,64), 16 codes per word | +12.5 % | 91.29 | 87.51 | 53.20 | 1.30e-3 |
| SEC-DED + threshold offset | +12.5 % | 91.28 | 89.96 | 57.98 | 2.08e-3 |
| Hamming (7,4) per code | +75 % | 91.56 | 91.03 | 88.61 | 4.11e-3 |
| INT8 weights, unprotected | 0 | 93.29 | 92.51 | 87.21 | 3.08e-3 |

Threshold offset: expected count change of each output from the fault-free codes and p (with ECC: the decoder's
measured residual flip rate), inputs at their calibrated mean levels. Static faults: large spread between fault maps
(std 10-15 points at p = 1e-2).

## 2. VGG16 cycle model (MODEL)

`experiments/vgg_stream_length_cost.py`: v7b loop order, P = 32 x 256 lanes, B = 2, packet = n_ib x 16 x P x 8 bytes
of codes + thresholds, per output block max(compute, fetch of next packet), 60 clocks per output block, DDR 15.8 bytes
per clock fitted. All-16: 768,446 cycles/img = 185.9 img/s vs board 770,130 cycles/img (185.49 img/s): 0.2 %.
conv10-12, fc1, fc2, OUT are DDR-bound at all-16.
Tile floors in v7b: 16 gate words per tile written 1 per clock, one threshold compared per clock -> shorter streams
give no speed-up (768,446 cycles/img for all-8 as for all-16). "Widened": 4 gate words and 4 thresholds per clock.

## 3. VGG16 per-layer stream lengths (EXACT for accuracies, MODEL for img/s on the widened RTL, B = 2)

Search on test_a (first 5,000 CIFAR-10 test images), report on test_b (other 5,000). FP32 ceiling (teacher with input and
activations on the chosen levels, ranges recalibrated per length) at all-16: 92.20 % on test_a.
One boundary changed (ceiling on test_a): input of conv1 (paper numbering; conv0 in repo) L=8 86.80 %, L=4 71.22 %,
L=32 93.20 %; every hidden-layer input at L=4 >= 92.06 %, at L=2 >= 90.78 %.
Converter regression: all-16 through the per-layer code reproduces 91.35 % with bit-identical gates.

| Ls (inputs of conv1..conv13, fc1, fc2, readout) | img/s (widened) | synapse-clocks | test_b % | exact (10k) % |
|---|---|---|---|---|
| 16 everywhere | 185.9 | 100 % | 91.68 | 91.35 |
| 16-16-16-8-16-8-8-8-8-8-16-16-16-16-16-16 | 251.7 | 67 % | 91.24 | -- |
| 16 then 8 everywhere | 301.8 | 50 % | 90.90 | -- |
| 16-4-8-8-16-4-8-8-8-8-16-16-16-16-16-16 | 316.9 | 52 % | 90.32 | -- |
| 16-4-8-4-8-4-4-8-8-8-16-16-16-16-16-16 | 365.0 | 43 % | 89.72 | -- |
| 16-4-4-4-4-4-4-8-8-8-16-16-16-16-16-16 | 387.3 | 40 % | 89.26 | -- |

Quote test_b for the non-16 rows (the choices were searched on test_a).
The greedy path on the ceiling stops at 48 % of the cycles (conv8-conv10 and the deeper layers turn DDR-bound).
Ceiling-to-converted gap grows from 0.9 to 1.4 points on the L = 4 choices. Two of the five runs show float-vs-integer
level mismatches (37 and 2,069 levels, 0 predictions): float rounding in the float simulator; accuracies are integer.

## 4. VGG16 gate sets (EXACT, all streams 16, full 10k test set)

The 16 codes form 9 functional classes (alpha, beta) once the constant folds into the thresholds. One representative
code per class; the conversion (same settings as the deployed model) is restricted to the set.

| Set | Classes | Bits | Entropy of use (bits) | Exact % | test_b % | DDR MB/img (v7b model) |
|---|---|---|---|---|---|---|
| all 16 | 9 | 4 | 3.43 | 91.35 | 91.68 | 4.18 |
| c9: one code per class | 9 | 4 | 2.29 | 91.52 | 91.62 | 4.18 |
| c7: no XOR / XNOR classes | 7 | 3 | 2.22 | 91.55 | 91.66 | 3.22 |
| c5x: 0, +-x, +-ReLU(x) | 5 | 3 | 2.05 | 90.35 | 90.12 | 3.22 |
| c5: 0, +-ReLU(x), +-ReLU(-x) | 5 | 3 | 1.94 | 86.88 | 87.10 | 3.22 |
| t3: 0, +-x (FALSE, X, NOT X) | 3 | 2 | 1.23 | 91.02 | 91.14 | 2.26 |
| r3: 0, +-ReLU(x) | 3 | 2 | 1.12 | 10.00 | 10.08 | -- |
| b2: +-x | 2 | 1 | 1.00 | 80.94 | 80.70 | 1.30 |

Deployed model (E_layer_recon) code use: XOR 0.4 %, XNOR 0.4 % (results/vgg_conversion/runs/E_layer_recon.log).
t3 uses FALSE for 66.9 % of the synapses. Throughput (MODEL): v7b 185.9 (4 b), 193.5 (3 b), 201.7 (2 b) img/s; widened
RTL with Ls 16-then-8: 301.8, 326.7, 350.9 img/s (2-bit + 16/8 accuracy not measured).

## 5. VGG16 array size (OOC, 142.857 MHz, xc7z020clg400-1, cpsnn_vgg_axil_top with generic P)

| P (rows) | Stage | LUT | LUTRAM | FF | BRAM36 | WNS ns | img/s (MODEL, v7b, B=2) |
|---|---|---|---|---|---|---|---|
| 16 | post-route | 14,828 | 3,065 | 17,996 | 92 | +0.057 | 101.6 |
| 32 | post-route | 27,302 | 6,009 | 29,256 | 124 | +0.031 | 185.9 |
| 64 | post-synthesis | engine alone 49,854 (P=32 engine: 25,221) | -- | -- | needs 188 (overflowed) | -- | 312.7 |

P=32 OOC vs v7b full system: LUT 27,302 vs 27,859, BRAM 124 vs 124. Per row (DERIVED from 16 -> 32): 779.6 LUT (184
LUTRAM), 703.8 FF, 2 BRAM36 of gate buffer; fixed ~2,354 LUT. img/s per kLUT: 6.85 (P=16), 6.81 (P=32). A gate pair
(two rows) = 874 LUT (530 logic + 344 LUTRAM). P=64 would need ~52,248 LUT (98 %) and 188 BRAM36 (124 with 2-bit codes):
does not fit. B=4 needs ~120 BRAM36 for activations alone.

## 6. Random-source arrangement (EXACT; LeNet-5 1024 calibration images, VGG16 4096, same conversion otherwise)

With A full-period (every state once per period) the activation encoding is exact whatever the order; the gate
functions depend only on n11(m) = #{t: A(t) < m, R(t) = 1}. Deployed R = [A < 8] = NOT s3: n11 = min(m, 8).
tapK: R = bit K of the same de Bruijn state (a different wire, no added logic): tap0 n11 = floor(m/2); tap1
0 0 0 1 2 2 2 3 4 4 4 5 6 6 6 7 8; tap2 0 0 0 0 0 1 2 3 4 4 4 4 4 5 6 7 8.
db_lfsr: R from an independent 4-bit LFSR per layer (other primitive polynomial), A de Bruijn with random start.
lfsr_lfsr: A also a 4-bit LFSR (period 15, never 0 -> the activation encoding is distorted).
ideal: independent streams in the infinite-length limit (n11 = m/2), float only.

| Arrangement | LeNet-5 exact % | VGG16 exact % (test_b) | VGG16 mean nMSE_z per layer |
|---|---|---|---|
| deployed (NOT s3) | 98.70 (same code and settings; paper's historical run 98.75) | 91.35 (91.68) | 0.0562 |
| tap2 (s2) | 98.75 | 92.04 (92.14) | 0.0496 |
| tap1 (s1) | 98.93 | 92.27 (92.30) | 0.0412 |
| tap0 (s0) | 98.85 | 92.56 (92.46) | 0.0382 |
| db_lfsr | 98.86 mean of 5 seeds (98.83-98.87) | 92.04 mean of 3 seeds (91.80-92.16) | 0.0413 |
| lfsr_lfsr | 98.81 mean of 5 seeds (98.70-98.88) | 85.35 (1 seed) | 0.1115 |
| ideal (float) | 98.89 | -- | -- |

tap0 VGG16 (92.56 %) is above the FP32 teacher with 17-level input and activations (92.27 %), by about one standard
error (0.28 points on 10k); that figure is the teacher's, independent of the gate family. Checks: every run 0 mismatches
between the integer model and the CPU closed form (100 images) and the two-stream clock-by-clock simulator (2 images for
VGG16; 1,000 images for the LeNet-5 tap runs, 13,026,000 values); tap2 VGG16 has 376 float-vs-integer level mismatches
(0 predictions). Not yet in RTL or on the board.

## 7. Post-training quantization baselines, same teacher (reviewer M3; EXACT = float model with 17-level activations)

`modeling/experiments/ptq_vgg16.py` -> results/ptq_vgg16/ptq.json|log; `experiments/gptq_gate_vgg16.py` -> gptq_gate.json|log.
Same FP32 teacher (black padding, 93.73 %), same 17-level input and activations with ranges recalibrated after every layer,
same 4,096 unlabeled calibration images (same permutation), at most 2^18 positions per layer, layers in order, BN kept as a
per-channel affine. Per-output-channel scales. rtn = nearest grid point with a per-channel MSE-optimal scale; +affine =
per-channel y = s z + t refit to the teacher's pre-BN output (the conversion's channel scale); gptq = Frantar et al.
(damping 1 %, blocks of 128) on the rtn grid. Full 10k CIFAR-10 test set (test_a / test_b in the json).
FP32 teacher with 17-level input and activations (no refit): 92.27 %.

| Weights | bits | rtn | rtn+affine | gptq+affine |
|---|---|---|---|---|
| int8 | 8 | 92.37 | 93.22 | 93.33 |
| int4 | 4 | 89.66 | 92.99 | 92.97 |
| int3 | 3 | 66.71 | 91.80 | 92.52 |
| ternary {-s,0,s} | 1.58 | 10.00 | 85.95 | 88.57 |
| binary {-s,s} | 1 | 10.00 | 27.46 | 55.64 |

Gate conversion (Algorithm 1): all 16 codes 91.35 (4 b), 7 codes 91.55 (3 b), ternary codes {FALSE, X, NOT X} 91.02 (2 b;
the same function class as "ternary" above). GPTQ + affine on the gate function class (ternary on [a; b], mapped to the
nine codes, exact integer model): 90.11 % (test_a 90.02, test_b 90.20); per-layer nMSE_z 0.040-0.142 vs 0.021-0.092 of
Algorithm 1 (E run). Consequences: at equal bits numeric int grids beat the gate class (int4 92.97 vs 91.35; int3 92.52
vs 91.55); on the same class Algorithm 1 beats GPTQ (91.02 vs 88.57 on ternary-on-m; 91.35 vs 90.11 on the gate class).
The affine refit alone lifts int8 to 93.22 %, above the 92.27 % "17-level ceiling": that figure is not an upper bound.

## 8. Selection protocol (reviewer M4)

`modeling/experiments/split_protocol.py` -> results/split_protocol.json. test_a = test images 0..4999 (choices only),
test_b = 5000..9999 (reports); no clean validation split exists because both teachers trained on their full training sets.

| Item | test | test_a | test_b |
|---|---|---|---|
| LeNet-5 direct gate training (no choice) | 98.96 | 98.48 | 99.44 |
| LeNet-5 conversion, gradient-free E (no choice) | 98.75 | 98.08 | 99.42 |
| LeNet-5 soft refinement G / G2 / H / H2 | 98.75 / 98.80 / 98.75 / 98.83 | 98.08 / 98.14 / 98.08 / 98.22 | 99.42 / 99.46 / 99.42 / 99.44 |
| VGG16 direct training (checkpoint picked on the full test set, only the picked one kept) | 80.10 | 80.04 | 80.16 |
| VGG16 conversion (deployed) | 91.35 | 91.02 | 91.68 |
| VGG16 R = s0 | 92.56 | 92.66 | 92.46 |

Choices remade on test_a: soft refinement -> H2 (same as before; +0.02 on test_b over gradient-free), reference stream ->
s0, gate sets within 0.1 pt of the full set on test_a -> 7 and 9 codes. Stream lengths were already searched on test_a.

## 9. Level-domain engine vs gate-stream engine (reviewer M1; SIM + OOC)

`vgg_hardware/rtl/cpsnn_vgg_engine_ld.v` (ENGINE=1 on cpsnn_vgg_core / axil_top): same ports, descriptors, schedule,
thresholds, pooling, writer, readout and gate buffer; each row evaluates 16 synapses per clock with the closed form
c = f11 a + f10 b + f01 (8 - a) + f00 (8 - b) from the 4-bit code and the 5-bit level, a 16-input adder tree, and the same
accumulator. No LUTRAM gate store, no B2S comparators, no de Bruijn generators. Gate words repacked (pack_model.py
--engine level: word w = codes of lanes 16w..16w+15 per row). Same throughput and counts by construction.
Verilator, converted VGG16: 20 images, 229,760 layer words, 200 OUT counts, 20 predictions 0 mismatches for both engines;
775,133 cycles/img for both (identical); level engine also 0 mismatches with DDR delay 20 + 30 % random stalls
(815,026 cycles/img). Logs: vgg_hardware/build/sim_{stream,level}_converted_n20_20260925.log, ..._ddrstress_...
OOC place and route at 7.0 ns (xc7z020clg400-1), cpsnn_vgg_axil_top, reports artifacts/reports/ooc_array_ld_P*_20260925_151253:

| Engine | P | Stage | LUT | LUTRAM | FF | BRAM36 | WNS ns | engine LUT |
|---|---|---|---|---|---|---|---|---|
| stream | 16 | route | 14,828 | 3,065 | 17,996 | 92 | +0.057 | 12,953 |
| level | 16 | route | 7,932 | 325 | 11,053 | 92 | +0.083 | 6,058 |
| stream | 32 | route | 27,302 | 6,009 | 29,256 | 124 | +0.031 | 25,221 |
| level | 32 | route | 13,434 | 517 | 17,873 | 124 | -0.025 (fmax 142.35 MHz) | 11,352 |
| stream | 64 | synth | -- | -- | -- | 188 needed | -- | 49,854 |
| level | 64 | synth | -- | -- | -- | 188 needed | -- | 29,002 |

DERIVED: at P = 32 level uses 2.03x fewer LUTs, 1.64x fewer FFs, 11.6x fewer LUTRAM, the same BRAM; per row 344 vs 780
LUT. The level P = 32 failing path is the activation read-address arithmetic shared by both engines (a_x -> act_raddr,
7 levels, 5 CARRY4), not the array. A 64-row level engine would need about 29.0k + 2.4k LUT (~59 %) but still 188 BRAM36
with 4-bit codes (124 with 2-bit codes). The stream datapath keeps the fault tolerance of Section 1 (the binary
partial-product and level-word sites model the level-domain datapath) and a cycle count proportional to L; the level
engine's cycles do not shrink with shorter streams.

Board (2026-09-25), level-domain engine, full system (PS7 + accelerator, same block design as v7b, ENGINE=1):
- `microzed_vgg_f142.857143_v8ld_level_20260925`: WNS -0.040 (readout argmax), not used. `..._v8ld_argmax_20260925`
  (two-stage argmax): WNS -0.036 (AXI-Lite register read path), run at 125 MHz only: 9,135/10,000 = 91.35 %, 0 prediction /
  0 count-vector mismatches, 61,546.4 ms = 162.48 img/s.
- **`..._v8ld_explore_20260925`** (same RTL, implementation strategy Performance_ExplorePostRoutePhysOpt): LUT 13,788,
  LUTRAM 573, FF 18,627, BRAM36 124, DSP 0, WNS +0.112 ns, TNS 0 at 142.857 MHz. Board, FCLK_DIV=7: **9,135/10,000 =
  91.35 %, 0 prediction and 0 OUT-count-vector mismatches, 53,909.5 ms = 185.50 img/s**, AXI errors 0; cycles
  3,406,335,401 + 2^32 = 7,701,302,697 = 770,130/img (stream v7b: 770,131).
- vs v7b (stream, full system): LUT 13,788 vs 27,859 (2.02x fewer), LUTRAM 573 vs 6,065, FF 18,627 vs 29,929 (1.61x
  fewer), BRAM 124 vs 124, same throughput and bit-identical outputs.
Logs: vgg_hardware/build/board_run_v8ld_argmax_f125_10000_20260925.log, board_run_v8ld_explore_f143_10000_20260925.log.

Addendum 2026-10-14 (SIM, local iverilog): `vgg_hardware/eval/ld_equiv/tb_ld_equiv.v` drives the real cpsnn_gate_pair
(Q = 256, RAM32M model, debruijn4 per 64 lanes) over one 16-clock tile and compares its two row counts with the level-domain
lane expression of cpsnn_vgg_engine_ld and with Proposition 1: 2 exhaustive tiles (16 codes x 17 levels) + 2,000 random tiles
= 2,002 tiles, 4,004 row counts, 0 stream-vs-level and 0 level-vs-closed-form mismatches (`eval/ld_equiv/ld_equiv_20261014.log`).
Note: the exhaustive tiles alone do not discriminate (sums over all 16 codes are invariant to truth-table permutations and to a
one-clock window shift), so the random tiles are the real test. The Vivado licence on the build host expired 2026-10-06, so the
OOC runs could not be repeated on 2026-10-14; the paper cites the 2026-09-25 artifacts (level P = 32: run 155720, final RTL;
level P = 16: run 151253, pre-retiming RTL, footnoted in the supplement table).

## 10. Estimated power, VGG16 accelerator (reviewer M2; ESTIMATE, not measured -- board measurement pending, write "xx")

Vivado 2026.1 report_power on the routed out-of-context accelerator (cpsnn_vgg_axil_top, P = 32, 142.857 MHz, typical
process, 25 C ambient; no PS7, no DDR, no board), switching activity from a Verilator SAIF of one batch of two converted
VGG16 images (1.55 M cycles; testbench clock 10 ns, SAIF durations scaled by 0.7 to the 7 ns design clock; generate
scopes renamed to Vivado's convention by eval/power/fix_saif.py). SAIF net match: stream 9,298 / 70,855 nets, level
13,003 / 40,848 (the rest propagated vectorlessly by Vivado); confidence level as reported by Vivado.
Checkpoints: stream artifacts/reports/ooc_array_P32_20260925_004738, level ooc_array_ld_P32_20260925_155720 (final RTL).
Reports: vgg_hardware/artifacts/reports/power_{stream,level}_P32_saif_20260925/power.rpt.

| W | stream (v7b engine) | level (v8ld engine) |
|---|---|---|
| Total on-chip (PL accelerator) | 1.662 | 0.949 |
| Dynamic | 1.517 | 0.824 |
| Device static | 0.144 | 0.126 |
| Clocks | 0.213 | 0.112 |
| Slice logic | 0.382 | 0.155 |
| Signals | 0.562 | 0.197 |
| Block RAM | 0.360 | 0.360 |
| Engine module | 1.003 | 0.338 |

DERIVED at 185.50 img/s (both engines, board): energy per image 8.96 mJ (stream) vs 5.12 mJ (level); 116.4 equivalent
GOPS -> 70.0 vs 122.7 GOPS/W (PL accelerator only; the PS7 and DDR are excluded). Dynamic power 1.84x lower for level;
engine alone 3.0x lower. Board-level measurement (idle, LeNet-5, VGG16 both engines): not done ("xx").

## 11. Estimated power, LeNet-5 v4 accelerator (ESTIMATE; board measurement pending "xx"), 2026-09-27

Vivado 2026.1 report_power on the routed full-system checkpoint of the final LeNet-5 bitstream
(cpsnn_lenet_v7d_poolpipe_20260914, impl_1 system_wrapper_routed.dcp, 142.857 MHz, typical, 25 C), switching activity
from a Verilator SAIF of 200 MNIST images through the batch DMA, recorded after the model load only (132,830 cycles,
663 cycles/img, 200/200 predictions equal to golden). SAIF durations scaled by 132,830 / 224,364 (recording window vs
simulated time) x 0.7 (10 ns testbench clock -> 7 ns); dut nested under system_i/accel/inst (fix_saif.py --wrap).
Nets matched 46,301 of 118,610. Report: lenet_hardware/artifacts/reports/power_lenet_v4_saif_20260927/power.rpt.

| W | value |
|---|---|
| Total on-chip (incl. PS7) | 2.946 |
| PS7 (not activity-annotated; tool default) | 1.537 |
| Accelerator (system_i/accel) dynamic | 1.214 (C1 0.310, C3 0.572, FC 0.306, DMA 0.001) |
| Device static | 0.189 |
| By type: clocks / slice logic / signals / BRAM | 0.170 / 0.466 / 0.516 / 0.068 |

DERIVED: PL = total - PS7 = 1.409 W (accelerator 1.214 + interconnect ~0.006 + static 0.189); at 217,375 img/s:
6.48 uJ/img (PL), 181.1 equivalent GOPS / 1.409 W = 128.5 GOPS/W (PL). Comparable in scope to the VGG16 OOC estimates
(accelerator + device static, no PS): VGG16 stream 1.662 W, level 0.949 W.

## 12. Board power, measured (2026-09-27; PROVISIONAL: shunt not yet calibrated, level-idle reading to be repeated)

Setup: MicroZed 7020 on a 5 V supply; shunt = 8 x 1.5 ohm 5 % in parallel (nominal 0.1875 ohm) in the 5 V line; KAIWEETS
HT112B DMM, DC mV across the shunt, DC V at the board input (per design, during the run phase). SD autorun sequence
(memory cpsnn-power-autorun): Linux + boot bitstream idle, then per design: loaded via /dev/xdevcfg at 142.857 MHz, idle,
then running continuously (LeNet 217,305 img/s batch loop; VGG 185.40 img/s). Includes PS, DDR, regulators, board.

| State | shunt mV | I (A) | V_board | P (W) |
|---|---|---|---|---|
| boot bitstream, Linux idle | 65 | 0.347 | 4.80 | 1.66 |
| LeNet-5 v4 loaded, idle | 82 | 0.437 | 4.80 | 2.10 |
| LeNet-5 v4 running | 130 | 0.693 | 4.80 | 3.33 |
| VGG16 stream (v7b) idle | 78 | 0.416 | 4.76 | 1.98 |
| VGG16 stream running | 150 | 0.800 | 4.76 | 3.81 |
| VGG16 level (v8ld) idle | 94 (suspect) | 0.501 | 4.80 | 2.41 |
| VGG16 level running | 130 | 0.693 | 4.80 | 3.33 |

DERIVED: run - idle: LeNet 1.23 W, stream 1.83 W, level 0.92 W; stream - level running 0.48 W. Energy per image at the
board: LeNet 15.3 uJ (3.33 W / 217,375), stream 20.5 mJ, level 17.9 mJ; board GOPS/W: 54.4, 30.6, 35.0.
Uncertainty: shunt +-5 % (common to all rows), readings to 1 mV (0.5 %-1.5 %).
