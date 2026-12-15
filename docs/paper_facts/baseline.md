# Baseline fact sheet (recovered from the workflow journal; the full sheet was lost with /tmp)

Kinds: BOARD measured, SIM, EXACT, MODEL, SYNTH, DOC (prose only). Not adversarially re-verified.

| name | value | kind | source |
|---|---|---|---|
| Weighted SC VGG16, per-layer-N (swept2) export, board throughput | 7.76 img/s (12,888,914 cycles/img at 100 MHz = 128.89 ms; derived 100e6/12,888,914 = 7.7586) | BOARD/DOC (no board log in repo) | hardware/docs/TILE_PACKET_WEIGHTS.md:236-247; hardware/docs/STATUS.md:123-124 |
| Weighted SC VGG16, uniform N=128 export, board throughput | 3.51 img/s (28,487,0xx cycles/img, 284.87 ms) | BOARD/DOC | hardware/docs/TILE_PACKET_WEIGHTS.md:215-229 |
| Weighted SC weight-wait fraction | 9.7% (1,249,0xx cycles, swept2); 0.4% (111 k cycles, uniform N=128) | BOARD/DOC | hardware/docs/TILE_PACKET_WEIGHTS.md:219,242 |
| Weighted SC board golden check | 4 images x 2 runs bit-exact on the 10 output codes (uniform export); image 0 only (swept2); board accuracy never measured | BOARD/DOC | hardware/docs/TILE_PACKET_WEIGHTS.md:227-228,237; python_scnn/build*/golden listing |
| Weighted SC best bitstream resources (microzed_array_ddr_c64_l4_p2_f100_o4_tpk1_o4) | LUT 37,193 (69.91%), LUTRAM 1,412, FF 35,370 (33.24%), BRAM36 84 (70 RAMB36 + 28 RAMB18), DSP 21 | SYNTH | hardware/artifacts/reports/microzed_array_ddr_c64_l4_p2_f100_o4_tpk1_o4/summary.txt:9-13; utilization.rpt:35-40,106-110,121 |
| Weighted SC bitstream timing at the 100 MHz board clock | WNS -2.939 ns, TNS -34,514.656 ns, 37,996 failing endpoints; static fmax 1000/(10+2.938782) = 77.29 MHz | SYNTH + DERIVED | hardware/artifacts/reports/microzed_array_ddr_c64_l4_p2_f100_o4_tpk1_o4/timing_summary.rpt:146; timing_paths.rpt:15-24 |
| Weighted SC architecture parallelism | C=64 output channels x 25 lanes = 1,600 AND lanes (3,200 weight PCCs, 25 shared activation PCCs, 128 APC25), L=4, SPATIAL_BLOCK=64, ADDR_PIPELINE=2, one LFSR8 (0xB1/0x5A) + bit-reversed counter pair per array | RTL/SYNTH | hardware/rtl/vgg/scnn_pe_array.v:74-127; summary.txt:3-7 |
| Weighted SC off-chip weight bytes per image (measured) | 33,181,952 B (4,147,744 beats x 8 B, 269,600 bursts x 123 B); model minimum 30,479,744 B row-major / 30,666,752 B tile-packed | BOARD/DOC + EXACT | hardware/docs/TILE_PACKET_WEIGHTS.md:220-221; python_scnn/build_swept2/weights_*.bin sizes; tilepack.json |
| Weighted SC software SC accuracy, swept2 schedule | 0.9075 on first 2,000 CIFAR-10 test images (uniform N=128: 0.8375) | DOC (software bit-true eval, no log) | python_scnn/README.md:492,495; hardware/docs/STATUS.md:38-39 |
| Weighted SC FP32 reference | 94.00% published (chenyaofo VGG16-BN, 10k); 93.55% after BN/input folding (1,000 imgs) | DOC | python_scnn/README.md:383-384 |
| VGG16-CIFAR workload | 313,725,952 MACs/img; 15,239,872 weights; sampling cycles 1,642,293,504 (uniform) / 571,325,728 (swept2); C=64 compute floor 25,600,640 / 8,864,784 | EXACT | python_scnn/build*/memory_map.json (python recomputation, command 3) |
| Gate VGG16 converted v5 (142.857 MHz) board | 85.38 img/s end-to-end, 1,673,221 cycles/img, 91.60% (916/1,000) with 0 golden mismatches; LUT 20,756, FF 51,095, BRAM36 92, DSP 0, WNS +0.094 ns | BOARD + SYNTH | cpsnn/vgg_hardware/build/board_run_converted_f143_1000.log:28-31; cpsnn/vgg_hardware/artifacts/reports/microzed_vgg_f142.857143_v5_fetch_20260912_1941/summary.txt:5-12 |
| Gate VGG16 off-chip parameter bytes per image | 5,221,384 B (652,673,024 beats x 8 / 1,000 imgs); gates.bin 10,442,752 B per batch of 2 | BOARD + DERIVED | cpsnn/vgg_hardware/build/board_run_converted_f143_1000.log:28,30; ls -la cpsnn/vgg_hardware/build/board/gates.bin |
| Gate v5 vs weighted swept2 ratios | 11.00x throughput (85.38/7.76), 7.70x fewer cycles/img, 6.36x fewer parameter bytes/img; 7.73x at an equal 100 MHz clock (gate v1 59.97 img/s) | DERIVED | computed from the rows above; cpsnn/vgg_hardware/docs/STATUS.md:62 |
| Level-domain ternary adder vs bit-serial gate row | 32-lane ternary row 986 LUT / 464 FF; per evaluation/cycle: 30.8 LUT & 14.5 FF (ternary) vs 52.8 LUT & 146 FF (bit-serial, 3.3 LUT & 9.1 FF per lane x 16); 1.71x LUT, 10.0x FF | SYNTH (yosys) / DOC, no artifact | cpsnn/modeling/docs/stage12_fpga_accelerator.md:104-107,202-214; experiments/fpga_cost_model.py:20-22 |
| Constant-gate share (FALSE, Y, NOT-Y, TRUE) for hard-wiring | LeNet C1 32.00% (48/150), C3 37.42% (898/2,400); MLP L0 27.71% (145,098 non-constant) | EXACT | python count over completed_cpsnn_*/model/*_gates.hex (command 7); stage12_fpga_accelerator.md:216-218 |
| Stage12 2x configuration | C1 16 pos, C3 2 pos, FC 16x256: LeNet 122,549 img/s, LUT 45,981 (86%), FF 82,854 (78%); FC 32x256 variant: MLP 178,571 img/s, FF 101,167 (95%) | MODEL | cpsnn/modeling/experiments/fpga_cost_model.py runs (command 5); stage12_fpga_accelerator.md:199-200,250-252 |
| First-order weighted vs gate count (MLP 784-256-10) | 203,264 weight comparators and 1,626,112 stored weight bits vs 0; 62.1% of synapses need a real 2-input gate | EXACT | cpsnn/modeling/experiments/hw_estimate_gates.py output (command 6) |
| qat_swept2 lineage | qat_swept2.pt has weights identical to qat_perlayer.pt (187 tensors, 0 differing); only the per-layer N map differs | EXACT | python checkpoint comparison (command 4) |

## Inconsistencies noted by the extractor

- Swept2 sampling cycles: docs say 571,325,738 (STATUS.md:39, VGG16_ARCHITECTURE.md:129, python_scnn/README.md:495), but memory_map.json and THROUGHPUT_AUDIT.md:20 give 571,325,728 (MAC 567,328,032 + pool 3,997,696). Resolved: 571,325,728.
- 0.9082 is quoted as the board / per-layer-N accuracy (commit c7986ad; HEAD diagnostic_throughput README line 20). It is actually qat_perlayer's quantised-expectation (qat mode, not SC) accuracy on 10k test images (runs/qat_perlayer.history.json; train.py:254-267). The SC accuracy of the deployed swept2 schedule is 0.9075 on 2,000 images.
- 87,141,896 cycles: TILE_PACKET_WEIGHTS.md:14-22 and §6b attribute it to the uniform N=128 export, but the diagnostic README and commit c7986ad say it is the per-layer-N run, and REMOTE_BUILD.md:176 / commit 7e40b5f give 87,620,695 for uniform C=64 SB=64. Resolved: 87,620,695 = uniform, 87,141,896 = per-layer.
- The 83.75% uniform-N SC accuracy is reported on 1,000 images (python_scnn/README.md:379) and on 2,000 images (README.md:486-492, VGG16_ARCHITECTURE.md:121). No log exists to settle it.
- No primary board logs exist in the repo for the weighted design. All of its board numbers are prose-only, and two are truncated (28,487,0xx; 1,249,0xx).
- The weighted o4 bitstream ran at 100 MHz while failing STA (WNS -2.939 ns, 37,996 failing endpoints, worst paths in writeback and the PE array). The multicycle-path defence in REMOTE_BUILD.md:279-282 concerns a different (50 MHz) bitstream. Static fmax is 77.29 MHz, i.e. 6.00 / 2.71 img/s if derated.
- Stale statements: TILE_PACKET_WEIGHTS.md §8 (283-286) and REMOTE_BUILD.md:587-592 say there are no Vivado/board results, contradicting later sections of the same files.
- Superseded numbers must not be cited: the 40 MHz model figures (0.062/0.205/0.232 img/s, 41 s/img) and every pre-2026-09-09 OOC or bitstream figure measured on hollow netlists (REMOTE_BUILD.md:21-48, 488-496).
- REMOTE_BUILD.md:92 labels the first board run as 50 MHz, but the board clock was 100 MHz (lines 260-270). The 66 MHz-constraint row (96,430,983 cycles) matches the dead-DDR-master signature at line 223.
- 'p2' in the weighted bitstream directory names is ADDR_PIPELINE=2, not tile parallelism (bd_array_ddr.tcl:97; summary.txt:5).
- stage12_fpga_accelerator.md:26 describes the weighted synapse as 'weight B2S + XNOR, one RNG pair per layer'. The RTL has unipolar AND with two weight planes (2 PCC + 2 AND per lane, 2 APC25 per channel), shared activation PCCs, and one LFSR + bit-reversed-counter pair per array (scnn_pe_array.v:74-127).
- VGG16_ARCHITECTURE.md:5,207 says 14.9 M parameters; the export holds 15,239,872 weights per plane. '30.5 MB' in the docs is 30,479,744 B.
- TILE_PACKET_WEIGHTS.md:256 lists o1 LUT/WNS as '-'; the artifact gives LUT 38,202 and WNS -2.966 ns (o1_tpk1_o1/summary.txt).
- stage12_fpga_accelerator.md:11 says 'all gate codes 1,048,736 bits', but that is the FC gate store only. C1 (600 bits) and C3 (9,600 bits) live in registers.
- The constant-gate definition differs between scripts: fpga_cost_model uses {FALSE, Y, NOT-Y, TRUE}, hw_estimate_gates uses TRUE/FALSE only. hw_estimate_gates also uses a different MLP checkpoint than completed_cpsnn_mlp.
- The ternary-adder yosys numbers (986 LUT / 464 FF) and the gate-row yosys numbers (422 LUT / 1,166 FF) have no script, log or RTL in the repo, and the ternary adder was never implemented. Re-synthesise in Vivado before claiming 1.7x LUT / 10x FF.
- Selection bias in the weighted accuracy: the N search used the first 500/1,000 test images, the final 0.9075 used the first 2,000, and QAT checkpoints were chosen on test accuracy.
- Unverified claim to avoid: the PS runs VGG16 in about 1 s (VGG16_ARCHITECTURE.md:433-436).
- Open question: which weighted export to report (uniform: 4 golden images, 3.51 img/s, 83.75%; per-layer: 1 golden image, 7.76 img/s, 90.75%). Neither has a board accuracy measurement; a 1,000-image board run of swept2 would make the comparison symmetric.
