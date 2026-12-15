# Critique of yolo_hw_map.md (completeness critic, 2026-09-12)

Independent check of the map against the RTL, docs, reports and board logs. Corrections here override the map.

Checked against engine.v, core.v, fetcher.v, reader.v, act_mem.v, lane_mem.v, axil_top.v, regs.vh, pack_model.py, gen_fixture.py, tb_vgg_top.v, axi4_ram_model.v, cpsnn_vgg_run.c, the Makefile, deploy_model.sh, board_run.sh, bd_vgg.tcl, the v5 reports, three board logs, the sim log, the cfg and the existing YOLO modelling code. My replay of the engine/fetcher ping-pong is in /private/tmp/claude-501/-Users-sheng-Downloads-vgg/5836d3f6-639a-4a39-ab2a-d25f78f01d8e/scratchpad/check_hp0_rate.py.

**Re-derived and correct as written**
- The whole §2.1 table and its totals: 14,990,976 clk, 4,952,064 B, 231 obs, 72.5% lane use, all 13 max counts.
- 84 clk per ob boundary (engine.v:278-314).
- LEAD = 5 with zero slack: the swap at cnt == LEAD+14 lands exactly 5 clocks after word 15 is issued (engine.v:143-155, 285-287).
- Resource and timing figures: util.rpt:35/40/76/106/120, tsum.rpt:145, and the grouping of paths.rpt:15-1192.
- Architecture B memory map: every live set is ≤ 32,448 words.
- DDR totals for A, A′ and B; 432,640 head bytes; all frame times.

**Corrections**

1. **The packer silently corrupts YOLO descriptors.**
   - `log2 = int(np.log2(v))` rounds down (pack_model.py:73): 416→8, 208→7, 13→3, G=24→4.
   - Fields are OR-ed without masking (pack_model.py:75-77). For hw=416, `8<<3` sets w0 bit 6 (log2_W) and `8<<6` sets bit 9 (pool), while log2_H reads 0 (core.v:142-143).
   - w1 overflow bits and `in_stride|slot_stride<<16` are cut off silently by the 3-bit and 15-bit RTL fields (core.v:142-144).
   - R1 cites these lines only as "shifts". The packer needs asserts before any YOLO fixture is built.

2. **Q4 is worse than "no range check".**
   - int64 −1 cast to uint64 is all ones, so the dir bit (31) is also set (pack_model.py:117).
   - The fetcher keeps {bit31, T[16:0]} (fetcher.v:75), giving dir_down=1 and T=0x1FFFF. The test `c <= 131071` then always passes (thr.v:24).
   - So fold_thresholds' "never pass" for dir<0 (T = ge−1 = −1, exact_inference_cnn.py:37-38) becomes "always pass": +1 level at every position.
   - VGG never produced it (sim log:18 shows 0 bad words). For dir>0, T ≤ 73,729 < 2^17 is fine.

3. **The HP0 rate can be backed by data, not just "inferred" (§3.0).**
   - The same model runs at 1,667,324 / 1,669,904 / 1,673,221 clk per image at 100 / 125 / 142.857 MHz (board_run_converted_1000.log:33, _f125_1000.log:30, _f143_1000.log:30). Cost per clock does not change with FCLK, so the limit is the PL master, not DDR.
   - My replay (network.json shapes, engine.v:278-314, fetcher.v:63-86) matches 142.857 MHz at r ≈ 0.98 beat/clk: 1,672,995 clk and 260,361 wait, against 1,673,221 and 260,563 measured. It matches 100 MHz at r ≈ 1.0. That is about 1.12 GB/s during streaming.
   - It also confirms that only the 2×2 layers (conv10-12), the 1×1 layers (fc1/fc2) and OUT wait.

4. **The testbench DDR model is slower than the board.**
   - It spends one idle clock to start each burst (ram_model.v:122-145), so it peaks at 16/17 = 0.94 beat/clk. The sim gives 1,689,634 clk per image (sim log:1).
   - Any margin argument must allow for this, and the model has no write channel yet.

5. **"No packet waits expected" is only true layer by layer.** The next layer's first packet is fetched during the current layer's last ob. At L18→L21 the window is 2,788 clk against 3,840 beats, so the engine waits at least 1,052 clk per frame. Negligible, but the claim as written is false.

6. **"1×1 as 3×3: 19.3 M clk" mixes two variants.** With G=24 and the 84-clk boundary it is 18.63 M. The 19.3 M figure also includes G=32 for L21 and a 60-clk boundary (scratchpad yolo_cost.py:11,17).

7. **Architecture A BRAM:** 92 − 55 = 37 fewer than today, not 40.

8. **C's duplicated packets:** 103 × 12,288 B = 1.27 MB, not 1.24 MB.

9. **Units:** the map uses decimal MB; the brief's "~4.7 MB" is MiB (4,952,064 B = 4.95 MB = 4.72 MiB). State the unit.

10. **R4's "fc branch" is not a thresholded 1×1.** `plan()` makes every non-conv layer the readout: w0[10] set, no output region, and the next layer keeps the old source (pack_model.py:60, 66-67, 81). `packets()` hard-codes a 3×3 reshape (pack_model.py:94).

11. **The comment at engine.v:18 contradicts the map's zero-slack citation.** It says "+1 of slack". That clock is really the sh_we decode register (engine.v:145-150). The map's conclusion is right; fix the comment during step 0.

12. **B = 1 already exists as a build parameter.** See bd_vgg.tcl:21/36/101, core.v:5 and gen_fixture.py:14. It has never been built or simulated, so step 0 is to test it, not add it.

13. **Citation fixes.**
    - M2's 88 MB/s memcpy rate is measured in f143.log:28 (10.44 MB in 119 ms), not run.c:115-116.
    - R5's 0.29 µs per access is a pixel-write rate (STATUS.md:116). AXI-Lite read latency has never been measured.

14. **Q3: the head-2 anchor mask is not cfg:174-176.**
    - The released weights use masks (3,4,5) and (1,2,3) (conversion/darknet.py:22-24, 32; experiments/eval_yolov3_tiny_fp.py:7-8).
    - FP val2017 AP50 is 37.1% with those masks against 19.6% with the cfg's (results/yolo/yolov3_tiny_fp_letterbox_m345-123_n5000.json vs _m345-012_).
    - The ARM decode must use the trained masks.

15. **Existing YOLO modelling code already answers parts of the open questions.**
    - Q2: darknet.py:10-13, 52-59 pads the stride-1 pool with −inf, i.e. max over in-bounds taps. This matches R8.
    - Q5: yolo_eval.py:8-14, 84-104 does pjreddie's letterbox on a 0.5 canvas with float32 bilinear resize and no quantisation (:101).
      - The reference input is therefore float, not uint8. R14's plan (RGBX uint8 through quantizer.v) cannot match it unless the golden adopts uint8 rounding.
      - The alternative: the ARM computes levels with the vgg.py:36-38 rule and the fill unit bypasses the quantizers. That also halves the image bytes at 2 B/px.
    - yolo_eval.py:8 decodes JPEGs with PIL (±1 LSB vs stb). The board must receive host-prepared inputs to stay bit-exact.
    - R6's "L0 pads with 0": darknet.py:5 supports it.
    - An FP DAG runner with route and upsample already exists (darknet.py:166-192). Only the gate-level DAG golden (R23/Q7) is missing.

**Missing hazards and couplings**

16. **Writer overflow is silent corruption.**
    - The engine cannot stall inside an ob (engine.v:10-11). One L22 ob produces 676×4 = 2,704 head beats, more than the 512-beat FIFO.
    - Needed: a sticky overflow flag, and gating segment/ob start on FIFO room.

17. **32-bit counter wrap.**
    - FETCH_BEATS (reader.v:19, 72) wraps after 6,938 frames counting gates only. With fill beats counted it wraps after 4,888 frames (878,592 beats per frame), which is under a 5,000-image run.
    - CYCLES wraps every 286 frames.
    - WAIT_CYCLES and FETCH_BEATS clear only on reset, not on CONTROL[1] (axil_top.v:104; engine.v:275; reader.v:54).

18. **The IMAGES counter hangs off the readout.**
    - IMAGES (axil_top.v:107) and image_done (core.v:212) are driven by the readout's res_valid. irq is res_count≠0 (axil_top.v:100), and batch start needs res_count ≤ 16−B (core.v:185).
    - Removing argmax (R5) leaves IMAGES at 0 and irq dead. The batch-start test must be replaced.

19. **R18's single-read-port LUTRAM has three unrelated readers.**
    - The B_START latch (core.v:189-190), the fetcher's lookup (core.v:123), and the live layer-0 image words (core.v:81-82, 103).
    - Also: desc_addr is 7 bits with a 512 B window (core.v:15; axil_top.v:64, 88), and STATUS cur_layer is 4 bits (axil_top.v:138).

20. **R5 conflicts with R21 and R6(b).** Dropping the threshold tail on head packets removes the carrier for R21's tag and R6(b)'s pad table, both in bits [63:32] of threshold beats.

21. **Descriptor count.** 13 descriptors fit in 4 bits. A fallback that adds reload descriptors or a separate stride-1 pass heads back toward 16, which is written as 0 (STATUS.md:19). It also breaks the fetcher's assumption of at least one packet per layer (fetcher.v:80-84).

22. **The n_ib ≤ 32 limit also comes from the fetcher.** Its write address {half, i[12:4]} (fetcher.v:72) sets the same limit; cite it next to engine.v:129.

**Assumptions baked into the testbench, fixture and driver (R23 lists only two)**

23. **tb_vgg_top.v**
    - The write monitor assumes 8-word descriptors (tb.v:98).
    - It keys one golden tensor per layer and divides by out_stride (tb.v:104), which divides by zero if R20 removes out_stride.
    - Array limits: 16 layers × 64 images (tb.v:11-12, 91).
    - Images: 1,024 words (tb.v:73, 157). Results: 10 counts plus a 4-bit prediction (tb.v:74-75, 124-133).
    - Packets are preloaded at offset 0 only (tb.v:85-86).
    - The final drain guard of 2,000,000 reads (tb.v:162) is about 6-8 M clk, less than one 15 M clk frame, so it would report a false FAIL.
    - `make sim` runs iverilog (Makefile:30-32). Use Verilator: 124k clk/s measured (sim log:22), about 2 min per frame.

24. **gen_fixture.py / pack_model.py**
    - CIFAR geometry: pack_model.py:43, 47, 50, 122-125.
    - Golden files and keys: golden_all_L16 / cifar_test_raw / golden_layers_*, with m0 and <name>_pooled (pack_model.py:151-159; gen_fixture.py:33, 38).
    - Readout layers are left unchecked (gen_fixture.py:36-37).
    - The layer table is padded to exactly 16 (gen_fixture.py:51-52), and predictions are written as 1 hex digit (:29).
    - Board bundle formats are CIFAR-shaped (gen_fixture.py:66-69).

25. **Driver and scripts**
    - run.c: 3,072 B per image (:96), 8-word descriptors (:98), the "VG16" magic (:39, 106-107), 1,024 pixel writes (:130-134), 11 u32 per golden record (:140).
    - deploy_model.sh hard-codes --batch 2 and the VGG exporter (:18, 21, 32).
    - Makefile: BATCH=2 and a fixed fixture directory (:13, 16).
    - board_run.sh: fixed bundle directory and file list (:23, 41).

26. **Board**
    - Only the FAT partition is usable; the ext4 partition does not mount on kernel 3.17 (REMOTE_BUILD.md:243-246). Free space on the card is unverified.
    - The IRQ is wired (bd_vgg.tcl:97-98, 132), but the driver is /dev/mem userspace (run.c:100-112). Using the IRQ needs UIO/device-tree support, which is unverified.

**BRAM**

27. **No double counting found.**
    - 60 + 32 = 92 matches util.rpt:106. The split itself is only inferred: both reports are flat (util.rpt:106, OOC util:78), and it rests on act_mem.v:3-4 and ARCH.md:87, whose "≈95" is stale.
    - B's 114 = 92 + 20 + 1 + 1 is correct.

**Still unverified**
- HP2 sitting on a different DDR port (cited to UG585, not in the repo).
- 4k × 80 banks mapping to 9 RAMB36 each.
- All LUT/FF deltas.
- The ~25-clock segment boundary. It is consistent with the RTL: S_WAIT 1 + S_PRE 20 + dummy 1, and popcount and thresholds no longer need gact/lact after the last t = 15.
- Wording: §3.0 says two tensors "cannot be on chip under any plan", but C keeps L0's output on chip as a ring. Should read "cannot be held whole".
