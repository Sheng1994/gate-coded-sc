# Facts: training-free FP32 -> gate conversion (LeNet-5, VGG16)

Paths are relative to `cpsnn/modeling/` unless they start with `cpsnn/`.
Labels: BOARD (measured on FPGA), SIM (RTL simulation), EXACT (bit-true software), MODEL (estimate), SYNTH (report), DOC (prose only).
Accuracies are on the full test set (MNIST 10k, CIFAR-10 10k) unless stated otherwise.

## 1. Gate dictionary (level and bipolar domains)

Definitions (`conversion/gate_dictionary.py:4-9`): X(t)=[s(t)<m], R(t)=[s(t)<L/2] (= NOT s_3), z(t)=TT[k][2X+R], count=sum_t z(t) over L=16 clocks.
TT row order is (f00,f01,f10,f11) with index 2X+R, so f_{XR}.
The level m encodes the bipolar value x(m)=2m/16-1: level 0 is -1, level 8 is 0, level 16 is +1 (`gate_dictionary.py:9`).

| Equation | Source | Label |
|---|---|---|
| count_k(m) = 8(f00+f01) + (f11-f01)·min(m,8) + (f10-f00)·max(m-8,0) | `conversion/vgg.py:231-237` (`prepare_fast`: k0, wa, wb); my script reports "ternary identity mismatches 0" | EXACT |
| φ_k(m) = 2·count/16 - 1 = c_k + α_k·min(x,0) + β_k·max(x,0), with α=f11-f01, β=f10-f00, c=f00+f11-1, and α,β,c ∈ {-1,0,+1} | fit and assert in `gate_dictionary.py:126-130`; my script reports "alpha==f11-f01 True beta==f10-f00 True c==f00+f11-1 True" | EXACT |
| layer: u_j = Σ_i φ_{k_ji}(m_i) = 2c_j/L - n_in | `gate_dictionary.py:7-8` | EXACT |
| 15 distinct functions (Y ≡ ¬Y ≡ 0) | `results/lenet_conversion/gate_dictionary.json:1170` `"unique_functions": 15`; `equivalent_gates [["Y","~Y"]]` | EXACT |
| rank of φ table = 3; rank without the constant = 2 | `gate_dictionary.json:1177,1179` | EXACT |
| all 9 (α,β) pairs reachable | `gate_dictionary.json` key `alpha_beta_pairs` | EXACT |
| table computed 5 independent ways (closed form, bit-level de Bruijn at all 16 start states, counter, permutation, numpy board reference, float GateLinear, ternary): all 22 checks give 0 mismatches | `gate_dictionary.json` key `implementation_checks_mismatches`; code `gate_dictionary.py:95-112` | EXACT |

Per-gate (α, β, c) from `gate_dictionary.json` (`gates` list), with x = bipolar input:

| id | gate | f00 f01 f10 f11 | α (on x⁻) | β (on x⁺) | c | function |
|--:|---|---|--:|--:|--:|---|
| 0 | FALSE | 0000 | 0 | 0 | -1 | -1 |
| 1 | AND | 0001 | 1 | 0 | 0 | -ReLU(-x) |
| 2 | X&~Y | 0010 | 0 | 1 | -1 | ReLU(x)-1 |
| 3 | X | 0011 | 1 | 1 | 0 | x |
| 4 | ~X&Y | 0100 | -1 | 0 | -1 | ReLU(-x)-1 |
| 5 | Y | 0101 | 0 | 0 | 0 | 0 |
| 6 | XOR | 0110 | -1 | 1 | -1 | \|x\|-1 |
| 7 | OR | 0111 | 0 | 1 | 0 | ReLU(x) |
| 8 | NOR | 1000 | 0 | -1 | 0 | -ReLU(x) |
| 9 | XNOR | 1001 | 1 | -1 | 1 | 1-\|x\| |
| 10 | ~Y | 1010 | 0 | 0 | 0 | 0 |
| 11 | X\|~Y | 1011 | 1 | 0 | 1 | 1-ReLU(-x) |
| 12 | ~X | 1100 | -1 | -1 | 0 | -x |
| 13 | ~X\|Y | 1101 | 0 | -1 | 1 | 1-ReLU(x) |
| 14 | NAND | 1110 | -1 | 0 | 0 | ReLU(-x) |
| 15 | TRUE | 1111 | 0 | 0 | 1 | +1 |

Interpretation (DOC, `docs/conversion_design_lenet.md:43-47`): each synapse is a piecewise ternary weight on (x⁻, x⁺) with magnitude 0 or 1. The FP weight magnitude can only be carried by one scale per output channel: y_j ≈ s_j·u_j + t_j.

## 2. Pipeline (Algorithm box material)

### 2.1 Encoding, BN folding, padding

| Item | LeNet-5 (tanh) | VGG16 (ReLU) | Source |
|---|---|---|---|
| Input quantiser | m0 = #{k∈0..15 : 255(2k+1) < 32p}, p = raw uint8 pixel; asserted on every test image | same, per colour channel | `experiments/convert_fp_lenet_to_cpc.py:89`; `experiments/convert_fp_vgg16_to_cpc.py:72` |
| Hidden level | m = Q17(clamp(tanh(z)/a_l, -1, 1)), Q17(p) = #{k : (k+.5)/16 < (1+p)/2}; default a_l = 1 | m = Q17(clamp(ReLU(z)/a_c, 0, 1)); level m stands for a_c·m/16, so level 0 is exactly 0 | `conversion/lenet.py:15-17`; `conversion/vgg.py:10-13` |
| Value table seen by gate mapping | x(m) = 2m/16 - 1, weight scaled by a_l | per input channel: conv0 (m/16 - mean_c)/std_c; hidden layers a_c·m/16 | `conversion/lenet.py:252-254`; `conversion/vgg.py:102-111` |
| Activation range | optional per-boundary a_l, grid 1.0..0.3 in steps of 0.05, minimising the teacher's next-layer z-space nMSE (method F) | per channel: a_c = max_c·f with f ∈ {0.04·1.15^i, i=0..23} ∪ {1}, minimising E[(h - a·Q17(h/a))²] over ≤ 2^18 sampled positions | `conversion/activation_calibration.py:13-28`; `conversion/vgg.py:402-418` |
| Range re-estimation | n/a | after layer l is converted, a_c is re-fitted on the converted network's own ReLU outputs (fp32_act_q uses the teacher's ranges) | `convert_fp_vgg16_to_cpc.py:89-96,166-171` |
| BN + scale fold | a BN on u with eps=0, weight γs/σ, bias γ(t-μ)/σ + β (σ = √(var+eps)); s<0 gives a decreasing neuron (dir = -1) | A = γs/σ, B = γ(t-μ)/σ + β; dir = sign(A) | `conversion/lenet.py:98-104`; `conversion/vgg.py:130-132,222` |
| Hidden FC | — | fc1, fc2 have no BN: z = s·u + t | `conversion/vgg.py:127-128` |
| OUT | one positive scale shared by all classes; shared offset dropped; readout = argmax of counts | same | `conversion/lenet.py:94-96`; `conversion/vgg.py:123-125` |
| Padding | teacher pads -1 = CPC level 0: consistent | teacher pads the normalised image with 0 (mid-grey), CPC pads with level 0 (black): mismatch, so the conversion target is the black-padded teacher | `docs/conversion_design_lenet.md:56-58`; `docs/conversion_design_vgg16.md:22` |
| Pooling | 2×2 max-pool = OR of bits = max of levels; exact because Q17 is monotone | same | `docs/conversion_design_lenet.md:51-52` |

### 2.2 Per-layer conversion (layers in order; LeNet C1→OUT, VGG conv0→OUT)

Input levels for layer l come from the already-converted layers 0..l-1: LeNet `--calib_input cpc` (default, `convert_fp_lenet_to_cpc.py:46,119-123`); VGG uses `net.batched(..., quant="all")` (`convert_fp_vgg16_to_cpc.py:111`).
The target Y_l is the teacher's pre-BN output on the teacher's own continuous input: LeNet via `collect_fp` hooks (`conversion/fp_hooks.py`), VGG via `teacher.batched(quant="none", stop_pre=li)` (`convert_fp_vgg16_to_cpc.py:112`).
No FP weight is trained or stored in the student (`convert_fp_lenet_to_cpc.py:1`).

| Step | Exact rule | Source |
|---|---|---|
| (B0/B) nearest, data-free | cost E = Σ_m P(m)[w·x(m) - s·φ_k(m)]² with P uniform over 17 levels (uncentred); s = 1 (B0) or one scale per layer by Lloyd iterations (s0 = 1.5·mean\|w\|, ≤ 50 iterations, rtol 1e-10); t = b + Σ_i w·E[x] - s·Σ_i E[φ] | `conversion/weight_mapping.py:4-11,85-105` |
| (C) activation-aware | cost Var_P[w·x - s·φ_k] (centred) with P = calibration 17-level histogram of the synapse's input (per input channel by default); one scale per layer; t from calibration means. Centred because a constant per-synapse error is absorbed by t_j for free; OUT uses the uncentred cost | `weight_mapping.py:5-9,58-64`; `docs/conversion_design_lenet.md:101-102`; `convert_fp_lenet_to_cpc.py:141-146` |
| (D) + channel scale | s_j = ⟨Y_j - Ȳ_j, Z_j - Z̄_j⟩/‖Z_j - Z̄_j‖², t_j = Ȳ_j - s_j·Z̄_j (closed form), alternated with gate re-assignment `--scale_iters 3` times; the iterate with the lowest z-space nMSE is kept | `weight_mapping.py:121-132`; `convert_fp_lenet_to_cpc.py:147-159`; `convert_fp_vgg16_to_cpc.py:135-147` |
| (E) layer-output reconstruction (local search) | minimise ‖Y - sZ - t‖² per channel. For residual r = Y - sZ - t, moving synapse i from k to k' changes SSE by -2s⟨r,D⟩ + s²‖D‖² with D = φ_k' - φ_k. Because φ depends only on the level: ⟨r,D⟩ = Σ_m R_ji(m)·D(m), R_ji(m) = Σ_{n: m_ni = m} r_nj, and ‖D‖² = Σ_m H_i(m)·D(m)². One data pass gives the exact gain of all 16 gates for every synapse | `conversion/layer_reconstruction.py:4-12,54-92`; GPU version `conversion/vgg.py:328-394` (R from 17 `conv2d_weight` calls on level-indicator maps) |
| E: batching | per sweep, each channel applies the best move of its top K = ⌈0.1·n_in⌉ synapses (`--candidate_fraction 0.1`); if the channel's SSE rises, it reverts and applies only its single best move (exact). VGG adds a per-channel budget k_j: /4 on failure, ×2 on success, capped at K | `layer_reconstruction.py:73-88`; `vgg.py:357-390` |
| E: iterations / stop | `--recon_iters 3` outer iterations, each ≤ `--recon_sweeps` sweeps (LeNet default 50, VGG default 10); s,t refit in closed form after each iteration; sweeps stop early when no gain exceeds 1e-9·SSE/out (LeNet) or 1e-7·SSE_j (VGG, per channel) | `convert_fp_lenet_to_cpc.py:48-50`; `convert_fp_vgg16_to_cpc.py:41-43`; `layer_reconstruction.py:75-77,89`; `vgg.py:373-375,391` |
| E: start point | D (activation-aware + channel scale) | `convert_fp_lenet_to_cpc.py:69-70` |
| (F) + act calib (LeNet only) | E plus the per-boundary grid search for a_l (selected a_l = 0.95 at all four boundaries) | `results/lenet_conversion/runs/F_layer_recon_act_calib.json` `act_scale [0.95,0.95,0.95,0.95]` |
| (G/H) soft reconstruction (LeNet only) | starts from E. 16 logits per synapse, initialised to 2.7·onehot (ln 15, so p = 0.5 at τ = 1); soft gate Σ_k softmax(z/τ)_k·φ_k; τ annealed geometrically 1.0 → 0.05; loss = mean((ẑ - z)²)/mean(z²) in h-space (after the teacher's BN + tanh) + λ·mean(1 - max p), λ = 0.01; Adam on logits, s and t only; batch 128; 100 or 300 steps per layer; lr 1e-3 (G/H) or 5e-2 (G2/H2); then argmax and closed-form refit of s,t | `layer_reconstruction.py:95-133`; `convert_fp_lenet_to_cpc.py:53-60,164-172`; `run_lenet_conversion.sh:20-24` |
| Thresholds | `fold_thresholds` enumerates every count c ∈ {0..n_in·L}, u = 2c/L - n_in, next level = Q17(f(u)), asserts monotone, and derives 16 integer thresholds T_k. Neuron: m = #{k : c ≥ T_k} (dir = +1) or #{k : c ≤ T_k} (dir = -1) | `stochastic/exact_inference_cnn.py:22-38`; `completed_cpsnn_vgg16_converted/model/network.json` key `neuron`; `conversion/vgg.py:212-226`; `conversion/lenet.py:184-198` |
| Export | gate codes (hex, one nibble per synapse) + thresholds CSV + de Bruijn sequence CSV + network.json. LeNet: `export_lenet5` → `eval_converted_lenet.py --deploy ref` into the `completed_cpsnn_lenet5` layout. VGG: `build_converted_vgg16.py` into `completed_cpsnn_vgg16_converted`, refusing to overwrite an earlier build | `docs/conversion_design_lenet.md:75-81`; `experiments/build_converted_vgg16.py:38-41,91-139` |

VGG16 soft reconstruction was not implemented: the `--method` choices are nearest, activation_aware and layer_recon (`convert_fp_vgg16_to_cpc.py:34`).

## 3. Calibration data and holdout

| Item | LeNet-5 | VGG16 | Source |
|---|---|---|---|
| Calibration images | 1024 (default `--calib_samples`) | 4096 | `convert_fp_lenet_to_cpc.py:44`; `convert_fp_vgg16_to_cpc.py:37` |
| Source | MNIST training set, first N of `randperm(seed=0)` | CIFAR-10 training set, first N of `randperm(seed=0)` | `conversion/lenet.py:51-54`; `conversion/vgg.py:47-50` |
| Labels | never loaded (`labels_used: False` in every run JSON) | same | `lenet.py:52`; `vgg.py:48`; run JSONs |
| Positions used | C1 802,816 (= 1024×784), C3 102,400 (= 1024×100), C5/F6/OUT 1,024 | at most 2^18 = 262,144 output positions per layer: 256 images for 32×32 maps (conv0, conv1), 1024 for 16×16 (conv2, conv3), 4096 for ≤ 8×8 | LeNet run JSON `layers[].positions`; `convert_fp_vgg16_to_cpc.py:39,81-82`; `runs/E_layer_recon.json` `layers[].images` |
| Holdout | none | 512 further training images (same permutation, skip the first 4096); per-layer nMSE reported | `convert_fp_vgg16_to_cpc.py:40,74,155-159` |
| Holdout vs calibration nMSE_z (VGG E) | — | conv0 0.0609/0.0630; conv5 0.0733/0.0736; conv8 0.0902/0.0907; fc1 0.0115/0.0099; OUT 0.0136/0.0119 (no over-fitting) | `results/vgg_conversion/runs/E_layer_recon.json` `nmse_z` / `holdout_nmse_z` (EXACT) |
| Did the teacher see the calibration images? | yes (FP LeNet trained on the MNIST train set) | yes: the chenyaofo teacher "was trained on all 50k training images" | `models/teacher_vgg.py:3` (DOC) |

## 4. Accuracy ladders

### 4.1 Meaning of each column

| Name | LeNet meaning | VGG meaning | Source |
|---|---|---|---|
| FP32 | teacher, continuous activations = **99.13** | `fp32_native`, teacher as trained = **93.63**; `fp32`, black padding (the conversion target) = **93.73** | `convert_fp_lenet_to_cpc.py:15`; `convert_fp_vgg16_to_cpc.py:13` |
| FP32 input-q | — | 17-level input only = **92.68** | `runs/E_layer_recon.json:31` |
| FP32 act-q | input and every activation on 17 levels, a = 1 = **99.00** | 17-level input and activations with per-channel ranges fitted on the teacher = **92.27** | `lenet_conversion/summary.md:19`; `E_layer_recon.json:32` |
| mapped-soft | soft gate mixture after soft reconstruction (not deployable) | — | `convert_fp_lenet_to_cpc.py:17` |
| hard | hard gates, continuous activations (gate representation error only) | hard gates, continuous activations clipped to [0, a_c] at converted boundaries | `lenet.py:108-114`; `vgg.py:141-147,181` |
| hard-q | hard gates + 17-level input and activations, float simulation | same | |
| exact | integer closed form on the exported gates/thresholds (`run_closed`) | GPU ternary-identity integer runner (`run_fast`) on all 10k images | `lenet.py:201-229`; `convert_fp_vgg16_to_cpc.py:184-200` |
| deploy | literal clock-by-clock hardware model, de Bruijn sequence, all 10k images | not run on 10k: `deploy_subset` is the CPU closed form on the first 100 images (clock-by-clock on 2) | `convert_fp_vgg16_to_cpc.py:202-212` |

### 4.2 LeNet-5 / MNIST (`results/lenet_conversion/summary.md:7-19`, all EXACT)

| Row | Method | Calib. | Grad. steps/layer | mapped-soft | hard | hard-q | exact | deploy |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| A | FP32 teacher | - | - | | | | | 99.13 |
| — | FP32 act-q | - | - | | | | | 99.00 |
| B0 | nearest, s = 1 | 0 | 0 | | 9.80 | 9.80 | 9.80 | 9.80 |
| B | nearest, per-layer scale | 0 | 0 | | 63.85 | 63.94 | 63.94 | 63.94 |
| C | activation-aware | 1024 | 0 | | 96.40 | 96.31 | 96.31 | 96.31 |
| D | + channel scale | 1024 | 0 | | 97.55 | 97.48 | 97.48 | 97.48 |
| E | layer reconstruction | 1024 | 0 | | 98.72 | 98.75 | 98.75 | 98.75 |
| F | + activation calibration | 1024 | 0 | | 98.79 | 98.69 | 98.69 | 98.69 |
| G | soft 100, lr 1e-3 | 1024 | 100 | 98.70 | 98.72 | 98.75 | 98.75 | 98.75 |
| H | soft 300, lr 1e-3 | 1024 | 300 | 98.66 | 98.72 | 98.75 | 98.75 | 98.75 |
| G2 | soft 100, lr 5e-2 | 1024 | 100 | 98.75 | 98.77 | 98.80 | 98.80 | 98.80 |
| **H2** | soft 300, lr 5e-2 | 1024 | 300 | 98.47 | 98.74 | **98.83** | **98.83** | **98.83** |

- "Training-free" in the strict sense (0 gradient steps) is row E, at 98.75. H2 uses 5×300 = 1500 Adam steps on logits and s,t only; run JSON `gradient_steps: 1500`, `runs/H2_soft_recon_300_lr5e-2.json`. The exported model is H2 (`results/lenet_conversion/export_H2/model/network.json` `accuracy_on_test_images`: exact 0.9883, deploy 0.9883).
- With lr 1e-3, soft reconstruction changed 0 gates in every layer (`runs/G_soft_recon_100.json`, `H_soft_recon_300.json`: `soft_argmax_changes` = 0). H2 changed 7/17/215/303/1 gates (C1/C3/C5/F6/OUT).
- Layer nMSE_z for E: C1 0.0205, C3 0.0465, C5 0.0375, F6 0.0517, OUT 0.0193 (`summary.md:29`).
- Progressive conversion under E (`summary.md:62-70`): C1 98.86, +C3 98.83, +C5 98.84, +F6 98.76, +OUT 98.75.
- Teacher OUT bias set to 0: FP 99.13 → 99.12 (DOC, `docs/conversion_design_lenet.md:67`).

### 4.3 VGG16 / CIFAR-10 (`results/vgg_conversion/summary.md:3-6`; run JSONs, EXACT)

| Rung | Accuracy | Source |
|---|--:|---|
| FP32 teacher as trained (grey padding) | 93.63 | `runs/E_layer_recon.json:29` (0.93629998) |
| FP32 teacher with black padding (conversion target) | 93.73 | `E_layer_recon.json:30` |
| + 17-level input | 92.68 | `E_layer_recon.json:31` |
| + 17-level input and activations (per-channel ranges) | 92.27 | `E_layer_recon.json:32` |
| D: activation-aware + channel scale: hard / hard-q = exact | 86.83 / 86.54 | `runs/D_aa_channel_scale.json:33-35` |
| **E: layer reconstruction: hard / hard-q = exact** | 91.10 / **91.35** | `E_layer_recon.json:33-35` |
| E `deploy_subset` (closed form, first 100 images) | 91.00 | `E_layer_recon.json:36` |

Loss decomposition (derived): 93.73 - 91.35 = 2.38 points in total; 93.73 - 92.27 = 1.46 from 17-level activations; 92.27 - 91.35 = 0.92 from the conversion itself. This matches DOC `docs/conversion_design_vgg16.md:37`.
Progressive E (`summary.md:37-52`): conv0 88.84, conv0..conv1 91.53, conv0..conv2 92.05, stays at 90.65–92.05 through conv12, conv0..OUT 91.35.
Runs B, C, E2 and the calibration-size ablation listed in `experiments/run_vgg_conversion.sh:13-22` have no output in `results/vgg_conversion/runs/` (only D and E exist).

## 5. Runtime

| Item | Value | Label | Source |
|---|---|---|---|
| VGG E total wall time | 1290.5 s = 21.5 min (1290.5/60) | EXACT (measured wall time) | `runs/E_layer_recon.json:633`; `E_layer_recon.log:185` "total 1290s" |
| VGG E device | `device=mps` (Apple GPU); host CPU is "Apple M4" | measured | `E_layer_recon.log:1`; `sysctl -n machdep.cpu.brand_string` → `Apple M4` (today's machine, assumed to be the same one) |
| VGG E: sum of per-layer seconds | 1178.8 s (sum of 16 `layers[].seconds`). Includes the 10k-image progressive accuracy evaluation after each layer (`convert_fp_vgg16_to_cpc.py:173-178`), so conversion-only time is lower | derived | `E_layer_recon.json` |
| VGG E integer checks | 60 s | measured | `E_layer_recon.log:182` |
| VGG D total | 365.7 s | measured | `D_aa_channel_scale.json` `seconds` |
| VGG E slowest layers | conv8 148.2 s, conv9 152.5 s | measured | `E_layer_recon.json` |
| LeNet E total | 103.4 s on CPU, including the 10k clock-by-clock deploy; per-layer conversion 3.6+8.8+3.4+0.8+0.7 = 17.3 s | measured | `runs/E_layer_recon.json` `seconds`; `lenet_conversion/runs/E_layer_recon.log:82` "total 103s" |
| LeNet H2 total | 108.6 s | measured | `runs/H2_soft_recon_300_lr5e-2.json:531` |
| VGG converted build (export + checks) | 112.0 s | measured | `completed_cpsnn_vgg16_converted/results/build_report.json` `seconds` |

## 6. Converted VGG16: structure and deployment form

Teacher: `CifarVGG16BN`, cfg [64,64,M,128,128,M,256×3,M,512×3,M,512×3,M], conv3×3 pad 1 + BN + ReLU, classifier Linear(512,512)-ReLU-Dropout ×2 + Linear(512,10), mean (0.4914,0.4822,0.4465), std (0.2470,0.2435,0.2616) (`models/teacher_vgg.py:12-35`).
Checkpoint: `cifar10_vgg16_bn-6ee7ea24.pt` from `github.com/chenyaofo/pytorch-cifar-models` releases (`cpsnn/../python_scnn/import_fp.py:44-46`); only the weight tensors are loaded (`teacher_vgg.py:1-3,38-42`).

| Layer | in→out ch | fan-in (hardware form) | pool after | output map | Source |
|---|---|--:|---|---|---|
| conv0 | 3→64 | 27 | – | 64×32×32 | `completed_cpsnn_vgg16_converted/model/network.json` |
| conv1 | 64→64 | 576 | 2×2 OR | 64×16×16 | " |
| conv2 / conv3 | 64→128 / 128→128 | 576 / 1152 | – / OR | 128×16×16 / 128×8×8 | " |
| conv4 / conv5 / conv6 | 128→256 / 256→256 / 256→256 | 1152 / 2304 / 2304 | – / – / OR | 256×8×8 → 256×4×4 | " |
| conv7 / conv8 / conv9 | 256→512 / 512→512 ×2 | 2304 / 4608 / 4608 | – / – / OR | 512×4×4 → 512×2×2 | " |
| conv10 / conv11 / conv12 | 512→512 | 4608 each | – / – / OR | 512×2×2 → 512×1×1 | " |
| fc1, fc2 | 512→512 | 4608 each (FC 512 written as a 3×3 conv on the 1×1 map) | – | 512×1×1 | " |
| OUT | 512→10 | 512 | – | argmax of counts | " |

| Quantity | Value | Label | Source |
|---|---|---|---|
| Gates, logical form (13 conv + 2 FC + OUT) | 15,239,872 = 14,710,464 conv + 2·512·512 + 512·10 | EXACT | `E_layer_recon.log:184`; my script |
| Gates, hardware form (fc1, fc2 ×9) | 19,434,176 = 14,710,464 + 2·512·512·9 + 5,120 | EXACT | `build_report.json:7`; my script |
| fc-as-3×3: centre tap = FC gate, other 8 taps gate 0 (FALSE) read padding level 0, contributing 0 per clock | FC form vs hardware form: 0 mismatches over all counts and levels on 10k images | EXACT | `build_converted_vgg16.py:7-12,53-71`; `build_report.json` `fc_form_vs_hardware_form_mismatches: 0` |
| Descriptors | 16 (8 words = 32 B each); `desc.bin` 512 B; fills the table; `n_layers` is 4-bit, so 16 is written as 0 and the last-layer test wraps to 15 | BOARD / DOC | `board_run_1000.log:26`; `vgg_hardware/tools/pack_model.py:8,77`; `docs/conversion_design_vgg16.md:48-49` |
| Gate packet bytes | 10,442,752 B ("10.44 MB", loaded in 119 ms); the original 14-layer gate VGG used 7.95 MB | BOARD / DOC | `completed_cpsnn_vgg16_converted/results/board_run_1000.log:28,33`; `vgg_hardware/README.md:5` |
| Raw 4-bit payload (for comparison) | 19,434,176 × 0.5 B = 9,717,088 B; the remaining 725,664 B are packet layout overhead (not traced) | derived | — |
| Gate usage (E, logical form) | FALSE 21.9%, TRUE 15.3%, Y 12.5%, ~X\|Y 8.0%, NOR 7.9%, … XNOR 0.4%, XOR 0.4% | EXACT | `E_layer_recon.log:184` |
| Deployed model = E_layer_recon, 4096 calibration images, labels_used False | | DOC | `network.json` `converted_from` |

## 7. Exactness evidence (mismatch counts)

| Check | Result | Label | Source |
|---|---|---|---|
| LeNet, every run: exact vs deploy (all counts and levels, 10k images) | 0 / 130,260,000 | EXACT | `summary.md:8-17`; `H2…json:47,50` |
| LeNet: hard-q vs exact levels / OUT counts / predictions | 0 / 0 / 0 (all 10 runs) | EXACT | run JSONs `consistency` |
| VGG E: hard-q vs exact levels / OUT counts / predictions (10k) | 0 / 0 / 0 | EXACT | `E_layer_recon.log:182` |
| VGG E: GPU runner vs CPU `run_closed` (100 images); clock-by-clock vs closed (2 images) | 0; 0 | EXACT | same line |
| VGG build: `exact_inference_vgg.run_closed` on 500 images; layer levels on 32; clock-by-clock on 2 | asserted equal (0) | EXACT | `build_converted_vgg16.py:74-89`; `build_report.json` |
| Verilator, 20 images: 229,760 output words, 200 OUT counts, 20 predictions | 0 mismatches, PASS; 1,689,634 cycles/image | SIM | `completed_cpsnn_vgg16_converted/results/verilator_20.log:1,19`; `vgg_hardware/docs/STATUS.md:24` |
| Board, 1,000 images, 100 MHz bitstream v1_20260911_2006 | 916/1000 = 91.60%; predictions differing from golden 0; count vectors differing 0; 59.97 img/s | BOARD | `completed_cpsnn_vgg16_converted/results/board_run_1000.log:34-36` |
| Board at 125 MHz (v3) / 142.857 MHz (v5) | 91.60%, 0/0 mismatches; 74.85 / 85.38 img/s | BOARD | `board_run_1000_f125.log:31,33`; `board_run_1000_f143.log:31,33` |

## 8. Was the converted LeNet ever run on the FPGA board? No.

| Evidence | Source |
|---|---|
| The only LeNet board log reports `accuracy 9896/10000 = 98.96%`: the directly trained gate LeNet (MEMORY: 98.96%), not the converted 98.83% / 98.75% | `cpsnn/lenet_hardware/artifacts/reports/microzed_lenet_f100_v1_20260911_1840/board_run_10k.log:32` |
| Board payload `model.bin` (57,004 B) and fixtures are dated Sep 11 18:36; all conversion runs are dated Sep 12 16:02–16:17 and `export_H2` Sep 12 16:30 | `ls -la lenet_hardware/build/board artifacts/board`; `ls -la modeling/results/lenet_conversion/runs export_H2` |
| The packer is hard-wired to the trained model: `MODEL = …/modeling/completed_cpsnn_lenet5` | `cpsnn/lenet_hardware/tools/pack_model.py:20` |
| `grep -i "converted\|export_H2\|lenet_conversion\|H2_soft"` over lenet_hardware README, docs, Makefile, tools and sw: no hits | command run |
| Status: `export_H2/model/` is in the `completed_cpsnn_lenet5` file format and the design note says `pack_model.py` can pack it directly, but it was never packed or run: board-ready, not board-verified | `docs/conversion_design_lenet.md:80-81`; `export_H2/model/` listing |

## Self-check (15 key numbers re-opened after drafting)

| # | Number | Re-read at | OK |
|--:|---|---|---|
| 1 | LeNet FP32 99.13 | `lenet_conversion/summary.md:7` | yes |
| 2 | LeNet FP32 act-q 99.00 | `summary.md:19` | yes |
| 3 | LeNet E 98.75 (0 grad steps) | `summary.md:12` | yes |
| 4 | LeNet H2 98.83 exact = deploy | `summary.md:17`; `H2…json:44` | yes |
| 5 | LeNet 0 / 130,260,000 | `H2…json:47,50` | yes |
| 6 | VGG 93.63 / 93.73 | `E_layer_recon.json:29-30` | yes |
| 7 | VGG 92.68 input-q, 92.27 act-q | `E_layer_recon.json:31-32` | yes |
| 8 | VGG E 91.35 (hard-q = exact), hard 91.10 | `E_layer_recon.json:33-35` | yes |
| 9 | VGG D 86.54 | `D_aa_channel_scale.json:34-35` | yes |
| 10 | VGG runtime 1290.5 s, device mps | `E_layer_recon.json:633`; `E_layer_recon.log:1,185` | yes |
| 11 | 15,239,872 gates (logical) | `E_layer_recon.log:184` | yes |
| 12 | 19,434,176 gates (hardware) | `build_report.json:7` | yes |
| 13 | Board 916/1000 = 91.60%, 0/0 mismatches, 59.97 img/s | `board_run_1000.log:34,36` | yes |
| 14 | desc.bin 512 B, gates.bin 10,442,752 B, 16 layers | `board_run_1000.log:26,28,32` | yes |
| 15 | 15 unique functions, rank 3 (2 without constant) | `gate_dictionary.json:1170,1177,1179` | yes |
| + | LeNet board 98.96% (trained model, not converted) | `board_run_10k.log:32` | yes |

## Open questions / inconsistencies

1. **92.56 has no primary source.** It appears only in auto-memory `cpsnn-fp-to-cpc-conversion.md:24` ("17-level input alone 92.56%"). Every artifact gives **92.68** for 17-level input (`E_layer_recon.json:31`, `D_aa_channel_scale.json`, `conversion_design_vgg16.md:32`). A grep over modeling docs, results, experiments, conversion, models, vgg_hardware docs and paper found no 92.56. Use 92.68.
2. **Teacher accuracy.** `models/teacher_vgg.py:1` cites the publisher's "94.0% top-1"; measured in this repo it is 93.63% (grey padding) and 93.73% (black padding). Cite the measured values.
3. **VGG "deploy" is not a full deploy run.** `deploy_subset` = 91.00 is the CPU closed form on 100 images, and clock-by-clock ran on only 2 images (`convert_fp_vgg16_to_cpc.py:207-212`). Full-set evidence is GPU exact = hard-q (10k) plus the board (1k).
4. **Board 91.60 vs exact 91.35** is a subset effect (first 1,000 vs all 10,000 test images), not a discrepancy: board vs golden has 0 mismatches.
5. **LeNet calibration ablation is empty.** `results/lenet_conversion_calib_ablation.csv` is header-only (line 1), and no `abl_*` runs exist in `runs/`. The ablation block of `run_lenet_conversion.sh:26-34` was not run, or its outputs were not kept. The same is true of the VGG ablation and runs B, C and E2.
6. **"Training-free" for LeNet.** The best number, 98.83 (H2), uses 1500 gradient steps on gate logits and s,t. The strictly gradient-free result is E, at 98.75. The paper must say which one it reports.
7. **Calibration images were in the teachers' training sets** (VGG: all 50k, `teacher_vgg.py:3`). This is not test leakage, but it should be stated.
8. **Packet overhead.** 10,442,752 B uploaded vs a 9,717,088 B raw 4-bit payload. The 725,664 B difference is presumably lane/block padding in `vgg_hardware/tools/pack_model.py`; not traced here.
9. **The M4 attribution** comes from `run_vgg_conversion.sh:4` ("M4 MPS") and today's `sysctl`. The run log records only `device=mps`, not the chip.
10. **LeNet design note vs code.** The note's method table (`conversion_design_lenet.md:92`) calls the nearest t "the mean under the prior". The code (`weight_mapping.py:102-105`) adds the teacher bias plus the prior-mean error, which is consistent. No conflict found; flagged only because the note is terse.
