# Fact sheet: gate-synapse semantics and gate-network models

Scope: synapse semantics, the level-domain identity, direct gate training, model accuracies, stream length,
layer shapes, and prior-work attributions. Conversion and hardware micro-architecture are out of scope.
Paths are relative to `/Users/sheng/Downloads/vgg/cpsnn/modeling/` unless they start with `../` (= `cpsnn/`).
Labels: EXACT (software bit-true or closed form; this also covers software bitstream simulation with a
deterministic or i.i.d. sequence, noted where it applies), SIM (RTL simulation), BOARD, SYNTH, MODEL, DOC (prose only).
Accuracies are on the full 10,000-image test set unless a row says otherwise.

## 1. Synapse, stream and neuron semantics (L = 16)

| Item | Fact | Label | Source |
|---|---|---|---|
| Sequence | 4-bit de Bruijn: Fibonacci LFSR x^4+x+1 plus a NOR that inserts the zero state, reset 1; order 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0 | EXACT | `completed_cpsnn_lenet5/model/network.json` key `sequence`; `completed_cpsnn_lenet5/README.md:43` |
| Reference stream | R(t) = [s(t) < 8] = NOT s[3], one per layer, shared by every synapse | EXACT | network.json key `source`; `docs/stage12_fpga_accelerator.md:56` |
| B2S | X(t) = [s(t) < m], m in 0..16 (m = 16 is always 1) | EXACT | network.json key `B2S`; stage12:57, :108-110 |
| Synapse | z(t) = TT[g][2X+R]; the 4 code bits are {f00,f01,f10,f11} (MSB = f00), so z = g[3-(2X+R)] | EXACT | stage12:58; `stochastic/exact_inference.py:31` (LUT index 4g+2X+R, TT columns f00 f01 f10 f11) |
| Code = truth table | gate 1 = AND = 0001, gate 6 = XOR = 0110, gate 8 = NOR = 1000; no decoder | DOC | stage12:104-105 |
| Constant gates | codes 0 FALSE, 5 Y (=R), 10 NOT Y, 15 TRUE: 16-clock count is 0/8/8/16 whatever the input | EXACT | `verify_ternary_equivalence.py` output (Sec. 2); stage8:380 |
| Pooling | 2x2 max-pool = 4-input OR of the B2S bits = [s < max m_k], exact on levels | EXACT | network.json key `pooling`; `models/gate_conv.py:17-18` |
| Pre-activation | u = 2c/L - n_in (bipolar sum of the count c) | EXACT | `stochastic/exact_inference.py:46,55` |
| Stage 8 function library | shared source, pr = 0.5: each gate is a fixed univariate function of x from a 15-member piecewise-linear set (x, -x, ReLU(x), 1-\|x\|, ...); independent source collapses to 9 affine maps = 5-level weights {-1,-1/2,0,1/2,1} | EXACT (checked on 65,536-bit streams, max error 0.010) | stage8:14-61 |

### 1a. Input quantization to 17 levels
- Rule: m0 = #{k in 0..15 : 255(2k+1) < 32*pixel}, pixel = raw uint8, m0 in 0..16. For CIFAR the same rule
  is applied per colour channel. EXACT. Sources: `completed_cpsnn_mlp/README.md:42`; LeNet network.json key `input_quantizer`;
  `completed_cpsnn_vgg16/model/network.json` key `input_quantizer`.
- Derivation (EXACT): training normalizes x = 2p/255 - 1 (`experiments/common.py:25` MNIST, `:132-133` CIFAR,
  Normalize(0.5, 0.5)), so px = (1+x)/2 = p/255. `quantize` gives m = #{k : (k+0.5)/L < px}
  (`stochastic/exact_inference.py:37-40`); (k+0.5)/16 < p/255 <=> 255(2k+1) < 32p. Hence m0 = 0 for p <= 7
  and m0 = 16 for p >= 248.
- Hidden activations use the same quantizer on (1+tanh(BN(u)))/2. VGG `quant_levels` (`models/gate_vgg.py:21-25`) applies it with a
  straight-through gradient only when `act_q` is on. That option defaults to off (`train_gate_vgg16_cifar.py:51`), so all three
  models trained on continuous activations; quantization happens only at deployment.

### 1b. Padding level
| Net | Padding | Source |
|---|---|---|
| LeNet-5 | 28x28 padded by 2 to 32x32 with bipolar -1 = level 0 (all-zero stream, the background pixel); C3 has no padding | `models/gate_conv.py:72`; LeNet network.json keys `padding`, `layers[].padding_level0`; stage8:364 |
| VGG16 | every conv input padded by 1 with level 0 (bipolar -1) | `models/gate_vgg.py:8,53`; VGG network.json key `padding` |
Padded positions still pass through their gates, so n_in in u = 2c/L - n_in is constant.

### 1c. Threshold neuron (hidden layers)
| Item | Fact | Label | Source |
|---|---|---|---|
| Rule | m' = #{k : c >= T_k} (dir = +1) or #{k : c <= T_k} (dir = -1) | EXACT | network.json key `neuron`; `stochastic/exact_inference.py:48,90-99` |
| Number | 16 thresholds per neuron or channel (L = 16); CSV columns `dir,T1..T16` | EXACT | `completed_cpsnn_lenet5/model/C5_thresholds.csv:1`; `completed_cpsnn_mlp/model/layer0_thresholds.csv:1` |
| Folding | count -> tanh(BN(2c/L - n_in)) -> next-layer B2S level. The float neuron is evaluated on every possible count 0..n_in*L; the script asserts monotonicity and emits integer thresholds (thr = C - ge for dir +1, ge - 1 for dir -1) | EXACT | `stochastic/exact_inference.py:45-72`; `stochastic/exact_inference_cnn.py:22-38` |
| Direction | dir = -1 where the BN weight gamma < 0, else +1 | EXACT | `exact_inference.py:50-51`; `exact_inference_cnn.py:53`; `exact_inference_vgg.py:21` |
| dir = -1 count | only 1 neuron in all three delivered nets: LeNet C5 channel 50 (descending thresholds 4044..3258). MLP 0/256; LeNet C1/C3/F6 0; VGG 0 in all 13 layers | EXACT | awk over `*_thresholds.csv`; `C5_thresholds.csv:52`; stage12:118-120 |
| Evaluation | serial: one T_k per clock over 16 clocks, not a binary search, because descending thresholds exist | DOC | stage12:117-120 |
| BN folded | BN is a per-neuron affine map (2 numbers per neuron, not per synapse), folded into thresholds | DOC | stage8:404 |

### 1d. OUT layer
- Readout = argmax of the OUT counts, lowest index on ties. EXACT. Sources: LeNet and VGG network.json key `readout`;
  `completed_cpsnn_mlp/README.md:47`.
- Training adds one positive logit scale exp(log_s), initialized to -0.5 ln(fan-in); it cannot change the argmax
  (`models/gate_layer.py:126-133`, `gate_conv.py:69`, `gate_vgg.py:43`). u = 2c/L - n_in increases with c, so argmax(c) = argmax(logit).
  The OUT layer has no BN and no thresholds.

## 2. Level-domain (ternary) identity: verification

Identity: a = min(m,8) and b = max(m-8,0); the (X,R) cases (1,1), (1,0), (0,1), (0,0) occur a, b, 8-a, 8-b times,
so g(m) = 8(f01+f00) + (f11-f01)a + (f10-f00)b, with coefficients in {-1,0,+1}.
Source: `experiments/verify_ternary_equivalence.py:3-9,22-27`; stage12:60-69.

Command run: `cd modeling && time ../.venv/bin/python experiments/verify_ternary_equivalence.py` (EXACT)

| Layer | Counts checked | Mismatches |
|---|---|---|
| MLP layer0 / layer1 | 2,560,000 / 100,000 | 0 / 0 |
| LeNet C1 / C3 / C5 / F6 / OUT | 47,040,000 / 16,000,000 / 1,200,000 / 840,000 / 100,000 | 0 each |
| **Total (7 layers, 10,000 images each net)** | **67,840,000** (sum of the rows) | **0** ("TOTAL MISMATCHES: 0") |

- Runtime: 22.02 s wall (21.13 s user) in my run. stage12:73 says 18 s; the script docstring (:11) says "about 30 s". All three agree it is under 1 minute.
- Coefficient table printed by the script (gate: alpha = f11-f01, beta = f10-f00, const): 0:(0,0,0) 1:(+1,0,0) 2:(0,+1,0) 3:(+1,+1,0)
  4:(-1,0,8) 5:(0,0,8) 6:(-1,+1,8) 7:(0,+1,8) 8:(0,-1,8) 9:(+1,-1,8) 10:(0,0,8) 11:(+1,0,8) 12:(-1,-1,16) 13:(0,-1,16) 14:(-1,0,16) 15:(0,0,16).
  All 9 (alpha, beta) pairs in {-1,0,1}^2 occur. The nets are exactly ternary nets on (a, b). EXACT.
- The script checks VGG16 only indirectly: `stochastic/deploy_eval_vgg.py` computes the VGG closed form through the same identity (memory note;
  I did not re-run it). VGG `build_report.json`: `bit_level_images_checked: 4`.
- Older, independent checks (stage 8, MLP): fast simulator vs integer closed form, 7,448,000 integers; per-gate/per-clock bit
  simulator vs closed form (counter / permutation / de Bruijn / plain LFSR; L = 16, 64, 256; 100 images), 319,200; all equal. DOC, stage8:322-328;
  primary log `results/gates/exact_verify.log` (all mismatch fields 0, "TOTAL MISMATCHES ACROSS ALL CHECKS: 0").
- Packaged references: LeNet `reference/verify.py` re-checked about 345 M stored values, 0 mismatches
  (`completed_cpsnn_lenet5/results/verify_report.txt`, "TOTAL MISMATCHES: 0 [98s]"). MLP about 254 M values, 0 (`completed_cpsnn_mlp/README.md:15-29`; stage8:350).

## 3. Direct gate-training recipe

Common mechanism (EXACT, code):
- Relaxation: each synapse has 16 logits (per source state), and training uses the mixture softmax(logits/tau) over the 16 gates.
  The mixture collapses to a linear layer or conv on the fixed features px and q(px) = min(px, 1/2) for the shared source.
  No (B, out, in, 16) tensor is built. (`models/gate_layer.py:16-19,80-93,107-114`; `gate_conv.py:7-9,32-40`; stage8:63-71, :361)
- Init: logits ~ N(0, init_std^2) (`gate_layer.py:71`). Random init is mandatory: uniform logits give z = 0 on every synapse because
  the 8 complementary gate pairs cancel (stage8:73-76).
- Temperature: geometric per epoch, tau = tau_start (tau_end/tau_start)^(min(ep, n_anneal-1)/(n_anneal-1)), 1.0 -> 0.05,
  n_anneal = epochs - hard_ft; tau stays at 0.05 afterwards (`train_gate_lenet5.py:41-43`; `train_gate_vgg16_cifar.py:150-151`; `train_gates.py:76-79`).
- Straight-through hard fine-tuning (last hard_ft epochs): the forward pass uses one-hot argmax gates,
  the backward pass uses the softmax gradient (`gate_layer.py:89-92`). Deployment takes the argmax (`gate_layer.py:81-83`).
- Neuron during training: tanh(BN(u)) (`models/baseline.py:22-32`; `gate_conv.py:73-76`; `gate_vgg.py:53`). Optimizer: Adam, constant lr, no schedule
  (`train_gates.py:42`; `train_gate_lenet5.py:29`; VGG `lr_at` returns the constant for gate runs with `--sched const`, `train_gate_vgg16_cifar.py:78-83`).
- Options off in all reported runs: Gumbel noise, entropy penalty, EMA, KD, act_q (`train_gate_vgg16_cifar.py:17-25`).

| | MLP 784-256-10 | LeNet-5 | VGG16 (CIFAR-10) |
|---|---|---|---|
| Script | `train_gates.py --source shr --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02` | `train_gate_lenet5.py --epochs 15 --hard_ft 3` (all defaults) | `train_gate_vgg16_cifar.py --epochs 30 --hard_ft 5 --init_std 2 --lr 0.005` |
| Recorded args | JSON `args` (results/gates/mnist_Gshr_h256_s0_hft3_is0.3_lr0.02.json) | JSON `args` (results/lenet5/mnist_Gshr_lenet5_s0_hft3_is0.3_lr0.02.json) | JSON `args` (results/vgg16/cifar_Gshr_vgg16_s0_hft5_is2_lr0.005.json) |
| Epochs (anneal + STE) | 10 (7 + 3) | 15 (12 + 3) | 30 (25 + 5) |
| init_std | 0.3 (script default 1.0, `train_gates.py:20`) | 0.3 (default, `train_gate_lenet5.py:18`) | 2.0 (script default 0.3, `:37`) |
| lr (Adam) | 0.02 (script default 5e-3, `train_gates.py:19`) | 0.02 (default, `:17`) | 0.005 (script default 0.02, `:36`) |
| Batch | 128 | 128 | 128 |
| tau | 1.0 -> 0.05 | 1.0 -> 0.05 | 1.0 -> 0.05 (log: 1.0, 0.883, ..., 0.05 at ep 24) |
| Augmentation | none (ToTensor + Normalize, `common.py:25`) | none | RandomCrop(32, pad 4) + HFlip (`common.py:99` old loader / `:129` split loader; STATUS:9 "data augmentation") |
| BN re-estimation | none. STE epochs forward the hard gates, so BN statistics already describe the hardened net | none (same reason) | yes, before folding: BN re-estimated under the hard gates on 10,240 training images (40 x 256) (VGG network.json `bn_statistics`; `common.py:154-171`) |
| Train time | about 103 s (JSON `time` 102.96 at ep 9) | about 90 s (LeNet README:148; log ep01 at 12 s) | about 10,000 s (train_gate_full.log:31 "[10000s]"); STATUS:9 says 2.8 h on M4 MPS |
| Hard acc at end of training (float analytic, hard gates) | 97.40% (JSON ep 9 `val_acc_hard` 0.974) | 98.99% (`lenet5_gate_train.log:17` 0.9899) | 80.48% (`train_gate_full.log:32` 0.8048, test set, BN as trained) |

Why VGG needed a different recipe: with LeNet's recipe (init_std 0.3, lr 0.02) the probe stays at chance; the cause is the lr, since the float tanh+BN VGG16 also collapses at Adam 1e-3 (DOC, `../vgg_hardware/docs/STATUS.md:80-84`).
Per-epoch "hard" accuracy during annealing is not meaningful for VGG, because it uses BN statistics gathered under the soft mixture.
STATUS:70-71 says the epoch-11 log shows 12.0% hard while BN re-estimated under hard gates gives 70.4% (DOC). The primary log has 0.1203 at ep10 and 0.2154 at ep11 (`train_gate_full.log:13-14`); see Open question 5.

Evidence that the gates are learned (MLP, shared source): freezing layer 1 at random hard gates gives 92.69% vs 97.40% for full learning, a loss of 4.7 points (DOC, stage8:258-261).

## 4. Results

| Model | Number | Label | Source | Notes |
|---|---|---|---|---|
| MLP, de Bruijn L=16 bit-level | **97.47%** | EXACT | `completed_cpsnn_mlp/results/build_report.json` accuracy_bit_level 0.97470; `results/gates/exact_verify.log:4` full-period 0.9747 | same gates, float analytic 97.40% |
| MLP, plain 4-bit LFSR L=16 | **95.18%** | EXACT | `exact_verify.log:4` "acc LFSR=0.9518" | recovers from L=32 (97.25%); the loss comes entirely from the missing zero state and the repeated start state (stage8:333) |
| MLP reference, Model B (real weights, c=0) | 97.81% | EXACT (float) | `results/mnist_B_h256_s0.json` last epoch val_acc 0.9781 | "8-bit weights" is DOC only (stage8:125,215) |
| MLP gap to Model B | 0.34 pt (97.81 - 97.47); stage8:188 quotes 0.2 to 0.4 for the ind/shr analytic nets | derived | above | single seed |
| LeNet-5, de Bruijn L=16 bit-level | **98.96%** | EXACT | LeNet network.json bit_level_de_bruijn_L16 0.9896; verify_report "0.9896" | float analytic 98.99% |
| LeNet-5, plain 4-bit LFSR L=16 | **97.46%** | EXACT | network.json plain_4bit_lfsr_L16 0.9746 | the stage8:377 loss figures 1.50 / 2.29 pt are 98.96-97.46 / 97.47-95.18 |
| LeNet-5 real-weight float reference (same tanh+BN architecture) | **99.13%** | EXACT (float) | `results/lenet5_float_train.log:17` 0.9913; network.json real_weight_lenet5_reference | Adam 1e-3 cosine, 15 epochs, last epoch (`train_gate_lenet5.py:29-31`). This is the same checkpoint the conversion uses (`convert_fp_lenet_to_cpc.py:37`) |
| LeNet gap | 0.17 pt (99.13 - 98.96) | derived | | |
| VGG16 gate, deployed (closed form, BN re-estimated, 17-level) | **80.10%** | EXACT | VGG network.json closed_form_de_bruijn_L16 0.8010 | caveats below |
| VGG16 gate, float analytic, hard gates, re-estimated BN | 81.57% | EXACT (float) | VGG network.json float_analytic_hard_gates 0.8157 | integer/quantization gap 1.47 pt |
| VGG16 float reference (same tanh+BN architecture) | **84.27%** | EXACT (float) | `results/vgg16/train_float_full.log:32` 0.8427; JSON last = max epoch (ep 29) | float_lr 1e-4, 30 epochs; gap to gate = 4.17 pt |
| VGG16 board, first 1,000 test images | 80.60% (806/1000), 0 mismatches vs golden | BOARD | `../vgg_hardware/docs/STATUS.md:14` | not a 10k number |
| Gate usage: constant gates (FALSE, TRUE, Y, NOT Y) | MLP 27.5% (7.0+6.9+6.8+6.8); LeNet about 34% (8.7+8.6+8.5+8.5, 32-37% per hidden layer, 4.4% in OUT); VGG 26.05% (sum of build_report fractions) | EXACT | MLP README:52; LeNet README:58-60; `completed_cpsnn_vgg16/results/build_report.json` gate_usage | VGG usage is near-uniform: 5.93%-6.52% for every gate |

VGG caveats (important for the paper):
1. The deployed VGG run predates the 5k validation split. Its log shows 391 batches/epoch = ceil(50,000/128)
   (`train_gate_full.log:1`); the current split loader would give 351 with drop_last on 45,000. The header also lacks the
   "train images / val" fields the current script prints (`train_gate_vgg16_cifar.py:144`). So the per-epoch "acc" in both VGG logs
   is on the test set, and training used all 50k images.
2. The checkpoint (ep 29, `trained_from` in VGG network.json) was chosen by test accuracy among epochs 26-29, so the reported accuracy
   is slightly optimistic (DOC, STATUS:72). The float reference's 84.27% is its last and best epoch, so it has no selection bias.
3. Scoring this model on the 5k val split is contaminated (`results/vgg16/eval_deployed_ep29_val_CONTAMINATED.json`: deploy 0.852, hard_bn 0.8694).
4. The code that produced these runs is not in git: `git log` shows only 1bd9f18 for the training script, which already contains the later split edits.
   So the float reference's exact lr schedule is unverified. The current code would give cosine decay for `--float` (`:84-86`).
5. Single seed. On 8k x 5-epoch probes, 3 seeds span 1.7 points (memory note cpsnn-vgg16-accuracy-work; DOC).

## 5. Stream length vs the weighted SC baseline (MLP 784-256-10, MNIST)

Baseline "Model B" as simulated by `stochastic/frasser_streams.py`: all activations share one RNG and all weights share
another; the synapse is XNOR; each neuron's weights are max-normalized, with the scale folded back (stage8:207-209, DOC).
Every row below uses the same first 2,000 test images (`stream_length_frasser.py:13`, `stream_length_gates.py:17` `--n 2000`).
All results are software bitstream simulation, EXACT.

| Model (analytic acc on the 2,000) | seq | L=16 | L=64 | L=256 | L=1024 | Source |
|---|---|---|---|---|---|---|
| Model B (97.05%) | max-length LFSR | 16.55% | 50.60% | 89.00% | **96.30%** | `results/gates/frasser_B.log:16-22` |
| Model B | ideal full period (lds) | 49.15% | 77.55% | 93.15% | 96.70% | frasser_B.log:9-15 |
| Model B | i.i.d. | 12.30% | 17.95% | 25.70% | 39.50% | frasser_B.log:2-8 |
| Gate, independent source (96.85%) | max-length LFSR | **96.60%** | 96.90% | 96.90% | 96.90% | `results/gates/mnist_Gind_..._streams.json` curves.lfsr |
| Gate, shared source (97.30%) | max-length LFSR | 94.00% | 97.55% | 97.40% | 97.25% | `mnist_Gshr_..._streams.json` |
| Gate, shared source | ideal full period | 97.35% | 97.30% | 97.30% | 97.30% | same |
| Gate, shared source | i.i.d. | 78.35% | 91.30% | 96.15% | 97.20% | same |

- The L=16 vs L=1024 statement (stage8:238-239): with a real max-length LFSR, the independent-source gate net reaches 96.6% at L=16,
  while Model B needs L=1024 to reach 96.3%. That is roughly 64x shorter at similar accuracy (1024/16 = 64). Scope: 2,000 images, MLP.
- The deployed configuration (shared source + de Bruijn) gives 97.47% at L=16 on all 10k images (Sec. 4). The nearest Model B value on the 2,000
  images is 96.30% (LFSR) or 96.70% (ideal) at L=1024. The image sets differ, so state the comparison per configuration.
- Stated limitations (DOC, stage8:244-251): fan-in 784 is the worst case for the two-RNG structure (CNN fan-ins of 25-400 would shrink the gap);
  Model B could buy short-stream accuracy with more RNGs; there is no equal-RNG-budget or equal-area comparison; neither model is
  bitstream-aware; single seed, MNIST MLP only. The older Stage 6 Model B curve (21.6% at L=16, 97.0% at L=1024) used a per-input-RNG simulator
  and is optimistic (stage8:253-256).
- Mechanism of the short-stream error: the common-mode term of the single reference bit. Predicted vs measured std: 3.746 vs 3.602 (shared),
  2.123 vs 2.017 (independent) (DOC, stage8:152-176).

## 6. Layer shapes, gate-configuration counts, accumulator widths

Gate configurations = sum over layers of fan-in x n_out (`train_gate_lenet5.py:36`); the JSONs record `gate_configs`.

**MLP**: 784 -> 256 -> 10; 784*256 + 256*10 = 203,264 synapses (`results/gates/...hft3....json` n_synapses 203264; MLP README:3).
Max count: layer0 784*16 = 12,544 (14 bits); OUT 256*16 = 4,096 (stage12:114-116; MLP README:45). EXACT.

**LeNet-5** (`completed_cpsnn_lenet5/README.md:29-35`; network.json `shapes`; EXACT)

| Layer | Type | In -> out | Fan-in | Gate configs | Max count (bits) | After |
|---|---|---|---|---|---|---|
| C1 | gate conv 5x5, pad 2 (level 0) | 1x28x28 -> 6x28x28 | 25 | 150 | 400 (9) | thresholds, 2x2 OR pool -> 6x14x14 |
| C3 | gate conv 5x5, full channel connection | 6x14x14 -> 16x10x10 | 150 | 2,400 | 2,400 (12) | thresholds, pool -> 16x5x5 |
| C5 | gate FC | 400 -> 120 | 400 | 48,000 | 6,400 (13) | thresholds |
| F6 | gate FC | 120 -> 84 | 120 | 10,080 | 1,920 (11) | thresholds |
| OUT | gate FC | 84 -> 10 | 84 | 840 | 1,344 (11) | argmax |
| **Total** | | | | **61,470** (150+2,400+48,000+10,080+840) | | |

Stage 12 unifies the FC-engine accumulator at 14 bits (stage12:114-116, DOC). C3 is fully connected across channels, unlike the original LeNet-5 table (README:141).

**Gate VGG16** (cfg `models/gate_vgg.py:18`; VGG network.json `layers`; counts from a local script over the cfg, EXACT;
every conv is 3x3, pad 1 at level 0, followed by BN+tanh; the threshold neuron is folded; a pool is a 2x2 OR)

| Layer | In -> out (before pool) | Fan-in | Gate configs | Max count (bits) | Pool after |
|---|---|---|---|---|---|
| conv0 | 3x32x32 -> 64x32x32 | 27 | 1,728 | 432 (9) | |
| conv1 | 64x32x32 -> 64x32x32 | 576 | 36,864 | 9,216 (14) | yes -> 16x16 |
| conv2 | 64x16x16 -> 128 | 576 | 73,728 | 9,216 (14) | |
| conv3 | 128x16x16 -> 128 | 1,152 | 147,456 | 18,432 (15) | yes -> 8x8 |
| conv4-6 | 128/256/256 x8x8 -> 256 | 1,152 / 2,304 / 2,304 | 294,912 / 589,824 / 589,824 | 18,432 / 36,864 / 36,864 (15/16/16) | after conv6 -> 4x4 |
| conv7-9 | 256/512/512 x4x4 -> 512 | 2,304 / 4,608 / 4,608 | 1,179,648 / 2,359,296 / 2,359,296 | 36,864 / 73,728 / 73,728 (16/17/17) | after conv9 -> 2x2 |
| conv10-12 | 512x2x2 -> 512 | 4,608 each | 2,359,296 each | 73,728 (17) | after conv12 -> 1x1 |
| OUT | gate FC 512 -> 10 | 512 | 5,120 | 8,192 (14) | argmax |
| **Total** | | | **14,715,584** (matches network.json `gate_configurations` and JSON `gate_configs`) | | |

A 4-bit code per configuration gives 58,862,336 bits = 7.36 MB of raw gate codes (derived: 14,715,584 x 4 / 8 / 10^6). The board packet is 7.95 MB
(STATUS:112) and includes packing/other fields, which I did not analyze. Hardware accumulator: 17 bits, max 4608 x 16 = 73,728
(DOC, `../vgg_hardware/docs/ARCHITECTURE.md:24,49`).

## 7. Items the novelty reviews attribute to prior work (do not claim)

| Item | Attributed to | Source |
|---|---|---|
| SCC definition c; q(c) as a convex combination; joint-distribution table; correlated AND = product/min/max(a+b-1,0); correlated XOR = \|px-py\|; MUX SCC generator; joint optimisation of SCC and truth table (CCC) | Alaghi & Hayes, ICCD 2013 (Def. 1, Eq. 3, Table II, Figs. 4, 7, 8); multilinear form from Parker & McCluskey 1975; variance closed form from Parhi, Riedel & Parhi ICCD 2015 | stage11:8-35 |
| The 16-gate function tables (stage 8, Sec. 1) are "derived mechanically" from ICCD 2013 | Alaghi & Hayes 2013 | stage8:389; stage11:31-34 |
| Relaxed 16-gate selection + backprop + argmax at inference | Petersen et al., Deep Differentiable Logic Gate Networks, NeurIPS 2022; Gumbel variant Kim, IEEE Access 2023 / arXiv:2506.07500; conv variant arXiv:2411.04732; t-norm relaxations in Petersen supp. D | stage11:56-60; stage8:387 |
| Independent-source config = 5-level quantized net | Petersen gate table with a2 = 1/2; SC x vs NOT x = BNN (Hirtzlin 2019; Wang 2018); LR-nets (Shayer ICLR 2018), Relaxed Quantization | stage8:388 |
| Shared-source config as a discrete-basis KAN | math: Alaghi & Hayes 2013; OR with a correlated zero stream = ReLU is Frasser's neuron; piecewise-linear KAN = {0, +-1} ReLU net (arXiv:2503.01702); Symbolic-KAN, SCKAN, SMURF | stage8:389; stage8:54 |
| 1/L deterministic convergence with a shared RNG; a counter or any full-period sequence gives identical counts | deterministic/unary SC: Jenson & Riedel ICCAD 2016; Najafi low-discrepancy SC; Faraji DATE 2019 | stage8:93, :294, :390 |
| Correlated-OR max-pooling | Frasser et al. (baseline; IEEE TNNLS 34(12):10408-10418, 2023) | stage8:363; stage11:92 |
| SC correlation matrices, low-rank latent RNG | Hoffend & Hayes 2021; Liu, Parhi, Riedel & Parhi Asilomar 2017; Frasser K = 2 architecture | stage11:61-64, :78 |
| Reduction theorem (correlated XNOR = MAC when \|x\| >= \|w\|) | possibly new but weak; may exist as an uncommented step | stage11:50-53 |
| What remains defensible | the combination "difflogic gate selection moved into SC via a correlated source, with no weight storage" plus its hardware consequences, and the measured stream-length advantage if the fair comparison holds | stage8:395-396 |
| Reviewer risk | ternary equivalence: a level-domain ternary adder is 1.7x fewer LUT and about 10x fewer FF, and is also bit-exact; report it as a baseline | stage12:202-213 (MODEL/SYNTH per-row numbers there, yosys) |

## Self-check (sources re-opened after drafting)

| # | Number | Re-checked in | Result |
|---|---|---|---|
| 1 | MLP 97.47% | `exact_verify.log:4` 0.9747; MLP README:10; build_report 0.97470 | OK |
| 2 | MLP plain LFSR 95.18% | `exact_verify.log:4` 0.9518; README:12 | OK |
| 3 | MLP Model B 97.81% | `results/mnist_B_h256_s0.json` ep 9 val_acc 0.9781 | OK |
| 4 | LeNet 98.96% | network.json 0.9896; verify_report "0.9896"; README:11 | OK |
| 5 | LeNet plain LFSR 97.46% | network.json 0.9746; README:13 | OK |
| 6 | LeNet FP32 99.13% | `lenet5_float_train.log:17` 0.9913 | OK |
| 7 | LeNet float analytic 98.99% | `lenet5_gate_train.log:17` 0.9899; build_report 0.98990 | OK |
| 8 | VGG 80.10% / 81.57% | VGG network.json 0.8010 / 0.8157 | OK |
| 9 | VGG float ref 84.27% | `train_float_full.log:32` 0.8427 | OK |
| 10 | VGG train-end 80.48% | JSON ep 29 val_acc_hard 0.8048; log:32 | OK |
| 11 | 61,470 / 14,715,584 / 203,264 | the two network.json `gate_configurations`; MLP JSON n_synapses; my cfg script total 14715584 | OK |
| 12 | 67,840,000 counts, 0 mismatches | re-ran the script: "TOTAL MISMATCHES: 0" | OK |
| 13 | Gate-ind 96.6% at L=16 (LFSR) | Gind streams.json lfsr16 0.966 (n = 2000) | OK |
| 14 | Model B 96.3% at L=1024 (LFSR) | frasser_B.log:22 0.9630 | OK |
| 15 | Recipes (15/3, 0.3, 0.02; 30/5, 2.0, 0.005; 10/3) | the three JSON `args` dicts | OK |

## Open questions / inconsistencies

1. **VGG test-set selection.** 80.10% comes from a checkpoint chosen on the test set (STATUS:72), and the run trained on all 50k images. The paper
   must either state this or retrain with the 5k val split. The "hard at train time 80.48%" was logged on the test set with BN as trained.
2. **Identity runtime.** 18 s (stage12:73), "about 30 s" (script:11), 22.0 s in my run. Quote a measured value with the machine named.
3. **Model B "8-bit weights"** is only prose (stage8:125,215); the JSON `args` show no bit width. Check `train_mnist.py`/`frasser_streams.py` before
   printing "8-bit".
4. **Stream-length comparison mixes image sets.** The 64x claim uses 2,000 images and the independent-source net, not the deployed
   shared-source/de Bruijn net. The deployed net's 97.47% is on 10k images. Also, stage8 rounds 0.9735 to 97.4% and 0.7835 to 78.4% (round-half-up of 97.35/78.35).
5. **VGG hard-accuracy anecdote.** STATUS:70-71 says the epoch-11 log shows 12.0%, but `train_gate_full.log` ep11 shows hard_acc 0.2154 and ep10 shows 0.1203.
   Probably an off-by-one epoch index in the prose; the 70.4% value has no primary artifact that I found.
6. **Float VGG lr schedule unverified.** The run predates the committed script (single commit 1bd9f18). Current code would apply cosine decay to `--float`.
7. **The VGG ternary identity is not checked by `verify_ternary_equivalence.py`** (MLP + LeNet only). The VGG build checked 4 images bit-level
   (build_report), and the board/SIM checks are hardware-side.
8. **dir = -1 thresholds can be -1** for a descending neuron (`exact_inference_cnn.py:38`; flagged at `../vgg_hardware/docs/yolo_hw_map.md:533`). This is harmless
   in software; the hardware encoding matters.
9. **Single seed for every accuracy.** No variance estimate exists for the MLP, LeNet or VGG deployed models.
