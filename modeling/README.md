# cpsnn — Correlation-Programmable Stochastic Neural Network

Research workspace, independent of the surrounding `vgg` hardware project.

## Layout
```
docs/       stage1_math_foundation.md          Stage 1+2: joint-Bernoulli algebra, 16-gate table, SCC parameter, XNOR synapse
            stage3_4_synapse_and_implementation.md
theory/     verify_stage1.py                   40 numeric checks (grid + real bitstreams) behind the Stage 1 claims
models/     correlation_synapse.py             CorrelationXNORFunction (manual backward), phi_gate / phi_gate_bank (16 gates)
            correlation_linear.py              CorrelationLinear: c_mode zero|one|learn|ternary|positive, operator mixture
            correlation_conv.py                CorrelationConv2d (unfold-based)
            baseline.py                        MLP (A), CorrelationMLP (B..F), build_model
stochastic/ rng.py bitstream.py correlation.py boolean_gates.py   Mode B finite-bitstream simulator + correlation generators
experiments/train_mnist.py stream_length.py analyze_c.py ablation_c.py
tests/      14 pytest tests (gate equations, generator hits target q, bitstream vs expectation)
```

## Weight-free gate networks (Stage 8, current direction)
No weights: every synapse is one of the 16 two-input gates; input 1 is the activation stream, input 2 a
per-layer random-source stream.  Training only chooses the gate.  Write-up: `docs/stage8_gate_networks.md`.
```
models/gate_layer.py              GateLinear (source ind|shr|inv|mix), GateMLP, softmax -> STE -> argmax
stochastic/gate_streams.py        exact bit-level Mode B for hardened gate layers; rng iid | lds | lfsr
stochastic/frasser_streams.py     faithful two-RNG baseline (one activation RNG, one weight RNG)
theory/gate_library.py            which function each gate computes under each source state
theory/variance_decomposition.py  short-stream error = common mode of the single source bit
experiments/train_gates.py        e.g. --source ind --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02
experiments/stream_length_gates.py, stream_length_frasser.py, summarize_gates.py, hw_estimate_gates.py
stochastic/exact_inference.py     integer closed form + bit-true gate-by-gate simulator (shared source)
experiments/verify_exact_inference.py   cross-checks all implementations on the trained net and exports
                                  gate hex files, neuron thresholds and golden vectors to results/gates/exact/
```

## Setup
```
.venv/bin/python -m pytest -q          # all tests
.venv/bin/python theory/verify_stage1.py
```

## Runbook (Stage 5/6) — launch manually
MNIST is downloaded by torchvision on first run (~11 MB into ./data).
```
# six models, hidden 256 (A/B/C have ~204k params, D/E ~407k, F ~1.4M)
for m in A B C D E F; do .venv/bin/python experiments/train_mnist.py --model $m --epochs 10; done
# parameter-matched baselines (~407k)
.venv/bin/python experiments/train_mnist.py --model A --hidden 512 --epochs 10
.venv/bin/python experiments/train_mnist.py --model B --hidden 512 --epochs 10
# ablation 3 (positive-only c) and ternary annealing
.venv/bin/python experiments/train_mnist.py --model D --positive --epochs 10
.venv/bin/python experiments/train_mnist.py --model D --reg_ternary 1e-4 --epochs 10
# what was learned
.venv/bin/python experiments/analyze_c.py --log results/mnist_D_h256_s0.json --model D
# Mode B: finite bitstreams, L = 16..1024  (CPU, ~15 min for 1000 images)
.venv/bin/python experiments/stream_length.py --ckpt results/mnist_D_h256_s0.pt --model D --n 1000
.venv/bin/python experiments/stream_length.py --ckpt results/mnist_B_h256_s0.pt --model B --n 1000
```
Each training log (results/*.json) records per epoch: losses, accuracy, c histogram per layer, fraction of c near
{-1,0,+1}, operator-choice fractions, activation headroom mean(1-|x|), and the theta gradient norm.
