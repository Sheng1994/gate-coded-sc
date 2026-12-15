# Gate-Coded Stochastic Computing — artifact

Artifact for the FPGA '27 paper

> Sheng Lu and Chenyun Pan. *Gate-Coded Stochastic Computing: FPGA Neural-Network Accelerators with
> Runtime-Programmable Logic-Gate Synapses.* Proceedings of the 2027 ACM/SIGDA International Symposium on Field
> Programmable Gate Arrays (FPGA '27), Berkeley, CA, USA. https://doi.org/10.1145/3831584.3874721

It contains everything the authors created for the paper: the gate-network models, the gradient-free FP32-to-gate
conversion, the closed-form (integer) and clock-by-clock golden models, the RTL of both accelerators (LeNet-5 and VGG16
on a Zynq XC7Z020), the simulation fixtures and testbenches, the Vivado / MicroZed build and board scripts, the ARM-side
drivers, the INT3/INT4 comparison engines, and the logs and reports behind every table of the paper.
Bitstreams and board data bundles are archived separately (see [Large files](#large-files)).

## Contents

```
modeling/          Python: gate layers, models, stochastic-stream simulator, exact (closed-form) inference,
                   FP32 -> gate conversion (conversion/), training and export scripts (experiments/), tests (tests/),
                   theory checks (theory/), exported models (completed_cpsnn_*), result logs (results/)
lenet_hardware/    LeNet-5 accelerator: rtl/, sim/ (fixture generator, testbench, 20-image fixture), fpga/ (Vivado and
                   MicroZed scripts), sw/ (PS driver), tools/, docs/ (ARCHITECTURE.md, STATUS.md), artifacts/reports/
lenet_hardware/    (post-route reports and the 10,000-image board log of every build)
vgg_hardware/      VGG16 accelerator, same layout; two engines: gate stream (ENGINE=0, the paper's design) and the
                   level-domain comparison engine (ENGINE=1, not used in the paper)
baselines/
  int_engine/      DSP-free INT4 / INT3 VGG16 engines at equal throughput, cost and power models (paper Table 6)
  stream_length_sw/ accuracy of gate conversion vs INT4/INT3 PTQ for stream lengths L = 4..32 (paper Table 6)
docs/
  PROJECT_NOTES.md  environment, what is and is not in the repository, how to regenerate untracked files
  paper_facts/      the fact sheets the paper was written from; every number is tagged BOARD / SIM / IMPL / EXACT /
                    DERIVED / ESTIMATE with its source file
requirements.txt  exact Python package versions used for every result
```

Most design documents (`*/docs/STATUS.md`, `ARCHITECTURE.md`, `baselines/*/README.md`) are written in Chinese; the
fact sheets in `docs/paper_facts/` summarize them in English with pointers to the original logs.

## Requirements

| Purpose | Needed |
|---|---|
| Models, conversion, golden models, tests | Python 3.14 with `requirements.txt` (numpy, torch, torchvision, pytest); CPU is enough for LeNet-5, a CUDA or Apple-MPS GPU is recommended for VGG16 |
| RTL simulation | Icarus Verilog (`iverilog`/`vvp`) or Verilator; Yosys for the elaboration check |
| Implementation | AMD Vivado 2026.1 (proprietary), part `xc7z020clg400-1` |
| Board runs | Avnet MicroZed 7020 with embedded Linux on an SD card, UART at `/dev/ttyUSB0`, `pyserial` on the host |
| Datasets | MNIST (http://yann.lecun.com/exdb/mnist/, downloaded by torchvision on first use) and CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html, `cifar-10-python.tar.gz`, extracted to `cifar-10-batches-py/`) |
| FP32 VGG16-BN teacher | `cifar10_vgg16_bn-6ee7ea24.pt` from https://github.com/chenyaofo/pytorch-cifar-models, release `vgg`; place it in `~/.cache/torch/hub/checkpoints/` (not redistributed here) |

Vivado, the MicroZed board and the datasets/teacher are third-party; they are described here but not provided.

```sh
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd modeling && ../.venv/bin/python -m pytest -q          # unit tests of gates, streams, exact inference
```

## Paper claims and how to check them

Paths are relative to the repository root. "Recorded" means the result is written in the repository (log or
report); "regenerate" gives the command that recomputes it.

| Paper item | Value | Recorded in | Regenerate |
|---|---|---|---|
| Table 2, gate LeNet-5 (direct training), exact and board | 98.96 % / 98.96 % | `modeling/completed_cpsnn_lenet5/results/verify_report.txt`; board: `lenet_hardware/artifacts/reports/microzed_lenet_f142.857143_v7d_poolpipe_20260914/board_run_10k.log` | `modeling/experiments/train_gate_lenet5.py`, `build_completed_lenet5.py`; reference check `modeling/completed_cpsnn_lenet5/reference/verify.py` |
| Table 2, gate LeNet-5 (conversion) | 98.75 % | `modeling/results/lenet_conversion/summary.md` (run E, exact and clock-by-clock deploy model, 0 mismatches) | `modeling/experiments/run_lenet_conversion.sh matrix` |
| Table 2, gate VGG16 (conversion: initial mapping / reconstruction) | 86.54 % / 91.35 % | `modeling/results/vgg_conversion/summary.md` (runs D and E) | `modeling/experiments/run_vgg_conversion.sh matrix`; export with `build_converted_vgg16.py` |
| Table 2, gate VGG16 on the board, 10,000 images | 91.35 %, 0 mismatches | `vgg_hardware/docs/STATUS.md` (v7b, 2026-09-25) and `docs/paper_facts/vgg_hw.md` | `vgg_hardware`: `make board`, `fpga/board_run.sh` with the v7b bitstream |
| Table 3, PTQ baselines (INT8 ... binary, GPTQ on the gate class) | see table | `modeling/results/ptq_vgg16/ptq.log`, `gptq_gate.log` | `modeling/experiments/ptq_vgg16.py`, `gptq_gate_vgg16.py` |
| Table 4, LeNet-5 implementation | 42,784 LUT, 10,978 LUTRAM, 48,976 FF, 24 BRAM, WNS +0.086 ns | `lenet_hardware/artifacts/reports/microzed_lenet_f142.857143_v7d_poolpipe_20260914/` (`summary.txt`, `utilization.rpt`, `timing_summary.rpt`) | `lenet_hardware/fpga/run_remote.sh fpga/microzed/bd_lenet.tcl ...` (see `lenet_hardware/README.md`) |
| Table 4, VGG16 implementation | 27,859 LUT, 6,065 LUTRAM, 29,929 FF, 124 BRAM, WNS +0.051 ns | `vgg_hardware/artifacts/reports/microzed_vgg_f142.857143_v7b_fc1x1_hp2_20260913/` | `vgg_hardware/fpga/run_remote.sh fpga/microzed/bd_vgg.tcl ...` (see `vgg_hardware/README.md`) |
| Table 4, board power (whole board, running) | 3.33 W / 3.81 W | `docs/paper_facts/sweeps.md` section 12 (shunt measurement, 2026-09-27) | measurement setup described there |
| Throughput, LeNet-5 | 217,375 images/s | `board_run_10k.log` above | board run |
| Throughput, VGG16 | 185.5 images/s | `vgg_hardware/docs/STATUS.md` (v7b), `docs/paper_facts/vgg_hw.md` | board run |
| Table 6, INT4/INT3 engines vs gate engine, L = 4..32 | see table | `baselines/int_engine/README.md`, `results/*.csv`, `logs/`; accuracy: `baselines/stream_length_sw/README.md`, `modeling/results/rebuttal_L/` | `baselines/int_engine/scripts/`, `modeling/experiments/run_rebuttal_L.sh conv|ptq` |
| Proposition 1 / closed form, bit-exactness of hardware vs golden | 0 mismatches | `modeling/completed_cpsnn_*/results/verify_report.txt`, `vgg_hardware/eval/ld_equiv/` | `modeling/theory/`, `modeling/tests/`, `make sim` in both hardware directories |

## Quick functional check (no FPGA needed)

```sh
cd modeling && ../.venv/bin/python -m pytest -q                       # gate algebra, streams, exact inference
../.venv/bin/python theory/verify_stage1.py                            # numeric checks of the gate algebra
cd ../lenet_hardware && make sim                                       # RTL vs golden on the committed 20-image fixture
make synth                                                             # Yosys elaboration + latch check
cd ../vgg_hardware && make synth
```

`make sim` in `lenet_hardware` compares every layer output of 20 MNIST images against the golden model and prints the
number of mismatches (expected: 0). With Icarus Verilog this takes more than 20 minutes; the Python checks take a few
minutes.

## Full reproduction

1. **Models.** Train the directly trained gate LeNet-5 (`train_gate_lenet5.py`) or convert the FP32 teachers
   (`run_lenet_conversion.sh`, `run_vgg_conversion.sh`); export them for the hardware with
   `build_completed_lenet5.py` / `build_converted_vgg16.py`. The exported models used in the paper are committed
   (`modeling/completed_cpsnn_lenet5/`, `modeling/completed_cpsnn_vgg16_converted/`: gate codes and thresholds).
2. **Simulation.** `make` in `lenet_hardware`; `make MODEL=../modeling/completed_cpsnn_vgg16_converted N=4` in
   `vgg_hardware`.
3. **Implementation.** The `fpga/` scripts run Vivado on a build host configured in `fpga/remote.env`
   (host, user, project directory, Vivado settings script, part, UART). Each build writes its reports to
   `artifacts/reports/<tag>/`.
4. **Board.** `make board` builds the data bundle (gate packets, descriptors, images, labels, goldens);
   `fpga/board_run.sh <bitstream> <n>` boots, programs and runs the MicroZed and prints accuracy, mismatches against the
   golden model and throughput.

## Large files

The data record on Zenodo, **DOI: [10.5281/zenodo.25225280](https://doi.org/10.5281/zenodo.25225280)**, holds:

| Directory | Contents | Paper use |
|---|---|---|
| `lenet5_v7d_poolpipe/` | bitstream and `.xsa` of the LeNet-5 build | Table 4, board results |
| `vgg16_stream_engine_v7b/` | bitstream and `.xsa` of the VGG16 gate-stream build | Table 4, board results |
| `vgg16_stream_engine_board_bundle_10k/` | gate packets, layer descriptors and golden outputs of the 10,000-image VGG16 board run | board results |
| `vivado_projects/` | the complete Vivado 2026.1 projects of both builds (sources, block design, synthesis and implementation runs, logs) | Table 4 |
| `vgg16_converted_stream_length_models/` | the ten converted VGG16 models (`*.pt`) and their result files (`*.json`) of the stream-length sweep (L = 2..32) | Table 6 |

Not provided: golden vectors (`*.npz`) and the other model checkpoints, which the scripts regenerate (see
`docs/PROJECT_NOTES.md`); the third-party datasets and teacher model (see Requirements); Vivado and the board.

## Notes on provenance

- A few raw board logs that `STATUS.md` cites under `build/` (for example the 10,000-image VGG16 run) were kept only in
  the local build directories and are not in the repository; their results are recorded in `vgg_hardware/docs/STATUS.md`
  and `docs/paper_facts/`.
- The board power numbers are a single whole-board shunt measurement; the setup and its uncertainty are in
  `docs/paper_facts/sweeps.md` section 12.
- Generative AI tools were used to assist with code development; the authors reviewed and tested the code.

## License

MIT (see `LICENSE`).

## Contact

Sheng Lu (sxl2408@mavs.uta.edu), Chenyun Pan (chenyun.pan@uta.edu), The University of Texas at Arlington.
