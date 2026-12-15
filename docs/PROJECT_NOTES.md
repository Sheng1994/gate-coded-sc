# cpsnn — weight-free stochastic-computing gate networks

```
modeling/        models, exact / clock-by-clock inference, training and export scripts, theory checks, tests,
                 the FP32 -> hard-gate conversion (conversion/, docs/conversion_design_*.md) and the completed_*
                 hardware exports
lenet_hardware/  board-verified bit-serial gate LeNet-5 accelerator (MicroZed 7020)          docs/STATUS.md
vgg_hardware/    descriptor-driven gate VGG16 accelerator; the converted VGG16 runs on it     docs/STATUS.md
```

Results: `modeling/results/lenet_conversion/summary.md`, `modeling/results/vgg_conversion/summary.md`,
`lenet_hardware/docs/STATUS.md`, `vgg_hardware/docs/STATUS.md`.

## Environment

```
python3.14 -m venv cpsnn/.venv && cpsnn/.venv/bin/pip install -r cpsnn/requirements.txt
cd cpsnn/modeling && ../.venv/bin/python -m pytest -q
```

Scripts run from `cpsnn/modeling` with `../.venv/bin/python`; the hardware Makefiles run from their own directory with
the same interpreter.  Documents written before the code moved into `modeling/` say `.venv/bin/python` from `cpsnn/`
and `cpsnn/experiments/...`: read both as `cpsnn/modeling`.  Hardware flows also need verilator, iverilog and yosys
locally, and Vivado 2026.1, the MicroZed UART helper and pyserial on the build host (`*/fpga/remote.env`).

## Not in git

Large or regenerated files stay out (`cpsnn/.gitignore`).  Retraining a checkpoint changes every number built on it.

| What | Where | Needed by | How to get it |
|---|---|---|---|
| MNIST | `modeling/data/MNIST` | everything MNIST | the training and `build_completed_*` scripts download it; the conversion scripts (`download=False`) need it present |
| CIFAR-10 | `python_scnn/data/cifar-10-batches-py` | every VGG16 script (`--data ../../python_scnn/data`) | `torchvision.datasets.CIFAR10(root, download=True)` |
| COCO val2017 images + `instances_val2017.json`, 512 unlabeled test2017 calibration images, darknet `yolov3-tiny.cfg` / `.weights` | `modeling/data/coco`, `modeling/data/darknet` | every YOLOv3-tiny script and test | `modeling/experiments/fetch_yolo_data.sh` (0.9 GB; the annotation file is range-read out of the COCO zip) |
| YOLO detection JSONs | `modeling/data/yolo_runs` | re-scoring a run | `experiments/eval_yolov3_tiny_fp.py`, `convert_fp_yolov3_tiny_to_cpc.py` |
| FP32 VGG16-BN teacher | `~/.cache/torch/hub/checkpoints/cifar10_vgg16_bn-6ee7ea24.pt` | `convert_fp_vgg16_to_cpc.py`, `build_converted_vgg16.py` | `python_scnn/import_fp.py` |
| checkpoints `*.pt` (all but `modeling/results/lenet5/mnist_float_lenet5_s0.pt`) | `modeling/results/`, `completed_*/model/checkpoint.pt` on the original machine | rebuilding exports and goldens | the training / conversion scripts |
| goldens `*.npz` | `modeling/completed_*/data/` | `reference/verify.py`, `experiments/verify_ternary_equivalence.py`, `lenet_hardware` `make` / `make fixture` / `make board`, all `vgg_hardware` simulation and deployment | `experiments/build_completed_*.py`, `build_converted_vgg16.py` from the checkpoint (they refuse to overwrite an export) |
| VGG16 gate files `*_gates.hex` | `modeling/completed_cpsnn_vgg16*/model/` | `vgg_hardware` `sim/gen_fixture.py`, `tools/deploy_model.sh` | the same build scripts |
| hardware `build/`, `vgg_hardware/sim/fixtures/`, `artifacts/board/`, bitstreams, `.xsa`, `.dcp` | local build directories; build host `/home/sheng/Work/cpsnn_{lenet,vgg}/artifacts/reports/<build>/` | board runs | Makefiles and `fpga/` scripts (one directory per build tag) |

## Works on a clean clone

- `cd cpsnn/modeling && ../.venv/bin/python -m pytest -q` (81 tests), `theory/verify_stage1.py`,
  `experiments/fpga_cost_model.py`, `vgg_hardware/tools/cost_model.py`
- `lenet_hardware`: `make sim` (the committed 20-image fixture), `make synth`; `vgg_hardware`: `make synth`
