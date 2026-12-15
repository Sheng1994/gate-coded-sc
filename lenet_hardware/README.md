# lenet_hardware/

RTL, simulation and MicroZed 7020 deployment of the weight-free gate LeNet-5 in
`../modeling/completed_cpsnn_lenet5/`: a bit-serial gate array with the gate
numbers loaded at run time.  Every number in `docs/STATUS.md` is measured.

```
rtl/       the accelerator: three engines (C1, C3, FC), the buffers, the AXI4-Lite top
sim/       fixture generator (from the completed model + goldens) and the end-to-end testbench
tools/     pack_model.py - the memory images the RTL, the testbench and the board share
fpga/      remote Vivado build (sync/run/fetch), OOC synthesis, the MicroZed block design
sw/        cpsnn_run.c - the PS-side Linux driver: loads the model, streams MNIST, checks goldens
docs/      ARCHITECTURE.md (what is built and why), STATUS.md (what has been verified)
```

```sh
make            # fixture (20 images) + iverilog end-to-end testbench
make board      # the 10,000-image board bundle in build/board/
make synth      # yosys elaboration and latch check
fpga/run_remote.sh fpga/microzed/synth_ooc.tcl -tclargs -period 10.0      # area and fmax
fpga/run_remote.sh fpga/microzed/bd_lenet.tcl  -tclargs -tag <name>       # bitstream
fpga/build_arm.sh                                                          # the ARM driver
```

The whole 10,000-image test set runs in Verilator (see `docs/STATUS.md` for the
command); iverilog takes about 20 s per image, so `make` keeps to 20.

The design is `docs/ARCHITECTURE.md`; the register map is `rtl/cpsnn_lenet_regs.vh`.
