# vgg_hardware/

RTL, simulation and MicroZed 7020 deployment of the weight-free gate VGG16 for
CIFAR-10 (`../modeling/completed_cpsnn_vgg16*/`): one descriptor-driven
16 x 256-lane bit-serial gate engine, activations on chip, the 7.95 MB gate
packet stream read from DDR one output block ahead.  Same leaf cells and the
same flow as `../lenet_hardware/`.

```
rtl/     leaf cells (shared with lenet_hardware), AXI4 reader, packet fetcher, engine, core, AXI top
sim/     gen_fixture.py (packets, descriptors, images, per-layer golden words), tb_vgg_top.v, the DDR model
tools/   pack_model.py (all memory formats), cost_model.py (cycles vs DDR per layer)
fpga/    remote Vivado scripts, OOC synthesis, MicroZed block design with GP0 + HP0
sw/      cpsnn_vgg_run.c - the PS driver: packets into DDR, descriptors, images, results, goldens
docs/    ARCHITECTURE.md, STATUS.md
```

```sh
make MODEL=../modeling/completed_cpsnn_vgg16 N=4      # fixture + iverilog end-to-end (4 images, batch 2)
make board MODEL=...                                    # build/board/: gates.bin desc.bin images.bin labels.bin golden.bin
make synth
fpga/run_remote.sh fpga/microzed/synth_ooc.tcl -tclargs -period 10.0
fpga/run_remote.sh fpga/microzed/bd_vgg.tcl -tclargs -tag <name> [-batch 2]
fpga/build_arm.sh && fpga/sync_board.sh
```

The register map is `rtl/cpsnn_vgg_regs.vh`; the packet and descriptor
formats are in `tools/pack_model.py` and `docs/ARCHITECTURE.md`.
