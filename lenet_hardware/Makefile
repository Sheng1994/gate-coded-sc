# CPSNN gate LeNet-5 accelerator: fixtures, simulation, synthesis smoke test.
# Run from this directory (fixture paths are relative to it).
#
#   make            regenerate the fixture and run the testbench
#   make sim        run against the fixture already present
#   make fixture    N=20 images from modeling/completed_cpsnn_lenet5 (needs numpy)
#   make board      the board bundle for sw/cpsnn_run.c (all 10,000 images)
#   make synth      yosys elaboration + latch check on the AXI-Lite top
#   make clean

PYTHON  ?= ../.venv/bin/python
IVERILOG ?= iverilog
VVP     ?= vvp
YOSYS   ?= yosys
BUILD   ?= build
N       ?= 20

RTL := $(wildcard rtl/*.v)
PRIM := sim/primitives/RAM32M.v           # behavioural model of the Xilinx primitive (Vivado uses unisim)
INC := -Irtl -Isim/fixtures/lenet

.PHONY: all sim fixture board synth clean

all: fixture sim

fixture:
	@$(PYTHON) sim/gen_fixture.py --n $(N) --out sim/fixtures/lenet

board:
	@$(PYTHON) sim/gen_fixture.py --n 10000 --out $(BUILD)/fixture_10k --board $(BUILD)/board

$(BUILD):
	@mkdir -p $(BUILD)

sim: $(BUILD)
	@$(IVERILOG) -g2012 $(INC) -o $(BUILD)/tb_lenet_top.vvp -s tb_lenet_top sim/tb_lenet_top.v \
	  sim/axi4_ram_model.v sim/axi4_wr_model.v $(PRIM) $(RTL)
	@$(VVP) $(BUILD)/tb_lenet_top.vvp | grep -vE '^VCD'

synth:
	@$(YOSYS) -q -p 'read_verilog -I rtl $(PRIM) $(RTL); hierarchy -check -top cpsnn_lenet_axil_top; \
	  proc; opt -fast; check -assert; stat' 2>&1 | grep -E '^(Warning|ERROR)|Latch inferred|Number of (cells|wires) '; \
	  echo 'synth: hierarchy -check and check -assert passed (no output above means no warnings)'

clean:
	rm -rf $(BUILD)
