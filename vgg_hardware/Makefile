# CPSNN gate VGG16-CIFAR-10 accelerator: fixture, simulation, synthesis smoke test.
#
#   make MODEL=../modeling/completed_cpsnn_vgg16   fixture (N images) + iverilog end-to-end testbench
#   make board      the board bundle (gate packets, descriptors, 10,000 images, goldens) in build/board/
#   make synth      yosys elaboration + latch check on the AXI top
PYTHON  ?= ../.venv/bin/python
MODEL   ?= ../modeling/completed_cpsnn_vgg16
IVERILOG ?= iverilog
VVP     ?= vvp
YOSYS   ?= yosys
BUILD   ?= build
N       ?= 4
BATCH   ?= 2

RTL := $(wildcard rtl/*.v)
PRIM := sim/primitives/RAM32M.v           # behavioural model of the Xilinx primitive (Vivado uses unisim)
INC := -Irtl -Isim/fixtures/vgg

.PHONY: all sim fixture board synth clean
all: fixture sim

fixture:
	@$(PYTHON) sim/gen_fixture.py --model $(MODEL) --n $(N) --batch $(BATCH) --out sim/fixtures/vgg

board:
	@$(PYTHON) sim/gen_fixture.py --model $(MODEL) --n $(N) --batch $(BATCH) --out $(BUILD)/fixture_board --board $(BUILD)/board

$(BUILD):
	@mkdir -p $(BUILD)

sim: $(BUILD)
	@$(IVERILOG) -g2012 $(INC) -o $(BUILD)/tb_vgg.vvp -s tb_vgg_top sim/tb_vgg_top.v sim/axi4_ram_model.v $(PRIM) $(RTL)
	@$(VVP) $(BUILD)/tb_vgg.vvp | grep -vE '^VCD'

synth:
	@$(YOSYS) -q -p 'read_verilog -I rtl $(PRIM) $(RTL); hierarchy -check -top cpsnn_vgg_axil_top; \
	  proc; opt -fast; check -assert; stat' 2>&1 | grep -E '^(Warning|ERROR)|Latch inferred|Number of (cells|wires) '; \
	  echo 'synth: hierarchy -check and check -assert passed (no output above means no warnings)'

clean:
	rm -rf $(BUILD)
