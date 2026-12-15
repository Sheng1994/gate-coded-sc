# RTL equivalence of the gate-stream row pair (cpsnn_gate_pair + debruijn4) and the level-domain lane arithmetic.
IVERILOG ?= iverilog
VVP      ?= vvp
RTL  := ../../rtl
SRCS := tb_ld_equiv.v ../../sim/primitives/RAM32M.v $(RTL)/debruijn4.v $(RTL)/cpsnn_popcount.v $(RTL)/cpsnn_gate_pair.v
.PHONY: run clean
run:
	@$(IVERILOG) -g2012 -I$(RTL) -o tb_ld_equiv.vvp $(SRCS) && $(VVP) tb_ld_equiv.vvp | grep -v '^VCD'
clean:
	rm -f tb_ld_equiv.vvp
