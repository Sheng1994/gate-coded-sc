// End to end: descriptors and images over AXI4-Lite, the packet stream in a
// behavioural DDR on AXI4, FIX_N images through all layers.  Every activation
// word the engine writes is compared with the golden layer outputs (first
// FIX_NLAY images), then the OUT counts and predictions.  PASS/FAIL last.
`timescale 1ns/1ps
`include "fixture.vh"
`include "cpsnn_vgg_regs.vh"
module tb_vgg_top;
    localparam N = `FIX_N, NLAY = `FIX_NLAY, B = `FIX_BATCH, NL = `FIX_N_LAYERS;
    localparam [31:0] DDR_BASE = 32'h3000_0000;
    integer LAYER_WORDS [0:15];
    integer LAYER_OFFS  [0:15];
    initial begin
        LAYER_WORDS = `FIX_LAYER_WORDS; LAYER_OFFS = `FIX_LAYER_OFFS;
    end
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;

    reg  [15:0] awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, arvalid = 0;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;
    wire [31:0] araddr_m;
    wire [7:0]  arlen; wire [2:0] arsize; wire [1:0] arburst; wire [3:0] arcache; wire [2:0] arprot;
    wire        arvalid_m, arready_m, rlast_m, rvalid_m, rready_m;
    wire [63:0] rdata_m; wire [1:0] rresp_m;
    // the second read master (packet half 1), on its own DDR model holding the same bytes
    wire [31:0] araddr_1;
    wire [7:0]  arlen_1; wire [2:0] arsize_1; wire [1:0] arburst_1; wire [3:0] arcache_1; wire [2:0] arprot_1;
    wire        arvalid_1, arready_1, rlast_1, rvalid_1, rready_1;
    wire [63:0] rdata_1; wire [1:0] rresp_1;
`ifndef FIX_ENGINE
`define FIX_ENGINE 0
`endif
`ifdef SAIF
    // switching activity of the accelerator for Vivado report_power (verilator --trace-saif -DSAIF=\"file.saif\")
    initial begin $dumpfile(`SAIF); $dumpvars(0, dut); end
`endif
    cpsnn_vgg_axil_top #(.BATCH(B), .ENGINE(`FIX_ENGINE)) dut (
        .s_axi_aclk(clk), .s_axi_aresetn(rstn),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hf), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(1'b1),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(1'b1),
        .m_axi_araddr(araddr_m), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst),
        .m_axi_arcache(arcache), .m_axi_arprot(arprot), .m_axi_arvalid(arvalid_m), .m_axi_arready(arready_m),
        .m_axi_rdata(rdata_m), .m_axi_rresp(rresp_m), .m_axi_rlast(rlast_m), .m_axi_rvalid(rvalid_m), .m_axi_rready(rready_m),
        .m1_axi_araddr(araddr_1), .m1_axi_arlen(arlen_1), .m1_axi_arsize(arsize_1), .m1_axi_arburst(arburst_1),
        .m1_axi_arcache(arcache_1), .m1_axi_arprot(arprot_1), .m1_axi_arvalid(arvalid_1), .m1_axi_arready(arready_1),
        .m1_axi_rdata(rdata_1), .m1_axi_rresp(rresp_1), .m1_axi_rlast(rlast_1), .m1_axi_rvalid(rvalid_1), .m1_axi_rready(rready_1),
        .irq(irq));
    // 16 MB: the converted VGG16 (fc1/fc2 as 3x3 on 1x1) has a 10.44 MB packet stream; with 8 MB the preload
    // loop wrapped and overwrote layer 0's packets
    axi4_ram_model #(.BYTES(1 << 24), .BASE(DDR_BASE), .READ_DELAY(`ifdef DDR_DELAY `DDR_DELAY `else 8 `endif),
                     .RANDOM_BUBBLE(`ifdef DDR_BUBBLE `DDR_BUBBLE `else 0 `endif)) u_ddr (
        .clk(clk), .rst(!rstn), .arid(1'b0), .araddr(araddr_m), .arlen(arlen), .arsize(arsize), .arburst(arburst),
        .arvalid(arvalid_m), .arready(arready_m), .rid(), .rdata(rdata_m), .rresp(rresp_m), .rlast(rlast_m),
        .rvalid(rvalid_m), .rready(rready_m));
    axi4_ram_model #(.BYTES(1 << 24), .BASE(DDR_BASE), .READ_DELAY(`ifdef DDR_DELAY `DDR_DELAY `else 8 `endif),
                     .RANDOM_BUBBLE(`ifdef DDR_BUBBLE `DDR_BUBBLE `else 0 `endif)) u_ddr1 (
        .clk(clk), .rst(!rstn), .arid(1'b0), .araddr(araddr_1), .arlen(arlen_1), .arsize(arsize_1), .arburst(arburst_1),
        .arvalid(arvalid_1), .arready(arready_1), .rid(), .rdata(rdata_1), .rresp(rresp_1), .rlast(rlast_1),
        .rvalid(rvalid_1), .rready(rready_1));

    integer errors = 0;
    task axi_write(input [15:0] a, input [31:0] d);
        begin
            @(posedge clk); awaddr <= a; wdata <= d; awvalid <= 1; wvalid <= 1;
            @(posedge clk); while (!(awready && wready)) @(posedge clk);
            awvalid <= 0; wvalid <= 0;
            while (!bvalid) @(posedge clk);
            if (bresp != 0) begin $display("FAIL write %h -> SLVERR", a); errors = errors + 1; end
            @(posedge clk);
        end
    endtask
    task axi_read(input [15:0] a, output [31:0] d);
        begin
            @(posedge clk); araddr <= a; arvalid <= 1;
            @(posedge clk); while (!arready) @(posedge clk);
            arvalid <= 0;
            while (!rvalid) @(posedge clk);
            d = rdata;
            @(posedge clk);
        end
    endtask

    // ---- fixture ---------------------------------------------------------------------
    reg [63:0] pk [0:`FIX_PKT_WORDS-1];
    reg [31:0] desc [0:NL*8-1];
    reg [31:0] img [0:N*1024-1];
    reg [3:0]  g_pred [0:N-1];
    reg [31:0] g_out [0:N*10-1];
    reg [79:0] g_lay [0:NLAY*`FIX_LAYER_TOTAL-1];
    integer i, j;
    initial begin
        $readmemh({`FIX_DIR, "/packets.hex"}, pk);
        $readmemh({`FIX_DIR, "/desc.hex"}, desc);
        $readmemh({`FIX_DIR, "/images.hex"}, img);
        $readmemh({`FIX_DIR, "/golden_pred.hex"}, g_pred);
        $readmemh({`FIX_DIR, "/golden_out.hex"}, g_out);
        $readmemh({`FIX_DIR, "/golden_layers.hex"}, g_lay);
        for (i = 0; i < `FIX_PKT_WORDS; i = i + 1)
            for (j = 0; j < 8; j = j + 1) begin
                u_ddr.memory[8*i + j] = pk[i][8*j +: 8];
                u_ddr1.memory[8*i + j] = pk[i][8*j +: 8];
            end
    end

    // ---- monitor: every engine write against the golden layer output ----------------------
    integer n_wr = 0, e_wr = 0, layer_wr = 0, batch_no = 0;
    integer bad_tab [0:15][0:63];
    integer li, ii;
    initial for (li = 0; li < 16; li = li + 1) for (ii = 0; ii < 64; ii = ii + 1) bad_tab[li][ii] = 0;
    reg [31:0] out_base, out_stride;
    always @(posedge clk) if (dut.u_core.act_we) begin
        n_wr = n_wr + 1;
        layer_wr = dut.u_core.layer;
        out_base = desc[layer_wr*8 + 4]; out_stride = desc[layer_wr*8 + 5];
        check_write(dut.u_core.act_waddr, dut.u_core.act_wdata);
    end
    task check_write(input [31:0] addr, input [79:0] data);
        integer b, off, im;
        begin
            b = (addr - out_base) / out_stride; off = (addr - out_base) % out_stride;
            im = batch_no * B + b;
            if (im < NLAY) begin
                if (off >= LAYER_WORDS[layer_wr]) begin e_wr = e_wr + 1; bad_tab[layer_wr][im] = bad_tab[layer_wr][im] + 1; if (e_wr <= 5) $display("  layer %0d img %0d: write outside region (off %0d)", layer_wr, im, off); end
                else if (data !== g_lay[NLAY*LAYER_OFFS[layer_wr] + im*LAYER_WORDS[layer_wr] + off]) begin
                    e_wr = e_wr + 1; bad_tab[layer_wr][im] = bad_tab[layer_wr][im] + 1;
                    if (e_wr <= 8 || (im == 0 && bad_tab[layer_wr][0] <= 3)) $display("  layer %0d img %0d word %0d: got %020x want %020x", layer_wr, im, off, data,
                                            g_lay[NLAY*LAYER_OFFS[layer_wr] + im*LAYER_WORDS[layer_wr] + off]);
                end
            end
        end
    endtask
    always @(posedge clk) if (dut.u_core.bstate == 2 && dut.u_core.eng_done && dut.u_core.layer == NL - 1) batch_no = batch_no + 1;

    // ---- results ------------------------------------------------------------------------------
    integer got = 0, e_out = 0, e_pred = 0;
    reg [31:0] rd, rd2;
    task drain_results;
        integer k;
        begin
            axi_read(`VGG_REG_RESULT_PRED, rd);
            while (rd[8]) begin
                for (k = 0; k < 10; k = k + 1) begin
                    axi_read(`VGG_REG_RESULT_CNT + 4*k, rd2);
                    if (rd2 !== g_out[got*10 + k]) begin
                        e_out = e_out + 1;
                        if (e_out <= 5) $display("  OUT mismatch img %0d j %0d: got %0d want %0d", got, k, rd2, g_out[got*10+k]);
                    end
                end
                if (rd[3:0] !== g_pred[got]) begin e_pred = e_pred + 1; $display("  pred mismatch img %0d: got %0d want %0d", got, rd[3:0], g_pred[got]); end
                got = got + 1;
                axi_write(`VGG_REG_CONTROL, 32'd1);
                axi_read(`VGG_REG_RESULT_PRED, rd);
            end
        end
    endtask

    integer w, t0, t1, guard, nb;
    initial begin
        repeat (5) @(posedge clk);
        rstn = 1;
        repeat (5) @(posedge clk);
        axi_read(`VGG_REG_CAPABILITY, rd);
        if (rd[31:4] !== `VGG_CAPABILITY_MAGIC) begin $display("FAIL capability %h", rd); $finish; end
        for (i = 0; i < NL*8; i = i + 1) axi_write(`VGG_DESC + 4*i, desc[i]);
        axi_write(`VGG_REG_N_LAYERS, NL);
        axi_write(`VGG_REG_GATE_BASE, DDR_BASE);
        axi_write(`VGG_REG_ENABLE, 32'd1);
        axi_write(`VGG_REG_CONTROL, 32'd2);
        t0 = $time;
        for (nb = 0; nb < N / B; nb = nb + 1) begin
            axi_read(`VGG_REG_STATUS, rd);
            while (rd[2 + rd[4]]) begin drain_results; axi_read(`VGG_REG_STATUS, rd); end
            for (w = 0; w < B*1024; w = w + 1) axi_write(`VGG_IMG + 4*w, img[nb*B*1024 + w]);
            axi_write(`VGG_REG_IMG_COMMIT, 32'd1);
            drain_results;
        end
        guard = 0;
        while (got < N && guard < 2000000) begin drain_results; guard = guard + 1; end
        t1 = $time;
        axi_read(`VGG_REG_CYCLES, rd);
        axi_read(`VGG_REG_WAIT_CYCLES, rd2);
        $display("images %0d/%0d  batch cycles %0d (%0d per image)  packet wait %0d cycles  wall %0d cycles",
                 got, N, rd, rd / N, rd2, (t1 - t0) / 10);
        axi_read(`VGG_REG_FETCH_BEATS, rd); axi_read(`VGG_REG_AXI_ERROR, rd2);
        $display("ddr beats %0d (%0d MB)  axi error %0d", rd, rd * 8 / 1000000, rd2[0]);
        for (li = 0; li < NL - 1; li = li + 1) begin
            $write("  layer %2d bad words per image:", li);
            for (ii = 0; ii < NLAY; ii = ii + 1) $write(" %0d", bad_tab[li][ii]);
            $write("\n");
        end
        $display("checked: layer words %0d (%0d bad)  OUT counts %0d (%0d bad)  pred %0d bad", n_wr, e_wr, got*10, e_out, e_pred);
        errors = errors + e_wr + e_out + e_pred + (got != N) + rd2[0];
        if (errors == 0) $display("PASS tb_vgg_top N=%0d", N);
        else $display("FAIL tb_vgg_top N=%0d errors=%0d", N, errors);
        $finish;
    end
endmodule
