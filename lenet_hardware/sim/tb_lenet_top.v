// End to end: load the model over AXI4-Lite, stream FIX_N images through the
// pipeline, and check every level that crosses an engine boundary against the
// goldens (pool1 after C1, pool2 after C3, C5 and F6 levels, OUT counts and the
// prediction).  PASS/FAIL on the last line.
`timescale 1ns/1ps
`include "fixture.vh"
`include "cpsnn_lenet_regs.vh"
module tb_lenet_top;
    localparam N = `FIX_N;
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;

    reg  [16:0] awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;
    // DDR for the batch DMA: images in a read model, results in a write model (16 MB each)
    localparam [31:0] DDR_BASE = 32'h3000_0000;
    localparam integer IMG_OFF = 0, RES_OFF = 32'h00e0_0000;
    wire [31:0] araddr_m, awaddr_m;
    wire [7:0]  arlen_m, awlen_m, wstrb_m;
    wire [2:0]  arsize_m, awsize_m, arprot_m, awprot_m;
    wire [1:0]  arburst_m, awburst_m, rresp_m, bresp_m;
    wire [3:0]  arcache_m, awcache_m;
    wire        arvalid_m, arready_m, rlast_m, rvalid_m, rready_m;
    wire        awvalid_m, awready_m, wlast_m, wvalid_m, wready_m, bvalid_m, bready_m;
    wire [63:0] rdata_m, wdata_m;
    cpsnn_lenet_axil_top dut (
        .s_axi_aclk(clk), .s_axi_aresetn(rstn),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hf), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .m_axi_araddr(araddr_m), .m_axi_arlen(arlen_m), .m_axi_arsize(arsize_m), .m_axi_arburst(arburst_m),
        .m_axi_arcache(arcache_m), .m_axi_arprot(arprot_m), .m_axi_arvalid(arvalid_m), .m_axi_arready(arready_m),
        .m_axi_rdata(rdata_m), .m_axi_rresp(rresp_m), .m_axi_rlast(rlast_m), .m_axi_rvalid(rvalid_m), .m_axi_rready(rready_m),
        .m_axi_awaddr(awaddr_m), .m_axi_awlen(awlen_m), .m_axi_awsize(awsize_m), .m_axi_awburst(awburst_m),
        .m_axi_awcache(awcache_m), .m_axi_awprot(awprot_m), .m_axi_awvalid(awvalid_m), .m_axi_awready(awready_m),
        .m_axi_wdata(wdata_m), .m_axi_wstrb(wstrb_m), .m_axi_wlast(wlast_m), .m_axi_wvalid(wvalid_m), .m_axi_wready(wready_m),
        .m_axi_bresp(bresp_m), .m_axi_bvalid(bvalid_m), .m_axi_bready(bready_m), .irq(irq));
    // -DDDR_DELAY=<clocks> -DDDR_BUBBLE=<percent>: a slower, irregular DDR for the batch DMA
    axi4_ram_model #(.BYTES(1 << 24), .BASE(DDR_BASE), .READ_DELAY(`ifdef DDR_DELAY `DDR_DELAY `else 8 `endif),
                     .RANDOM_BUBBLE(`ifdef DDR_BUBBLE `DDR_BUBBLE `else 0 `endif)) u_ddr (
        .clk(clk), .rst(!rstn), .arid(1'b0), .araddr(araddr_m), .arlen(arlen_m), .arsize(arsize_m), .arburst(arburst_m),
        .arvalid(arvalid_m), .arready(arready_m), .rid(), .rdata(rdata_m), .rresp(rresp_m), .rlast(rlast_m),
        .rvalid(rvalid_m), .rready(rready_m));
    axi4_wr_model #(.BYTES(1 << 24), .BASE(DDR_BASE)) u_ddrw (
        .clk(clk), .rst(!rstn), .awaddr(awaddr_m), .awlen(awlen_m), .awvalid(awvalid_m), .awready(awready_m),
        .wdata(wdata_m), .wstrb(wstrb_m), .wlast(wlast_m), .wvalid(wvalid_m), .wready(wready_m),
        .bresp(bresp_m), .bvalid(bvalid_m), .bready(bready_m));
    function [15:0] res16(input integer off);
        res16 = {u_ddrw.memory[RES_OFF + off + 1], u_ddrw.memory[RES_OFF + off]};
    endfunction

    integer errors = 0;
    task axi_write(input [16:0] a, input [31:0] d);
        begin
            @(posedge clk); awaddr <= a; wdata <= d; awvalid <= 1; wvalid <= 1;
            @(posedge clk); while (!(awready && wready)) @(posedge clk);
            awvalid <= 0; wvalid <= 0;
            while (!bvalid) @(posedge clk);
            if (bresp != 0) begin $display("FAIL write %h -> SLVERR", a); errors = errors + 1; end
            @(posedge clk);
        end
    endtask
    task axi_read(input [16:0] a, output [31:0] d);
        begin
            @(posedge clk); araddr <= a; arvalid <= 1;
            @(posedge clk); while (!arready) @(posedge clk);
            arvalid <= 0;
            while (!rvalid) @(posedge clk);
            d = rdata;
            @(posedge clk);
        end
    endtask

    // ---- fixture -----------------------------------------------------------------
    reg [31:0] c1g [0:31];
    reg [31:0] c1t [0:95];
    reg [31:0] c3g [0:511];
    reg [31:0] c3t [0:255];
    reg [31:0] fct [0:4607];
    reg [31:0] fcg [0:12799];
    reg [31:0] img [0:N*196-1];
    reg [7:0]  g_pool1 [0:N*1176-1];
    reg [7:0]  g_pool2 [0:N*400-1];
    reg [7:0]  g_c5 [0:N*120-1];
    reg [7:0]  g_f6 [0:N*84-1];
    reg [15:0] g_out [0:N*10-1];
    reg [3:0]  g_pred [0:N-1];
    reg [7:0]  g_m0 [0:N*784-1];
    reg [15:0] g_c1c [0:N*4704-1];
    initial begin
        $readmemh({`FIX_DIR, "/c1_gates.hex"}, c1g);
        $readmemh({`FIX_DIR, "/c1_thr.hex"}, c1t);
        $readmemh({`FIX_DIR, "/c3_gates.hex"}, c3g);
        $readmemh({`FIX_DIR, "/c3_thr.hex"}, c3t);
        $readmemh({`FIX_DIR, "/fc_thr.hex"}, fct);
        $readmemh({`FIX_DIR, "/fc_gates.hex"}, fcg);
        $readmemh({`FIX_DIR, "/images.hex"}, img);
        $readmemh({`FIX_DIR, "/golden_pool1.hex"}, g_pool1);
        $readmemh({`FIX_DIR, "/golden_pool2.hex"}, g_pool2);
        $readmemh({`FIX_DIR, "/golden_c5.hex"}, g_c5);
        $readmemh({`FIX_DIR, "/golden_f6.hex"}, g_f6);
        $readmemh({`FIX_DIR, "/golden_out.hex"}, g_out);
        $readmemh({`FIX_DIR, "/golden_pred.hex"}, g_pred);
        $readmemh({`FIX_DIR, "/golden_m0.hex"}, g_m0);
        $readmemh({`FIX_DIR, "/golden_c1count.hex"}, g_c1c);
    end

    // ---- monitors on the engine boundaries -------------------------------------------
    integer c1_img = 0, c3_img = 0, fc_img = 0;
    integer e_c1c = 0, pp, cc;
    // C1 tiles are 4x6 blocks: position pp = py*6 + px of block (prev_by, prev_bx); columns past 27 do not exist
    always @(posedge clk) if (dut.u_core.u_c1.thr_start) begin
        for (pp = 0; pp < 24; pp = pp + 1) for (cc = 0; cc < 6; cc = cc + 1)
            if (6*dut.u_core.u_c1.prev_bx + pp%6 < 28 &&
                dut.u_core.u_c1.tile_count[pp*6+cc] !== g_c1c[c1_img*4704 + cc*784 + (4*dut.u_core.u_c1.prev_by + pp/6)*28 + 6*dut.u_core.u_c1.prev_bx + pp%6]) begin
                e_c1c = e_c1c + 1;
                if (e_c1c <= 8) $display("  C1 count mismatch img %0d ch %0d (%0d,%0d): got %0d want %0d", c1_img, cc,
                    4*dut.u_core.u_c1.prev_by + pp/6, 6*dut.u_core.u_c1.prev_bx + pp%6, dut.u_core.u_c1.tile_count[pp*6+cc],
                    g_c1c[c1_img*4704 + cc*784 + (4*dut.u_core.u_c1.prev_by + pp/6)*28 + 6*dut.u_core.u_c1.prev_bx + pp%6]);
            end
    end
    integer n_pool1 = 0, n_pool2 = 0, n_c5 = 0, n_f6 = 0;
    integer fk, fidx, pk;
    reg [4:0] flv, plv;
    integer e_pool1 = 0, e_pool2 = 0, e_c5 = 0, e_f6 = 0;
    always @(posedge clk) begin
        if (dut.u_core.u_c1.out_we)                      // three levels: columns 3*colt .. 3*colt + 2 (14 does not exist)
            for (pk = 0; pk < 3; pk = pk + 1)
                if (3*dut.u_core.u_c1.out_colt + pk < 14) begin
                    n_pool1 = n_pool1 + 1;
                    plv = (pk == 0) ? dut.u_core.u_c1.out_level0 : (pk == 1) ? dut.u_core.u_c1.out_level1 : dut.u_core.u_c1.out_level2;
                    if (plv !== g_pool1[c1_img*1176 + dut.u_core.u_c1.out_ch*196 + dut.u_core.u_c1.out_row*14 + 3*dut.u_core.u_c1.out_colt + pk]) begin
                        e_pool1 = e_pool1 + 1;
                        if (e_pool1 <= 5) $display("  pool1 mismatch img %0d ch %0d row %0d col %0d: got %0d want %0d", c1_img,
                            dut.u_core.u_c1.out_ch, dut.u_core.u_c1.out_row, 3*dut.u_core.u_c1.out_colt + pk, plv,
                            g_pool1[c1_img*1176 + dut.u_core.u_c1.out_ch*196 + dut.u_core.u_c1.out_row*14 + 3*dut.u_core.u_c1.out_colt + pk]);
                    end
                end
        if (dut.u_core.u_c1.out_commit) c1_img = c1_img + 1;
        if (dut.u_core.u_c3.out_we) begin
            n_pool2 = n_pool2 + 1;
            if (dut.u_core.u_c3.out_level !== g_pool2[c3_img*400 + dut.u_core.u_c3.out_idx]) begin
                e_pool2 = e_pool2 + 1;
                if (e_pool2 <= 5) $display("  pool2 mismatch img %0d idx %0d: got %0d want %0d", c3_img,
                    dut.u_core.u_c3.out_idx, dut.u_core.u_c3.out_level, g_pool2[c3_img*400 + dut.u_core.u_c3.out_idx]);
            end
        end
        if (dut.u_core.u_c3.out_commit) c3_img = c3_img + 1;
        if (dut.u_core.u_fc.dst_we)                       // a word of 8 levels: 8*widx .. 8*widx + 7
            for (fk = 0; fk < 8; fk = fk + 1) begin
                fidx = 8*dut.u_core.u_fc.dst_widx + fk;
                flv = dut.u_core.u_fc.dst_word[5*fk +: 5];
                if (!dut.u_core.u_fc.dst_sel && fidx < 120) begin
                    n_c5 = n_c5 + 1;
                    if (flv !== g_c5[fc_img*120 + fidx]) begin
                        e_c5 = e_c5 + 1;
                        if (e_c5 <= 5) $display("  C5 mismatch img %0d idx %0d: got %0d want %0d", fc_img,
                            fidx, flv, g_c5[fc_img*120 + fidx]);
                    end
                end
                if (dut.u_core.u_fc.dst_sel && fidx < 84) begin
                    n_f6 = n_f6 + 1;
                    if (flv !== g_f6[fc_img*84 + fidx]) begin
                        e_f6 = e_f6 + 1;
                        if (e_f6 <= 5) $display("  F6 mismatch img %0d idx %0d: got %0d want %0d", fc_img,
                            fidx, flv, g_f6[fc_img*84 + fidx]);
                    end
                end
            end
        if (dut.u_core.u_fc.in_release) fc_img = fc_img + 1;
    end

    // ---- results ------------------------------------------------------------------------
    integer got = 0, e_out = 0, e_pred = 0, correct = 0;
    reg [31:0] rd, rd2;
    integer k;
    task drain_results;
        begin
            axi_read(`CPSNN_REG_RESULT_PRED, rd);
            while (rd[8]) begin
                for (k = 0; k < 10; k = k + 1) begin
                    axi_read(`CPSNN_REG_RESULT_CNT + 4*k, rd2);
                    if (rd2[15:0] !== g_out[got*10 + k]) begin
                        e_out = e_out + 1;
                        if (e_out <= 5) $display("  OUT mismatch img %0d j %0d: got %0d want %0d", got, k, rd2[15:0], g_out[got*10+k]);
                    end
                end
                if (rd[3:0] !== g_pred[got]) begin e_pred = e_pred + 1; $display("  pred mismatch img %0d: got %0d want %0d", got, rd[3:0], g_pred[got]); end
                if (rd[3:0] == g_pred[got]) correct = correct + 1;
                got = got + 1;
                axi_write(`CPSNN_REG_CONTROL, 32'd1);
                axi_read(`CPSNN_REG_RESULT_PRED, rd);
            end
        end
    endtask

    // lane memories are generate arrays, so each needs a case on the lane
    task hier_c1t(input integer idx, input [31:0] d);
        begin case (idx / 16)
            0: dut.u_core.u_c1.u_thr.lane[0].mem[idx % 16] = {d[15], d[8:0]};
            1: dut.u_core.u_c1.u_thr.lane[1].mem[idx % 16] = {d[15], d[8:0]};
            2: dut.u_core.u_c1.u_thr.lane[2].mem[idx % 16] = {d[15], d[8:0]};
            3: dut.u_core.u_c1.u_thr.lane[3].mem[idx % 16] = {d[15], d[8:0]};
            4: dut.u_core.u_c1.u_thr.lane[4].mem[idx % 16] = {d[15], d[8:0]};
            5: dut.u_core.u_c1.u_thr.lane[5].mem[idx % 16] = {d[15], d[8:0]};
        endcase end
    endtask
`define LANE16(inst, sel, addr, val) \
        case (sel) \
            0: inst.lane[0].mem[addr] = val;   1: inst.lane[1].mem[addr] = val; \
            2: inst.lane[2].mem[addr] = val;   3: inst.lane[3].mem[addr] = val; \
            4: inst.lane[4].mem[addr] = val;   5: inst.lane[5].mem[addr] = val; \
            6: inst.lane[6].mem[addr] = val;   7: inst.lane[7].mem[addr] = val; \
            8: inst.lane[8].mem[addr] = val;   9: inst.lane[9].mem[addr] = val; \
            10: inst.lane[10].mem[addr] = val; 11: inst.lane[11].mem[addr] = val; \
            12: inst.lane[12].mem[addr] = val; 13: inst.lane[13].mem[addr] = val; \
            14: inst.lane[14].mem[addr] = val; 15: inst.lane[15].mem[addr] = val; \
        endcase
    task hier_c3t(input integer idx, input [31:0] d);
        begin `LANE16(dut.u_core.u_c3.u_thr, idx / 16, idx % 16, {d[15], d[11:0]}) end
    endtask
`define LANE24(inst, sel, addr, val) \
        case (sel) \
            0: inst.lane[0].mem[addr] = val;   1: inst.lane[1].mem[addr] = val; \
            2: inst.lane[2].mem[addr] = val;   3: inst.lane[3].mem[addr] = val; \
            4: inst.lane[4].mem[addr] = val;   5: inst.lane[5].mem[addr] = val; \
            6: inst.lane[6].mem[addr] = val;   7: inst.lane[7].mem[addr] = val; \
            8: inst.lane[8].mem[addr] = val;   9: inst.lane[9].mem[addr] = val; \
            10: inst.lane[10].mem[addr] = val; 11: inst.lane[11].mem[addr] = val; \
            12: inst.lane[12].mem[addr] = val; 13: inst.lane[13].mem[addr] = val; \
            14: inst.lane[14].mem[addr] = val; 15: inst.lane[15].mem[addr] = val; \
            16: inst.lane[16].mem[addr] = val; 17: inst.lane[17].mem[addr] = val; \
            18: inst.lane[18].mem[addr] = val; 19: inst.lane[19].mem[addr] = val; \
            20: inst.lane[20].mem[addr] = val; 21: inst.lane[21].mem[addr] = val; \
            22: inst.lane[22].mem[addr] = val; 23: inst.lane[23].mem[addr] = val; \
            default: ; \
        endcase
    task hier_fct(input integer idx, input [31:0] d);      // idx = (blk*32 + r)*16 + k -> lane r, word blk*16 + k
        begin `LANE24(dut.u_core.u_fc.u_thr, (idx / 16) % 32, (idx / 512) * 16 + idx % 16, {d[15], d[13:0]}) end
    endtask
    task hier_fcg(input integer idx, input [31:0] d);      // idx = word*32 + w -> lane w, word
        begin `LANE24(dut.u_core.u_fc.u_gates, idx % 32, idx / 32, d) end
    endtask

    // image 0 sits in buffer 0: compare the quantised levels lane by lane
    integer ci, cr, cbad;
    task check_img0;
        begin
            cbad = 0;
            for (cr = 0; cr < 28; cr = cr + 1) for (ci = 0; ci < 28; ci = ci + 1)
                if (img_level(cr, ci) !== g_m0[cr*28 + ci]) begin
                    cbad = cbad + 1;
                    if (cbad <= 5) $display("  m0 mismatch (%0d,%0d): got %0d want %0d", cr, ci, img_level(cr, ci), g_m0[cr*28+ci]);
                end
            $display("image buffer check: %0d bad of 784", cbad);
            errors = errors + cbad;
        end
    endtask
    function [4:0] img_level(input integer r, input integer c);
        case (c)
            0: img_level = dut.u_core.imgbuf[0].u_img.lane[0].mem[r];   1: img_level = dut.u_core.imgbuf[0].u_img.lane[1].mem[r];
            2: img_level = dut.u_core.imgbuf[0].u_img.lane[2].mem[r];   3: img_level = dut.u_core.imgbuf[0].u_img.lane[3].mem[r];
            4: img_level = dut.u_core.imgbuf[0].u_img.lane[4].mem[r];   5: img_level = dut.u_core.imgbuf[0].u_img.lane[5].mem[r];
            6: img_level = dut.u_core.imgbuf[0].u_img.lane[6].mem[r];   7: img_level = dut.u_core.imgbuf[0].u_img.lane[7].mem[r];
            8: img_level = dut.u_core.imgbuf[0].u_img.lane[8].mem[r];   9: img_level = dut.u_core.imgbuf[0].u_img.lane[9].mem[r];
            10: img_level = dut.u_core.imgbuf[0].u_img.lane[10].mem[r]; 11: img_level = dut.u_core.imgbuf[0].u_img.lane[11].mem[r];
            12: img_level = dut.u_core.imgbuf[0].u_img.lane[12].mem[r]; 13: img_level = dut.u_core.imgbuf[0].u_img.lane[13].mem[r];
            14: img_level = dut.u_core.imgbuf[0].u_img.lane[14].mem[r]; 15: img_level = dut.u_core.imgbuf[0].u_img.lane[15].mem[r];
            16: img_level = dut.u_core.imgbuf[0].u_img.lane[16].mem[r]; 17: img_level = dut.u_core.imgbuf[0].u_img.lane[17].mem[r];
            18: img_level = dut.u_core.imgbuf[0].u_img.lane[18].mem[r]; 19: img_level = dut.u_core.imgbuf[0].u_img.lane[19].mem[r];
            20: img_level = dut.u_core.imgbuf[0].u_img.lane[20].mem[r]; 21: img_level = dut.u_core.imgbuf[0].u_img.lane[21].mem[r];
            22: img_level = dut.u_core.imgbuf[0].u_img.lane[22].mem[r]; 23: img_level = dut.u_core.imgbuf[0].u_img.lane[23].mem[r];
            24: img_level = dut.u_core.imgbuf[0].u_img.lane[24].mem[r]; 25: img_level = dut.u_core.imgbuf[0].u_img.lane[25].mem[r];
            26: img_level = dut.u_core.imgbuf[0].u_img.lane[26].mem[r]; default: img_level = dut.u_core.imgbuf[0].u_img.lane[27].mem[r];
        endcase
    endfunction

    // batch mode: image 0 lands in buffer 0; compare it with the golden levels the moment it is committed
    reg img0_checked = 1'b0;
    always @(posedge clk)
        if (!img0_checked && dut.u_core.q_commit && dut.u_core.img_wsel_r == 1'b0 && dut.u_core.dma_active) begin
            img0_checked = 1'b1;
            check_img0;
        end
    integer i, w, t0, t1, guard, kk, px, e_rec;
    reg [31:0] dcyc;
    initial begin
        repeat (5) @(posedge clk);
        rstn = 1;
        repeat (5) @(posedge clk);
        axi_read(`CPSNN_REG_CAPABILITY, rd);
        if (rd !== `CPSNN_CAPABILITY_MAGIC) begin $display("FAIL capability %h", rd); $finish; end
        if ($test$plusargs("hier_model")) begin
            // debugging shortcut: the same words placed straight into the memories
            for (i = 0; i < 32; i = i + 1)  axi_write(`CPSNN_C1_GATES + 4*i, c1g[i]);    // LUTRAM: through the port
            for (i = 0; i < 96; i = i + 1)  hier_c1t(i, c1t[i]);
            for (i = 0; i < 512; i = i + 1) axi_write(`CPSNN_C3_GATES + 4*i, c3g[i]);   // LUTRAM: through the port
            for (i = 0; i < 256; i = i + 1) hier_c3t(i, c3t[i]);
            for (i = 0; i < 4608; i = i + 1) hier_fct(i, fct[i]);
            for (i = 0; i < 12800; i = i + 1) hier_fcg(i, fcg[i]);
        end else begin
            for (i = 0; i < 32; i = i + 1)   axi_write(`CPSNN_C1_GATES + 4*i, c1g[i]);
            for (i = 0; i < 96; i = i + 1)   axi_write(`CPSNN_C1_THR + 4*i, c1t[i]);
            for (i = 0; i < 512; i = i + 1)  axi_write(`CPSNN_C3_GATES + 4*i, c3g[i]);
            for (i = 0; i < 256; i = i + 1)  axi_write(`CPSNN_C3_THR + 4*i, c3t[i]);
            for (i = 0; i < 4608; i = i + 1) axi_write(`CPSNN_FC_THR + 4*i, fct[i]);
            for (i = 0; i < 12800; i = i + 1) axi_write(`CPSNN_FC_GATES + 4*i, fcg[i]);
        end
        $display("model loaded at %0t", $time);
`ifdef SAIF
        // switching activity of the inference only (after the model load) for Vivado report_power
        $dumpfile(`SAIF); $dumpvars(0, dut);
`endif
        axi_write(`CPSNN_REG_CONTROL, 32'd2);          // clear counters
        e_rec = 0;
        if ($test$plusargs("hostpath")) begin
            // images and results through the register window, one image at a time
            t0 = $time;
            for (i = 0; i < N; i = i + 1) begin
                axi_read(`CPSNN_REG_STATUS, rd);
                while (rd[4 + rd[20]]) begin drain_results; axi_read(`CPSNN_REG_STATUS, rd); end
                for (w = 0; w < 196; w = w + 1) axi_write(`CPSNN_IMG + 4*w, img[i*196 + w]);
                if (i == 0) check_img0;
                axi_write(`CPSNN_REG_IMG_COMMIT, 32'd1);
                drain_results;
            end
            guard = 0;
            while (got < N && guard < 200000) begin drain_results; guard = guard + 1; end
            t1 = $time;
        end else begin
            // batch DMA: images as 28 rows of 32 bytes in DDR, results (16 x u16 per image) written back
            for (i = 0; i < N; i = i + 1)
                for (w = 0; w < 196; w = w + 1)
                    for (kk = 0; kk < 4; kk = kk + 1) begin
                        px = 4*w + kk;
                        u_ddr.memory[IMG_OFF + i*896 + (px / 28)*32 + px % 28] = img[i*196 + w][8*kk +: 8];
                    end
            axi_write(`CPSNN_REG_DMA_IMG, DDR_BASE + IMG_OFF);
            axi_write(`CPSNN_REG_DMA_RES, DDR_BASE + RES_OFF);
            t0 = $time;
            axi_write(`CPSNN_REG_DMA_START, N);
            rd = 0; guard = 0;
            // an image takes ~1,700 clocks at most; a poll is ~4 clocks, so this bound means the batch stalled
            while (rd[15:0] < N && guard < 2000 + N * 1000) begin axi_read(`CPSNN_REG_DMA_DONE, rd); guard = guard + 1; end
            t1 = $time;
            axi_read(`CPSNN_REG_DMA_STATUS, rd2);
            axi_read(`CPSNN_REG_DMA_CYCLES, dcyc);
            $display("batch: %0d results, status %h, %0d DMA cycles (%0d per image)", rd[15:0], rd2, dcyc, dcyc / N);
            if (rd2[2:0] != 3'b000) begin $display("  DMA still active or an AXI error: status %h", rd2); e_rec = e_rec + 1; end
            for (i = 0; i < N; i = i + 1) begin
                if (res16(i*32 + 30) !== 16'ha5a5 || {res16(i*32 + 26), res16(i*32 + 24)} !== i) begin
                    e_rec = e_rec + 1;
                    if (e_rec <= 5) $display("  result record %0d: bad marker %h / index %0d", i, res16(i*32 + 30),
                                             {res16(i*32 + 26), res16(i*32 + 24)});
                end
                for (k = 0; k < 10; k = k + 1)
                    if (res16(i*32 + 2 + 2*k) !== g_out[i*10 + k]) begin
                        e_out = e_out + 1;
                        if (e_out <= 5) $display("  OUT mismatch img %0d j %0d: got %0d want %0d", i, k, res16(i*32 + 2 + 2*k), g_out[i*10+k]);
                    end
                if (res16(i*32) !== {12'd0, g_pred[i]}) begin e_pred = e_pred + 1; $display("  pred mismatch img %0d: got %0d want %0d", i, res16(i*32), g_pred[i]); end
                else correct = correct + 1;
                got = got + 1;
            end
        end
        axi_read(`CPSNN_REG_CYCLES, rd);
        axi_read(`CPSNN_REG_IMAGES, rd2);
        $display("images %0d/%0d  busy cycles %0d (%0d per image)  wall %0d cycles  accuracy vs labels n/a; pred==golden %0d/%0d",
                 rd2, N, rd, rd / N, (t1 - t0) / 10, correct, N);
        $display("checked: pool1 %0d (%0d bad)  pool2 %0d (%0d bad)  C5 %0d (%0d bad)  F6 %0d (%0d bad)  OUT counts %0d (%0d bad)  pred %0d bad",
                 n_pool1, e_pool1, n_pool2, e_pool2, n_c5, e_c5, n_f6, e_f6, got*10, e_out, e_pred);
        errors = errors + e_pool1 + e_pool2 + e_c5 + e_f6 + e_out + e_pred + e_rec + (got != N) +
                 (n_pool1 != N*1176) + (n_pool2 != N*400) + (n_c5 != N*120) + (n_f6 != N*84);
        if (errors == 0) $display("PASS tb_lenet_top N=%0d", N);
        else $display("FAIL tb_lenet_top N=%0d errors=%0d", N, errors);
        $finish;
    end
endmodule
