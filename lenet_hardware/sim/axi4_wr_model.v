`timescale 1ns/1ps

// Behavioural AXI4 write-only slave standing in for DDR in simulation: one burst at a time, INCR, byte strobes,
// OKAY responses after WB_DELAY cycles.  Holds its own byte array (the testbench reads the results from it).
module axi4_wr_model #(
    parameter integer BYTES    = 1 << 20,
    parameter [31:0]  BASE     = 0,
    parameter integer WB_DELAY = 4
) (
    input             clk,
    input             rst,
    input      [31:0] awaddr,
    input      [7:0]  awlen,
    input             awvalid,
    output            awready,
    input      [63:0] wdata,
    input      [7:0]  wstrb,
    input             wlast,
    input             wvalid,
    output            wready,
    output reg [1:0]  bresp,
    output reg        bvalid,
    input             bready
);
    reg [7:0] memory [0:BYTES-1];
    reg        busy, in_w;
    reg [31:0] addr;
    reg [8:0]  left;
    integer    wait_b, i;
    assign awready = !rst && !busy;
    assign wready  = !rst && in_w;
    always @(posedge clk) begin
        if (rst) begin busy <= 1'b0; in_w <= 1'b0; bvalid <= 1'b0; bresp <= 2'b00; wait_b = -1; end
        else begin
            if (awvalid && awready) begin busy <= 1'b1; in_w <= 1'b1; addr <= awaddr - BASE; left <= awlen + 9'd1; end
            if (wvalid && wready) begin
                for (i = 0; i < 8; i = i + 1) if (wstrb[i]) memory[addr + i] = wdata[8*i +: 8];
                addr <= addr + 8; left <= left - 9'd1;
                if (left == 9'd1) begin
                    in_w <= 1'b0; wait_b = WB_DELAY;
                    if (!wlast) $display("axi4_wr_model: WLAST missing on the last beat");
                end else if (wlast) $display("axi4_wr_model: early WLAST");
            end
            if (wait_b > 0) wait_b = wait_b - 1;
            else if (wait_b == 0) begin bvalid <= 1'b1; bresp <= 2'b00; wait_b = -1; end
            if (bvalid && bready) begin bvalid <= 1'b0; busy <= 1'b0; end
        end
    end
endmodule
