`timescale 1ns/1ps

// Behavioural AXI4 read-only slave used to stand in for DDR in simulation.
// Byte addressed, INCR bursts, one ID.
//
// The master now keeps several bursts in flight, so the model queues up to
// AR_DEPTH accepted ARs and answers them in order (the same-ID ordering rule
// the reader relies on).  The timing knobs make it possible to test against
// something other than an always-ready, every-cycle DDR:
//
//   READ_DELAY     cycles from an AR being accepted to its first beat being
//                  offered (DDR / interconnect latency); a burst queued behind
//                  another therefore follows it back to back once its own
//                  latency has elapsed, as a pipelined memory controller does
//   AR_DELAY       cycles ARREADY stays low after each accepted AR
//   R_BUBBLE       fixed idle cycles inserted between consecutive beats
//   RANDOM_BUBBLE  percent chance (0..100) of an extra idle cycle before any
//                  beat, from $random seeded with SEED
//
// RDATA/RLAST are held while RVALID waits for RREADY, as AXI requires.
module axi4_ram_model #(
    parameter integer ADDR_WIDTH = 32,
    parameter integer DATA_WIDTH = 64,
    parameter integer ID_WIDTH = 1,
    parameter integer BYTES = 1 << 20,
    parameter [ADDR_WIDTH-1:0] BASE = 0,
    parameter integer READ_DELAY = 3,
    parameter integer AR_DEPTH = 4,
    parameter integer AR_DELAY = 0,
    parameter integer R_BUBBLE = 0,
    parameter integer RANDOM_BUBBLE = 0,
    parameter integer SEED = 1
) (
    input clk,
    input rst,
    input [ID_WIDTH-1:0] arid,
    input [ADDR_WIDTH-1:0] araddr,
    input [7:0] arlen,
    input [2:0] arsize,
    input [1:0] arburst,
    input arvalid,
    output arready,
    output reg [ID_WIDTH-1:0] rid,
    output reg [DATA_WIDTH-1:0] rdata,
    output reg [1:0] rresp,
    output reg rlast,
    output reg rvalid,
    input rready
);
    localparam integer BUS_BYTES = DATA_WIDTH / 8;

    reg [7:0] memory [0:BYTES-1];

    // AR queue
    reg [ADDR_WIDTH-1:0] q_addr [0:AR_DEPTH-1];
    reg [7:0] q_len [0:AR_DEPTH-1];
    reg [ID_WIDTH-1:0] q_id [0:AR_DEPTH-1];
    integer q_time [0:AR_DEPTH-1];
    integer q_head, q_count, now;
    integer ar_hold;

    reg [ADDR_WIDTH-1:0] beat_address;
    reg [8:0] beats_left;
    integer delay;
    reg active;
    integer lane;
    integer seed = SEED;
    integer accepted_total = 0, max_queued = 0;

    assign arready = !rst && (q_count < AR_DEPTH) && (ar_hold == 0);

    function integer bubble_cycles;
        input integer dummy;
        integer r;
        begin
            bubble_cycles = R_BUBBLE;
            if (RANDOM_BUBBLE > 0) begin
                r = $random(seed);
                if (r < 0) r = -r;
                if ((r % 100) < RANDOM_BUBBLE) bubble_cycles = bubble_cycles + 1;
            end
        end
    endfunction

    integer k;
    always @(posedge clk) begin
        if (rst) begin
            rvalid <= 1'b0; rlast <= 1'b0; rresp <= 2'b00;
            rid <= {ID_WIDTH{1'b0}};
            active <= 1'b0; beats_left <= 9'd0; delay = 0;
            beat_address <= {ADDR_WIDTH{1'b0}};
            q_head = 0; q_count = 0; ar_hold = 0; now = 0;
        end else begin
            now = now + 1;
            if (ar_hold > 0) ar_hold = ar_hold - 1;

            if (rvalid && rready) begin
                rvalid <= 1'b0;
                rlast <= 1'b0;
            end

            // accept an AR into the queue
            if (arvalid && arready) begin
                q_addr[(q_head + q_count) % AR_DEPTH] = araddr;
                q_len[(q_head + q_count) % AR_DEPTH] = arlen;
                q_id[(q_head + q_count) % AR_DEPTH] = arid;
                q_time[(q_head + q_count) % AR_DEPTH] = now;
                q_count = q_count + 1;
                accepted_total = accepted_total + 1;
                if (q_count > max_queued) max_queued = q_count;
                ar_hold = AR_DELAY;
                if (arburst != 2'b01)
                    $display("axi4_ram_model: unsupported burst type %b", arburst);
                if (({1'b0, araddr[11:0]} + (({4'd0, arlen} + 13'd1) * BUS_BYTES)) > 13'd4096) begin
                    $display("axi4_ram_model: burst at 0x%08x len %0d crosses a 4 KB page",
                             araddr, arlen);
                    $fatal(1);
                end
            end

            // start the burst at the head of the queue
            if (!active && q_count > 0) begin
                active <= 1'b1;
                rid <= q_id[q_head];
                beat_address <= q_addr[q_head] & ~(BUS_BYTES - 1);
                beats_left <= {1'b0, q_len[q_head]} + 9'd1;
                // latency counts from acceptance, not from now
                delay = q_time[q_head] + READ_DELAY - now;
                if (delay < 0) delay = 0;
                delay = delay + bubble_cycles(0);
                q_head = (q_head + 1) % AR_DEPTH;
                q_count = q_count - 1;
            end else if (active) begin
                if (delay != 0) begin
                    delay = delay - 1;
                end else if (!rvalid || rready) begin
                    for (lane = 0; lane < BUS_BYTES; lane = lane + 1)
                        rdata[lane*8 +: 8] <= memory[(beat_address - BASE) + lane];
                    rvalid <= 1'b1;
                    rresp <= 2'b00;
                    rlast <= (beats_left == 9'd1);
                    beat_address <= beat_address + BUS_BYTES;
                    beats_left <= beats_left - 9'd1;
                    if (beats_left == 9'd1)
                        active <= 1'b0;
                    else
                        delay = bubble_cycles(0);
                end
            end
        end
    end
endmodule
