// Activation store: WORDS x 80 bits (16 channels x 5-bit levels), one write
// port, one read port with a two-clock latency (block RAM plus its output
// register).  Built as banks of 8192 words so Vivado maps each bank to twenty
// RAMB36 in 8k x 4 mode (60 for 24,576 words) instead of the 80 it spends when
// the whole array is one 24,576-deep memory.
// raddr_next is the read address one clock before it is registered: the register is here, one copy per bank
// (dont_touch keeps them apart), because a single copy driving all 60 block RAMs was a 100 MHz critical path.
// rdata still arrives two clocks after the registered address.
module cpsnn_vgg_act_mem #(
    parameter WORDS  = 24576,
    parameter ADDR_W = 15
) (
    input  wire              clk,
    input  wire              we,
    input  wire [ADDR_W-1:0] waddr,
    input  wire [79:0]       wdata,
    input  wire [ADDR_W-1:0] raddr_next,
    output reg  [79:0]       rdata
);
    localparam BANK  = 8192;
    localparam NBANK = (WORDS + BANK - 1) / BANK;
    reg [79:0] q [0:NBANK-1];
    (* dont_touch = "true" *) reg [ADDR_W-1:0] raddr;              // the copy that selects the bank
    reg [ADDR_W-1:0] raddr_d;
    genvar b;
    generate
        for (b = 0; b < NBANK; b = b + 1) begin : bank
            (* ram_style = "block" *) reg [79:0] mem [0:BANK-1];
            (* dont_touch = "true" *) reg [12:0] ra;
            integer i;
            initial for (i = 0; i < BANK; i = i + 1) mem[i] = 80'd0;
            always @(posedge clk) begin
                if (we && waddr[ADDR_W-1:13] == b) mem[waddr[12:0]] <= wdata;
                ra <= raddr_next[12:0];
                q[b] <= mem[ra];
            end
        end
    endgenerate
    always @(posedge clk) begin
        raddr <= raddr_next;
        raddr_d <= raddr;
        rdata <= q[raddr_d[ADDR_W-1:13]];
    end
endmodule
