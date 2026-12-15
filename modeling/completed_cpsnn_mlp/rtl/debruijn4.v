// 4-bit de Bruijn sequence generator for the CPSNN MLP (L = 16 clocks per layer).
// Fibonacci LFSR x^4 + x + 1 (taps 4 and 1), plus a NOR term that inserts the all-zero state,
// so the period is exactly 16 and every state 0..15 appears once.  Must match ../model/network.json.
// From START = 1 the sequence is 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0.
module debruijn4 #(
    parameter [3:0] START = 4'd1
) (
    input  wire       clk,
    input  wire       rst,     // synchronous reset, loads START
    input  wire       en,
    output reg  [3:0] state,   // s(t): compared against each B2S level, X_i = (state < m_i)
    output wire       r_bit    // shared random-source bit R = (state < 8) = ~state[3]
);
    wire fb = state[3] ^ state[0] ^ ~(|state[2:0]);
    always @(posedge clk) begin
        if (rst)
            state <= START;
        else if (en)
            state <= {state[2:0], fb};
    end
    assign r_bit = ~state[3];
endmodule
