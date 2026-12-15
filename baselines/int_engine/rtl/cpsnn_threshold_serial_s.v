// Signed copy of cpsnn_threshold_serial (count and thresholds two's complement) for cpsnn_vgg_engine_int.
// Serial threshold neuron: latches a count on `start`, then takes 16 threshold
// beats and counts how many the count passes (c >= T, or c <= T when dir_down).
// Thresholds are not always ascending (C5 neuron 50 has dir = -1 and a
// descending list), so this is a plain count of passes, not a search.
// The 16th beat may coincide with the next `start`; the result then goes to
// level_out while the new count is latched.
module cpsnn_threshold_serial_s #(
    parameter W = 14
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         start,
    input  wire signed [W-1:0] count,
    input  wire         beat,        // one threshold per beat, 16 beats
    input  wire signed [W-1:0] thr,
    input  wire         dir_down,
    output reg  [4:0]   level_out,
    output reg          done         // one clock, level_out valid
);
    reg signed [W-1:0] c;
    reg [4:0]   level;
    reg [3:0]   k;
    reg         active;
    wire pass = dir_down ? (c <= thr) : (c >= thr);
    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            active <= 1'b0; level <= 5'd0; k <= 4'd0; level_out <= 5'd0;
        end else begin
            if (active && beat) begin
                if (k == 4'd15) begin
                    level_out <= level + pass; done <= 1'b1; active <= 1'b0;
                end else begin
                    level <= level + pass;
                end
                k <= k + 4'd1;
            end
            if (start) begin
                c <= count; level <= 5'd0; k <= 4'd0; active <= 1'b1;
            end
        end
    end
endmodule
