// Input quantiser: m0 = #{k in 0..15 : 255*(2k+1) < 32*pixel}, pixel raw uint8.
// Sixteen constant comparisons; m0 in 0..16.
module cpsnn_quantizer (
    input  wire [7:0] pixel,
    output reg  [4:0] level
);
    integer k;
    reg [12:0] p32;
    always @(*) begin
        p32 = {pixel, 5'b0};
        level = 5'd0;
        for (k = 0; k < 16; k = k + 1)
            level = level + ((255 * (2*k + 1)) < p32);
    end
endmodule
