// Simulation-only model of the Xilinx RAM32M (32 x 8 quad-port distributed RAM): four 32 x 2 arrays, write at ADDRD
// into all four, asynchronous reads at ADDRA / ADDRB / ADDRC / ADDRD.  Vivado uses the unisim primitive instead.
module RAM32M #(
    parameter [63:0] INIT_A = 64'd0, INIT_B = 64'd0, INIT_C = 64'd0, INIT_D = 64'd0
) (
    output wire [1:0] DOA, DOB, DOC, DOD,
    input  wire [4:0] ADDRA, ADDRB, ADDRC, ADDRD,
    input  wire [1:0] DIA, DIB, DIC, DID,
    input  wire       WCLK, WE
);
    reg [1:0] a [0:31], b [0:31], c [0:31], d [0:31];
    integer i;
    initial for (i = 0; i < 32; i = i + 1) begin
        a[i] = INIT_A[2*i +: 2]; b[i] = INIT_B[2*i +: 2]; c[i] = INIT_C[2*i +: 2]; d[i] = INIT_D[2*i +: 2];
    end
    always @(posedge WCLK) if (WE) begin
        a[ADDRD] <= DIA; b[ADDRD] <= DIB; c[ADDRD] <= DIC; d[ADDRD] <= DID;
    end
    assign DOA = a[ADDRA];
    assign DOB = b[ADDRB];
    assign DOC = c[ADDRC];
    assign DOD = d[ADDRD];
endmodule
