// Batch mode: the accelerator fetches the images from DDR and writes the results back, so the host only starts a
// batch and checks the results at the end (the AXI4-Lite pixel writes limited the first version to ~24k img/s).
//
// Images in DDR: 896 bytes each at img_base + i*896, 28 rows of 32 bytes (pixels 0..27 of the row, 4 bytes of
// padding).  One 112-beat request per image, issued when the image buffer the core writes next is free; beat k is
// row k/4, pixels 8(k%4) .. 8(k%4)+7 (lanes past 27 are dropped).  The image is committed two clocks after its
// last beat.
//
// Results in DDR: 32 bytes each at res_base + i*32, sixteen little-endian u16: [0] prediction, [1..10] the OUT
// counts, [11] 0, [12..13] the image index (u32), [14] 0, [15] 0xA5A5.  One 4-beat burst per result, taken from
// the head of the core's result FIFO, which is popped when the write response arrives.
module cpsnn_lenet_dma #(
    parameter ADDR_WIDTH = 32
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  start,            // latches the bases and the count, when not active
    input  wire [ADDR_WIDTH-1:0] img_base,
    input  wire [ADDR_WIDTH-1:0] res_base,
    input  wire [15:0]           count,
    output reg                   active,
    output reg  [15:0]           fetched,          // images committed to the core
    output reg  [15:0]           done_count,       // results written
    // the core's image buffers
    input  wire [1:0]            img_full,
    input  wire                  img_wsel,
    output reg                   img_we,
    output reg  [4:0]            img_row,
    output reg  [4:0]            img_col,          // first column of the 8 pixels
    output reg  [63:0]           img_pix,
    output reg                   img_commit,
    // the core's result FIFO
    input  wire [4:0]            res_count,
    input  wire [3:0]            res_pred,
    input  wire [139:0]          res_counts,       // 10 x 14 bits
    output reg                   res_pop,
    // the AXI reader and writer
    output reg                   rd_req,
    output reg  [ADDR_WIDTH-1:0] rd_addr,
    input  wire                  rd_beat_valid,
    input  wire [63:0]           rd_beat,
    input  wire                  rd_done,
    output reg                   wr_req,
    output reg  [ADDR_WIDTH-1:0] wr_addr,
    output reg  [255:0]          wr_data,
    input  wire                  wr_ready,
    input  wire                  wr_done
);
    localparam F_IDLE = 3'd0, F_REQ = 3'd1, F_STREAM = 3'd2, F_COMMIT = 3'd3, F_SETTLE = 3'd4;
    localparam R_IDLE = 2'd0, R_WAIT = 2'd1, R_GAP = 2'd2;
    reg [2:0]  fstate;
    reg [1:0]  rstate, settle;
    reg [15:0] n;
    reg [ADDR_WIDTH-1:0] next_img, next_res;
    reg [6:0]  beat;
    integer j;
    always @(posedge clk) begin
        rd_req <= 1'b0; wr_req <= 1'b0; img_we <= 1'b0; img_commit <= 1'b0; res_pop <= 1'b0;
        if (rst) begin
            active <= 1'b0; fstate <= F_IDLE; rstate <= R_IDLE; fetched <= 16'd0; done_count <= 16'd0;
        end else begin
            if (start && !active) begin
                active <= count != 16'd0; n <= count; fetched <= 16'd0; done_count <= 16'd0;
                next_img <= img_base; next_res <= res_base;
            end
            // ---- images ----
            case (fstate)
                F_IDLE: if (active && fetched != n && !img_full[img_wsel]) begin
                    rd_req <= 1'b1; rd_addr <= next_img; next_img <= next_img + 896; beat <= 7'd0; fstate <= F_REQ;
                end
                F_REQ: fstate <= F_STREAM;               // the reader is idle whenever we are, so it took it
                F_STREAM: begin
                    if (rd_beat_valid) begin
                        img_we <= 1'b1; img_row <= beat[6:2]; img_col <= {beat[1:0], 3'd0}; img_pix <= rd_beat;
                        beat <= beat + 7'd1;
                    end
                    if (rd_done) fstate <= F_COMMIT;
                end
                F_COMMIT: begin img_commit <= 1'b1; fetched <= fetched + 16'd1; settle <= 2'd0; fstate <= F_SETTLE; end
                // the core registers the commit and then updates img_full / img_wsel: until they show it, the
                // flags still name the half just filled as free, and a new fetch would overwrite the half C1 reads
                F_SETTLE: begin settle <= settle + 2'd1; if (settle == 2'd3) fstate <= F_IDLE; end
            endcase
            // ---- results ----
            case (rstate)
                R_IDLE: if (active && res_count != 5'd0 && wr_ready) begin
                    wr_req <= 1'b1; wr_addr <= next_res; next_res <= next_res + 32;
                    wr_data <= 256'd0;
                    wr_data[15:0] <= {12'd0, res_pred};
                    for (j = 0; j < 10; j = j + 1) wr_data[16*(j+1) +: 16] <= {2'd0, res_counts[14*j +: 14]};
                    wr_data[16*12 +: 32] <= {16'd0, done_count};
                    wr_data[16*15 +: 16] <= 16'hA5A5;
                    rstate <= R_WAIT;
                end
                R_WAIT: if (wr_done) begin
                    res_pop <= 1'b1; done_count <= done_count + 16'd1; rstate <= R_GAP;
                end
                R_GAP: begin                             // res_count reflects the pop one clock later
                    rstate <= R_IDLE;
                    if (done_count == n) active <= 1'b0;
                end
            endcase
        end
    end
endmodule
