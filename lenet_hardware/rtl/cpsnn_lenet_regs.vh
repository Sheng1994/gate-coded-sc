// Register map of cpsnn_lenet_axil_top (byte offsets).  Mirrored in
// tools/pack_model.py and sw/cpsnn_run.c.
`define CPSNN_REG_CONTROL      17'h00000   // w: bit0 pop result, bit1 clear counters
`define CPSNN_REG_STATUS       17'h00004   // r: see the top
`define CPSNN_REG_CYCLES       17'h00008   // r: clocks with any engine busy
`define CPSNN_REG_IMAGES       17'h0000c   // r: images completed
`define CPSNN_REG_CAPABILITY   17'h00010   // r: CPSNN_CAPABILITY_MAGIC
`define CPSNN_REG_IMG_COMMIT   17'h00014   // w: the image just written is complete
`define CPSNN_REG_RESULT_PRED  17'h00018   // r: [3:0] pred of the head result, [8] valid
`define CPSNN_REG_RESULT_CNT   17'h00020   // r: 10 words, the head result's OUT counts
`define CPSNN_REG_DMA_IMG      17'h00048   // rw: DDR byte address of the images (896 B each: 28 rows x 32 B)
`define CPSNN_REG_DMA_RES      17'h0004c   // rw: DDR byte address of the results (32 B each)
`define CPSNN_REG_DMA_START    17'h00050   // w: [15:0] number of images; starts a batch (ignored while one runs)
`define CPSNN_REG_DMA_DONE     17'h00054   // r: [15:0] results written, [31:16] images fetched
`define CPSNN_REG_DMA_STATUS   17'h00058   // r: [0] batch active, [1] read error, [2] write error
`define CPSNN_REG_DMA_CYCLES   17'h0005c   // r: clocks since the batch started, frozen when it ends
`define CPSNN_C1_GATES         17'h01000   // 32 words, truth-table bit planes {p, j, c} (cpsnn_c1_engine)
`define CPSNN_C1_THR           17'h01200   // 96 words, (ch*16 + k)
`define CPSNN_C3_GATES         17'h01400   // 512 words, truth-table bit planes {p, j, c} (cpsnn_c3_engine)
`define CPSNN_C3_THR           17'h01c00   // 256 words, (j*16 + k)
`define CPSNN_FC_THR           17'h02000   // 4608 words, ((blk*32 + r)*16 + k), r < 24
`define CPSNN_IMG              17'h08000   // 196 words, 4 raw pixels each, row-major
`define CPSNN_FC_GATES         17'h10000   // 12800 words, word*32 + w (w < 24); bit-plane words (cpsnn_fc_engine)
`define CPSNN_CAPABILITY_MAGIC 32'h4c4e3504           // "LN5" 4: batch DMA, LUTRAM gates, C1 4x6, C3 3 pos, FC 24
