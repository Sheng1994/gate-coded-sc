// Register map of cpsnn_vgg_axil_top (byte offsets); mirrored in tools/pack_model.py and sw/cpsnn_vgg_run.c.
`define VGG_REG_CONTROL     16'h0000   // w: bit0 pop result, bit1 clear counters
`define VGG_REG_STATUS      16'h0004   // r: [0] engine busy [1] fetcher busy [3:2] input slots full [4] write slot
                                       //    [12:8] results waiting [19:16] current layer [20] batch running
`define VGG_REG_CYCLES      16'h0008   // r: clocks with a batch running
`define VGG_REG_IMAGES      16'h000c   // r: images completed
`define VGG_REG_CAPABILITY  16'h0010   // r: "VG16" | batch
`define VGG_REG_IMG_COMMIT  16'h0014   // w: the batch in the write slot is complete
`define VGG_REG_RESULT_PRED 16'h0018   // r: [3:0] pred of the head result, [8] valid
`define VGG_REG_N_LAYERS    16'h001c   // w: number of descriptors (14)
`define VGG_REG_RESULT_CNT  16'h0020   // r: 10 words, OUT counts of the head result
`define VGG_REG_GATE_BASE   16'h0048   // w: DDR byte address of the packet stream (128-aligned)
`define VGG_REG_ENABLE      16'h004c   // w: bit0 = model + descriptors loaded, start fetching
`define VGG_REG_FETCH_BEATS 16'h0050   // r: 64-bit beats read from DDR
`define VGG_REG_WAIT_CYCLES 16'h0054   // r: clocks the engine waited for a packet
`define VGG_REG_AXI_ERROR   16'h0058   // r: bit0 = a read returned SLVERR/DECERR
`define VGG_REG_BEATS0      16'h005c   // r: beats of reader 0 (m_axi, packet half 0)            (debug)
`define VGG_REG_BEATS1      16'h0060   // r: beats of reader 1 (m1_axi, packet half 1)           (debug)
`define VGG_REG_AXI_ERR_DBG 16'h0064   // r: [5:4] first RRESP error of reader 1, [3:2] of reader 0, [1] err1, [0] err0
`define VGG_REG_FETCH_DBG   16'h0068   // r: fetcher {layer [19:16], ob [15:8], half_full [6:5], half [4], done1, done0, state [1:0]}
`define VGG_DESC            16'h1000   // 16 layers x 8 words
`define VGG_IMG             16'h8000   // batch x 1024 words, word = {8'b0, b, g, r} of one pixel
`define VGG_CAPABILITY_MAGIC 28'h5647316
