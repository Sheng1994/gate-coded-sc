# 状态（2026-09-11）

## 模型

**正式模型 `../modeling/completed_cpsnn_vgg16/`**（2026-09-12）：

| 项目 | 值 |
|---|---|
| 训练 | 30 epoch（25 退火 + 5 硬微调），init_std 2.0，Adam lr 0.005，batch 128，数据增强；M4 MPS 2.8 小时 |
| 训练末硬化精度（第 29 epoch） | 80.48% |
| **上板网络精度**（BN 在硬化门下重估后折叠阈值，整数闭式模型，1 万张） | **80.10%** |
| 浮点参照（同形态 tanh+BN VGG16，lr 1e-4，30 epoch） | 84.27% |
| 仿真 20 张 | 13 层 228,480 个输出字 0 不一致 |
| **板上 1,000 张**（`deploy_completed_cpsnn_vgg16_1000.log`） | **806 / 1,000 = 80.60%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致**；66.17 张/秒 |

**转换模型 `../modeling/completed_cpsnn_vgg16_converted/`**（2026-09-12，同一比特流，不改 RTL）：
标准 VGG16（13 卷积 + fc1 + fc2 + 读出），由 FP32 CIFAR-10 VGG16-BN（93.63%）训练后转换而来，4096 张无标签校准图，0 训练
（`../modeling/docs/conversion_design_vgg16.md`）。fc1、fc2 写成 1×1 特征图上的 3×3 卷积（中心抽头 = FC 门，其余抽头 FALSE），
共 16 个描述符（`n_layers` 为 4 位，写 16 实为 0，靠回绕判断最后一层），门包 10.44 MB。

| 项目 | 值 |
|---|---|
| 整数闭式，1 万张 | **91.35%** |
| 仿真 20 张（`build/sim_completed_cpsnn_vgg16_converted.log`） | 16 层 229,760 个输出字、200 个 OUT 计数、20 个预测 0 不一致；1,689,634 拍/张 |
| **板上 1,000 张**（`build/board_run_converted_1000.log`） | **916 / 1,000 = 91.60%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致**；59.97 张/秒，等包 15.3%，DDR 313 MB/s |

**125 MHz 时序优化**（2026-09-12，比特流 `artifacts/reports/microzed_vgg_f125_v3_mux_20260912_1909/`，计算逻辑与每张拍数不变）：

| 项目 | 100 MHz（v1） | **125 MHz（v3）** |
|---|--:|--:|
| WNS / TNS | +0.10 / 0 ns | **+0.089 / 0 ns** |
| LUT | 31,452（59%） | **20,672（39%）** |
| FF / BRAM36 / DSP | 49,243 / 92 / 0 | 49,715 / 92 / 0 |
| 板上 1,000 张（转换模型，`build/board_run_converted_f125_1000.log`） | 91.60%，59.97 张/秒 | **91.60%，与 golden 0 不一致，74.85 张/秒** |

实测时钟 = 1,669,904,430 拍 / 13.36 s = 125.0 MHz（驱动打印的 “at 100 MHz” 行按 100 MHz 换算，DDR 实际约 391 MB/s）。改动：
1. `cpsnn_gate_row.v`：每个 lane 的选择写成常数下标的 4 选 1。原来的 `gate[4*i + 3 - {x, r}]` 被综合成宽选择器（扇出 35 的译码 + MUXF7/F8 级联），
   是 100 MHz 时的关键路径，也多占约 1 万个 LUT。
2. 引擎：s(t) 与 256 个 B2S 比较器按行复制 16 份（`B2S_COPIES`，dont_touch/keep）；影子寄存器写使能提前一拍译码成独热码寄存器；
   tile 切换使能、`half`、core 的 `g_rdata` 加 `max_fanout`。
3. 激活存储、门缓冲的最后一级读地址寄存器移进存储里，每个 bank / lane 一份（读延迟不变）。
4. FSBL 每次开机把 FCLK0 设为 100 MHz：`FCLK_DIV=8 fpga/board_run.sh <bit> <n>` 在驱动启动前改写 `FPGA0_CLK_CTRL`（0xF8000170 = 0x00100800，
   IO PLL 1000 MHz / 8）。只能配合按该频率收敛的比特流使用。

两个模型各 20 张 Verilator 回归（逐层输出字、OUT 计数、预测）0 不一致；每张拍数与改动前相同。125 MHz 下最差路径已不在门阵列，
而是地址运算（`d3` / `a_b` → 图像偏移）。中间版本 `microzed_vgg_f125_v2_b2s16_20260912_1854` 未收敛（WNS −0.92 ns），未上板。

**142.857 MHz**（1000 MHz / 7，比特流 `artifacts/reports/microzed_vgg_f142.857143_v5_fetch_20260912_1941/`）：WNS +0.094 ns，TNS 0，
LUT 20,756 / FF 51,095 / BRAM36 92。板上 1,000 张（`FCLK_DIV=7`，`build/board_run_converted_f143_1000.log`）：**916 / 1,000 = 91.60%，
与 golden 预测 0 不一致、OUT 计数向量 0 不一致，85.38 张/秒**；实测时钟 1,673,221,182 拍 / 11.71 s = 142.85 MHz，DDR 约 446 MB/s，等包 15.6%。
在 125 MHz 版本上再做的改动（逐位等价，每张拍数不变）：
1. 激活读地址：`in_base` 在 core 中寄存；`in_base + i_b * in_stride` 移到地址流水线 A 级（`a_off`），B 级只剩一次加法。
2. 门缓冲写端口每个 lane 寄存一份写使能/地址/数据（`cpsnn_lane_mem` 的 `REG_WRITE`），写入晚一拍；描述符写入先寄存一拍（`max_fanout`）。
3. 取数器在发请求时锁存本包的 n_ib·256、n_ob（`f_layer` 在一个包内不变），每拍不再查描述符表；地址累加用已锁存的 `req_bytes`。
4. 引擎的 `log2_hw`、`log2_howo` 寄存。
5. `bd_vgg.tcl` 从 PS7 读回 FCLK0 的实际频率设置接口 FREQ_HZ，并输出前 200 条路径摘要（`timing_top200.rpt`）。
中间版本 `microzed_vgg_f142.857143_v4_addr_20260912_1933` 未收敛（WNS −0.122 ns，60 个端点几乎都在取数器），未上板。
142.857 MHz 下最差路径是读出层 argmax（`tile_count` → `res_pred`）。

| 时钟 | 比特流 | WNS | LUT | 板上 1,000 张 | 吞吐 |
|---|---|--:|--:|---|--:|
| 100 MHz | v1_20260911_2006 | +0.10 ns | 31,452 | 91.60%，0 不一致 | 59.97 张/秒 |
| 125 MHz | v3_mux_20260912_1909 | +0.089 ns | 20,672 | 91.60%，0 不一致 | 74.85 张/秒 |
| **142.857 MHz** | **v5_fetch_20260912_1941** | **+0.094 ns** | **20,756** | **91.60%，0 不一致** | **85.38 张/秒** |

**v6：阵列 32 行，门放进 LUTRAM**（2026-09-13，比特流 `artifacts/reports/microzed_vgg_f142.857143_v6b_p32lut_20260913/`，设计见 `ARCHITECTURE.md` 第 0 节，
评估见 `eval/lutram_gate/README.md`）

| 项目 | v5 | **v6b** |
|---|--:|--:|
| 阵列 | 16 × 256 lane，门在 FF 里 | **32 × 256 lane，门在双输出 RAM32M 里**（1,376 个，6 个突触/原语） |
| LUT / LUTRAM | 20,756 / 368 | 27,648（52%）/ 6,065 |
| FF | 51,095 | **29,529** |
| BRAM36 | 92 | 124（89%） |
| WNS @142.857 MHz | +0.094 ns | +0.015 ns（关键路径：popcount 最后一级加法） |
| Verilator 20 张 | 1,689,634 拍/张，0 不一致 | **1,073,847 拍/张**，229,760 个层输出字 0 不一致 |
| **板上 1,000 张**（`build/board_run_v6b_f143_1000.log`） | 91.60%，85.38 张/秒 | **916 / 1,000 = 91.60%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致；136.29 张/秒（+59.6%）** |

- **板上的吞吐和时钟：**1,048,137 拍/张，实测时钟 142.85 MHz。等包占 32.6%，DDR 约 712 MB/s；驱动那一行是按 100 MHz 换算的，打印成 498 MB/s。性能模型预测 136.8 张/秒，与实测一致。
- **中间版本 `v6_p32lut_20260913` 是空壳，不能上板：**Vivado 把写回缓冲 `wq` 的第二个字当成常数 0 处理，删掉了 16–31 通道和一半行对。完整性检查报了错，目录里已放 `HOLLOW_DO_NOT_USE.txt`。改成平坦位向量后，v6b 通过了检查。
- **数据包：**板上现在是 P = 32 的包（`gates.bin` 10.45 MB）。v5 的包备份在本地 `build/board_prev_p16_converted`、远程 `artifacts/board_prev_p16_converted_v5`。

**v7：原生 1×1 全连接 + 第二个 HP 口**（2026-09-13，比特流 `artifacts/reports/microzed_vgg_f142.857143_v7b_fc1x1_hp2_20260913/`，设计见 `ARCHITECTURE.md` 第 0 节）

| 项目 | v6b | **v7b** |
|---|--:|--:|
| 门包 | 10.45 MB/批 | **8.35 MB/批**（fc1、fc2 改为原生 1×1，n_ib 从 18 降到 2） |
| DDR 读口 | HP0 | **HP0 + HP2**（每个包拆成两半，各走一个口） |
| LUT / FF / BRAM36 | 27,648 / 29,529 / 124 | 27,859 / 29,929 / 124 |
| WNS @142.857 MHz | +0.015 ns | +0.051 ns |
| Verilator 20 张 | 1,073,847 拍/张 | **775,133 拍/张**，0 不一致 |
| **板上 1,000 张** | 91.60%，136.29 张/秒 | **916 / 1,000 = 91.60%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致；185.49 张/秒**（相对 v5 +117%） |
| 等包 | 32.6% | **9.3%**（DDR 约 774 MB/s，驱动按 100 MHz 换算打印成 542 MB/s） |

- **性能模型：**预测约 185 张/秒，与实测一致。日志：`build/board_run_v7b_f143_1000_retry.log`、`_retry2.log`，两次结果逐位相同。
- **第一次上板卡死（`build/board_run_v7b_f143_1000.log`），原因未明，按偶发处理：**
  - 现象：卡在第 0 层的第一个包，FETCH_BEATS = 994（应为 1,024），AXI_ERROR = 1，AFI0 和 AFI2 的读 FIFO 状态相同。
  - 已排除：两个口的地址映射（都是 DDR 0–1 GB）、HP2 的 PS 配置（64 位），以及两个版本的 ps7_init（完全相同）。
  - 同一比特流重启后又跑了两次，都正常。第一次与后两次唯一明显的不同，是运行前通过串口上传了约 10 分钟的新数据包。
  - 调试版 v7c 能分别读出两个读口的拍数、第一个错误的 RRESP 和取数器状态（寄存器 0x5c–0x68，读法见 `fpga/read_debug.sh`），用于复现。对照版 v7d 把两个读口都经 2:1 互联接到 HP0（`bd_vgg.tcl -m1 hp0`）。
  - **复现尝试（`build/board_run_v7c_f143_1000_upload.log`）没有复现卡死：**先删掉 SD 卡上的 `gates.bin`，让运行前重新上传，条件与第一次相同。结果 v7c 在 142.857 MHz 下正常跑完：91.60%，0 不一致，185.49 张/秒，AXI 错误 0。v7c 比特流在 142.857 MHz 下 WNS 为 −0.005 ns，只用于调试；v7d 的 WNS 为 +0.037 ns。
- **构建提示：**v7 那次构建是 Vivado 综合的工作进程段错误，不是设计错误；用 `CPSNN_SYNTH_THREADS=8` 重建后通过。
- **2026-09-15 复测，卡死复现并修好：**
  - 用旧脚本从重启、烧写到运行，又卡在第 0 层第一个包（`build/board_run_v7b_f143_1000_rerun_20260915.log`）。驱动的结果循环没有超时，串口工具也不能发 Ctrl-C，所以在远程主机上直接往 `/dev/ttyUSB0` 写 Ctrl-C 打断驱动，再用 devmem 读出：FETCH_BEATS = 994、AXI_ERROR = 1、AFI0 与 AFI2 的 `AFI_RDDATAFIFO_LEVEL` 都是 10。与第一次卡死、以及 LeNet v2 第一次上板完全相同。
  - 原因：Linux 运行时经 JTAG 烧写 PL，HP 口的 AFI 里留下残余读数据；旧脚本不复位 AFI。
  - 修复：`fpga/board_run.sh` 在每次运行前解锁 SLCR，把 FPGA_RST_CTRL（0xF8000240）写 `0x00F0000F` 再写 0（PL 复位 + AFI0–3 复位），与 `lenet_hardware/fpga/board_run.sh` 相同。
  - 修复后重跑（`build/board_run_v7b_f143_1000_afireset_20260915.log`）：**916 / 1,000 = 91.60%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致，185.49 张/秒**，770,130,249 拍，等包 9.3%，AXI 错误 0。
- **2026-09-25，全部 10,000 张上板（`build/board_run_v7b_f143_10000_20260925.log`）：9,135 / 10,000 = 91.35%，与 golden 预测 0 不一致、OUT 计数向量 0 不一致，
  53,909.6 ms，185.50 张/秒**，AXI 错误 0。与精确整数模型的 91.35% 相同。
  - 数据包 `build/board_10k`（`sim/gen_fixture.py --board_n 10000`），门包与描述符和 1k 包的 sha256 相同；30.7 MB 的图像用读卡器直接拷到 SD 卡
    （串口约需 45 分钟），之后 `bundle_sync.sh` 核对 sha256 全部一致、不再上传。1k 包备份在 `build/board_v7b_converted_1000`，远程 `artifacts/board_v7b_converted_1000`。
  - **驱动的周期与 DDR 拍数计数器是 32 位，1 万张时溢出一次：**打印的 3,406,345,946 拍实为 7,701,313,242 拍（770,131 拍/张），
    打印的“293.57 张/秒、等包 21.1%”无效；真实等包 719,453,242 / 7,701,313,242 = 9.3%，DDR 拍数同样加 2^32（每张 4.18 MB）。吞吐以墙钟时间为准。
  - `fpga/microzed/bundle_sync.sh` 的单文件上传超时由 3000 s 改为 6000 s（30 MB 经串口约 2,600 s）。

testbench 的 DDR 模型从 8 MB 改为 16 MB（`sim/tb_vgg_top.v`）：8 MB 时预装 10.44 MB 门包会回绕覆盖第 0 层，第一次仿真因此失败
（`build/sim_completed_cpsnn_vgg16_converted_FAIL_ddrmodel8MB.log`）。上板前的旧文件包备份在本地 `build/board_completed_cpsnn_vgg16`、
远程 `artifacts/board_prev_completed_cpsnn_vgg16`；板上 SD 卡里现在是转换模型。

注意：训练日志里退火期间的"硬化精度"不可信——它用软门下统计的 BN 去评估硬化门；第 11 个 epoch 日志写 12.0%，
重估 BN 后实为 70.4%。导出脚本因此先在硬化门下重估 BN（`--bn_batches`，默认 40 批 × 256 张）再折叠阈值。
checkpoint 按测试集精度在第 26–29 个 epoch 中选出，报告精度会因此略偏乐观。

### 早期探针（保留作记录）

`../modeling/` 新增：`models/gate_vgg.py`（门 VGG16 与浮点参照）、`experiments/train_gate_vgg16_cifar.py`、
`experiments/build_completed_vgg16.py`（导出 + golden）、`stochastic/exact_inference_vgg.py`。
训练成本：M4 MPS 上 batch 128 每步 0.76 s，约 5 分钟/epoch。

**门 VGG16 用 LeNet 的配方（init_std 0.3、lr 0.02）训不起来**（8,192 张子集的探针）：init_std 0.3 / 1.0 停在 ln 10（10%）；
init_std 2.0 两个短 epoch 到 16.4%；5 层门 CNN 三个短 epoch 到 48.6%。原因是学习率：同形态的浮点 tanh+BN VGG16 在 Adam lr 1e-3 下
也崩到常数输出（ReLU 版一样），lr 1e-4 时三个短 epoch 到 37.7%，训练正常。没有残差的 13 层 VGG 对学习率敏感，
门网络的 lr 0.02 是在 LeNet 上调的，正式训练要从 init_std 2.0 + 更小的 lr 起步（探针见 `results/vgg16/probe_lr.log`）。
完整训练由你启动；硬件流程与精度无关，用任一 checkpoint 导出的 golden 验证。

早期的硬件验证用的是 `completed_cpsnn_vgg16_quick`（未训练，10%）和 `completed_cpsnn_vgg16_probe`（init 2.0 探针，16%）导出的 golden
（冒烟测试，不在 git 中）；现在板上验证过的模型是 `completed_cpsnn_vgg16`（80.10%）和 `completed_cpsnn_vgg16_converted`（91.35%）。

## 硬件

| 步骤 | 结果 |
|---|---|
| Verilator，4 张（2 批），理想 DDR | 13 层全部输出字 45,696 个 + OUT 计数 + 预测 **0 不一致**；1,524,457 拍/张，其中等包 8.7% |
| Verilator，20 张（10 批），DDR 延迟 20 拍 + 30% 随机气泡 | 228,480 个层输出字、200 个计数、20 个预测 **0 不一致**；79 MB 顺序读，无 AXI 错误 |
| yosys `hierarchy -check`、`check -assert` | 通过（5 分钟） |
| Vivado OOC 综合 #1（地址路径未流水） | LUT 31,525（59%）、FF 48,093、BRAM36 112、DSP 0；fmax 82 MHz，关键路径 描述符寄存器 → 取数地址 → 激活 BRAM，14 级 |
| 修改：当前层描述符锁存、取数地址加一级寄存器（LEAD 3→4）、写地址基址预先算好、激活存储分 3 个 8k bank | 仿真仍 0 不一致 |
| Vivado OOC 综合 #2（描述符锁存 + 一级地址寄存器） | fmax 108.1 MHz（WNS +0.75），关键路径仍是取数地址算术，11 级 |
| 修改：取数地址再分一级（patch 几何 → 地址，LEAD 5）；激活存储分 bank | 仿真仍 0 不一致 |
| **Vivado OOC 综合 #3**（`artifacts/reports/ooc_vgg_20260911_200625_lead5/`） | **LUT 约 31.5k（59%）、FF 48,557（46%）、BRAM36 92（66%）、DSP 0；WNS +2.17 ns，fmax 127.7 MHz** |

成本模型（`tools/cost_model.py`，B = 2）：计算 1,388,334 拍/张，DDR 按每拍 0.6 beat 重叠后约 60 张/秒。
仿真实测 1,524,457 拍/张（+9.8%：ob 边界的排空/前导与等包）。

## 板上（MicroZed 7020，比特流 `artifacts/reports/microzed_vgg_f100_v1_20260911_2006/`）

| 项目 | 结果 |
|---|---|
| 实现 | LUT 31,452（59%）、FF 49,243（46%）、BRAM36 92（66%）、DSP 0；100 MHz 约束 **WNS +0.10 ns**，TNS 0，write_bitstream Complete |
| 布线后关键路径 | 引擎 de Bruijn 状态 → 4,096 个 B2S 比较器（布线 7.4 ns 扇出），与 LeNet 相同；要更多裕量就按行复制这 4 位寄存器 |
| 板上 1,000 张（探针模型，`board_run_1000.log`） | **与 golden 预测 0 不一致、OUT 计数向量 0 不一致**；精度 17.0% 即该 checkpoint 的精度 |
| 端到端 | 15,112.8 ms / 1,000 张 = **66.17 张/秒**，15.11 ms/张；门包 7.95 MB 载入 DDR 94 ms |
| DDR | 每批读 7.95 MB，共 3,976 MB，**263 MB/s**；引擎等包 7.9% 的拍数（仿真理想 DDR 时 8.7%，板上 HP0 没有拖慢它） |
| 仿真对比 | 仿真 1,524,637 拍/张，板上 1,511,236 拍/张：计算拍数一致，差别只在等包 |

端到端 66 张/秒已经等于计算吞吐（每张 1,024 字的像素写入 ≈ 0.3 ms，被流水线遮住），比第 12 阶段估计的 60 张/秒略好。

流程与 lenet_hardware 相同：`fpga/run_remote.sh fpga/microzed/bd_vgg.tcl -tclargs -tag <tag>`，
`fpga/build_arm.sh`，`make board`（默认 1,000 张，串口上传约 17 分钟），`fpga/sync_board.sh`，
`fpga/board_run.sh <bit> <n>`。驱动把 gates.bin memcpy 到 `mem=768M` 之外的 DDR（`--ddr 0x30000000`），
和前一个项目一样要求先重启再烧写（PL 的 DDR 主口只在开机后第一次配置时可用）。

## 限定

- 批大小 2 是构建参数（`-batch`），激活存储按 24,576 字设计；B = 4 需要 36,864 字，放不下。
- 图像走寄存器窗口（每张 1,024 字），不做 DMA。

## v8ld：电平域引擎（审稿意见 M1 的对照，2026-09-25）

`rtl/cpsnn_vgg_engine_ld.v`（`ENGINE=1`）：端口、描述符、调度、阈值、池化、写回、readout 与门缓冲都和流引擎相同；每行每拍用命题 1 的闭式
c = f11·a + f10·b + f01·(8−a) + f00·(8−b) 直接算 16 个突触的计数，加 16 输入加法树。没有 LUTRAM 门表、B2S 比较器和 de Bruijn 发生器。
门字改为每行存 16 个 lane 的 4 位码（`tools/pack_model.py --engine level`）。为时序，只在该引擎里给激活/门读地址和 readout argmax 各加一级寄存器。

| 项目 | 结果 |
|---|---|
| Verilator 20 张（理想 DDR / 延迟 20 + 30% 气泡） | 229,760 个层输出字、200 个 OUT 计数、20 个预测 0 不一致；775,133 / 815,026 拍/张，与流引擎相同 |
| OOC（P = 16 / 32） | LUT 7,932 / 13,434（流引擎 14,828 / 27,302），FF 11,053 / 17,873 |
| 比特流 `microzed_vgg_f142.857143_v8ld_explore_20260925` | LUT 13,788、LUTRAM 573、FF 18,627、BRAM36 124，WNS +0.112 ns（Performance_ExplorePostRoutePhysOpt） |
| **板上 1 万张，142.857 MHz** | **9,135 / 10,000 = 91.35%，预测与 OUT 计数向量 0 不一致，185.50 张/秒**（`build/board_run_v8ld_explore_f143_10000_20260925.log`） |
| 板上 1 万张，125 MHz（`v8ld_argmax`，142.857 MHz 下 WNS −0.036，只按 125 MHz 用） | 91.35%，0 不一致，162.48 张/秒 |

- 中间版本 `v8ld_level_20260925`（WNS −0.040，readout argmax）未上板；`v8ld_argmax` 在 142.857 MHz 下差 36 ps 在 AXI-Lite 读回路径上。
- 上板数据包：`build/board_10k_ld` → 远程 `artifacts/board_ld` → SD 卡 `cpsnn_vgg_ld/`（`SD_DIR`、`BUNDLE` 环境变量，默认仍是流引擎的包）。

- 2026-10-14：`eval/ld_equiv/`（iverilog）：真实的 `cpsnn_gate_pair`（Q = 256，RAM32M 模型，每 64 lane 一个 debruijn4）跑一个 16 拍 tile，
  两行计数与 `cpsnn_vgg_engine_ld` 的 lane 算式及命题 1 闭式逐一比对：2 个穷举 tile + 2,000 个随机 tile，4,004 个行计数，0 不一致
  （`eval/ld_equiv/ld_equiv_20261014.log`）。穷举 tile 本身不能区分真值表位置换或一拍窗口偏移（对全部 16 个码求和不变），随机 tile 才是有效检验。
