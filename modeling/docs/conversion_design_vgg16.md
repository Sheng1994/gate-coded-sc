# FP32 VGG16-BN → CPC（硬门）VGG16：训练后转换与上板

方法与 LeNet-5 相同（`conversion_design_lenet.md`），这里只记 VGG16 的差异、结果与部署路径。
代码：`conversion/vgg.py`，脚本：`experiments/convert_fp_vgg16_to_cpc.py`、`run_vgg_conversion.sh`、
`summarize_vgg_conversion.py`、`build_converted_vgg16.py`。CPC 运算机制、L = 16、de Bruijn 随机源都没有改动。

## 1. 教师与逐层对应

教师：`models/teacher_vgg.CifarVGG16BN`（chenyaofo 的 CIFAR-10 VGG16-BN，ReLU，测试集 93.63%）。
标准 VGG16 的 16 个带权层：13 层 3×3 卷积（填充 1，带偏置）+ BN + ReLU，conv1/3/6/9/12 之后 2×2 最大池化，
然后 FC 512→512（ReLU）、512→512（ReLU）、512→10；dropout 在推理时是恒等。

CPC 网络逐层一一对应：13 层门卷积 + fc1、fc2 两层隐藏门全连接（阈值神经元，无 BN）+ 512→10 读出。
项目原有的门 VGG16（`completed_cpsnn_vgg16`）只有 13 卷积 + 1 读出，是 python_scnn 的简化写法，不是标准 VGG16。

## 2. 与 LeNet 不同的三处（都不改机制）

| 项目 | 教师 | CPC | 处理 |
|---|---|---|---|
| 激活 | ReLU（无上界） | 17 级电平 | m = Q17(clamp(ReLU(z)/a_c, 0, 1))，每通道范围 a_c 在校准图上按量化 MSE 选取；电平 m 代表 a_c·m/16，电平 0 恰为 0。任意单调神经元都能折进 16 个整数阈值，所以免费 |
| 输入归一化 | (p − mean_c)/std_c | 电平 m0 | 折进 conv0 输入电平所代表的值 (m/16 − mean_c)/std_c |
| 填充 | 对归一化后的图像补 0（中灰） | 电平 0（黑） | **不一致**。转换目标改为“对原始图像补黑”的教师：93.73%（原样 93.63%），无损失 |

隐层 ReLU 输出的补零 = 电平 0，与 CPC 一致，不需要修改。

## 3. 结果（CIFAR-10 测试集 1 万张，4096 张无标签训练图校准，0 训练）

| 口径 | 精度 |
|---|--:|
| FP32 教师（原样） | 93.63 |
| FP32 教师（补黑，转换目标） | 93.73 |
| + 输入 17 级 | 92.68 |
| + 输入与激活 17 级（每通道范围） | 92.27 |
| 激活感知 + 通道尺度 | 86.54 |
| **层输出重建（hard-q = exact）** | **91.35** |

相对 FP32 的 2.38 个点中，1.46 是 17 级输入与激活（机制的 L = 16 决定），转换本身 0.92。
各层 holdout 误差与校准误差一致，无过拟合。逐层渐进：只转 conv0 时 88.84%，转完 conv1 后回到 91.5%，此后稳定在 91.3–92.0%。
一致性：GPU 整数推理、CPU 整数闭式（`exact_inference_cnn.run_closed`）、逐时钟模型三者 0 不一致。

## 4. 上板路径（不改 RTL）

`vgg_hardware` 的描述符只有“3×3 卷积 + 阈值（+ 池化）”和“1×1 读出”两种层，没有带阈值的隐藏全连接层。
`build_converted_vgg16.py` 把 fc1、fc2 写成 **1×1 特征图上的 3×3 卷积**：中心抽头是 FC 的门，其余 8 个抽头恒读填充（电平 0），
门设为 FALSE，每拍贡献 0，所以计数与阈值和 FC 完全相同（1 万张图上两种写法的全部计数与电平逐一核对）。代价：这两层门数 ×9，
门包从 7.95 MB 变为 10.44 MB。

- 16 个描述符正好填满描述符表；`n_layers` 是 4 位寄存器，写 16 实际为 0，“最后一层”判断 `layer == n_layers − 1`
  在 4 位里回绕为 15，所以不改 RTL 也能跑。
- Verilator：20 张图，16 层 229,760 个输出字、200 个 OUT 计数、20 个预测 **0 不一致**（PASS），每张 1,689,634 拍。
  首次仿真失败的原因是 testbench 的 DDR 模型只有 8 MB，预装门包时回绕覆盖了第 0 层；`sim/tb_vgg_top.v` 改为 16 MB 后通过。
- 板上（MicroZed 7020，原比特流 `microzed_vgg_f100_v1_20260911_2006`，100 MHz）：1,000 张 **916 / 1,000 = 91.60%**，
  与 golden 的预测 0 不一致、OUT 计数向量 0 不一致；59.97 张/秒（原 14 层模型 66.17），等包 15.3%，DDR 313 MB/s。
  日志：`completed_cpsnn_vgg16_converted/results/board_run_1000.log`，详见 `vgg_hardware/docs/STATUS.md`。
