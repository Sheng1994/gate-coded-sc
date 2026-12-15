# completed_cpsnn_lenet5：无权重共享源门网络，MNIST LeNet-5，4 位 de Bruijn 序列

一个已完成、可独立复核的随机计算 LeNet-5。它没有权重：61,470 个门配置，每个是 16 种双输入逻辑门中的一个，
由 4 位门编号表示；卷积核的每个位置是一个门，在空间上共享。一个输入是激活比特流，另一个是与激活共用同一状态的随机源比特。
每层 16 个时钟。机制与 `../completed_cpsnn_mlp/` 相同，只是把网络换成了 LeNet-5。

## 结果（MNIST 测试集 10,000 张）

| 模型 | 精度 |
|---|---|
| **门 LeNet-5，比特级推理，de Bruijn 序列，L = 16** | **98.96%** |
| 门 LeNet-5，浮点解析（同一组门） | 98.99% |
| 门 LeNet-5，比特级，普通 4 位 LFSR，L = 16（缺全零状态） | 97.46% |
| 参照：同结构、真实权重的 LeNet-5（浮点） | 99.13% |

独立参考模型从原始像素出发逐位复核了本目录存储的全部数据：约 3.45 亿个值，不一致为 0（`results/verify_report.txt`）。

| 复核范围 | 内容 | 值的个数 | 不一致 |
|---|---|---|---|
| 全部 1 万张 | 输入电平与输入比特流 | 133,280,000 | 0 |
| 全部 1 万张 | 五层的计数、四个神经元层的电平、预测 | 130,270,000 | 0 |
| 前 100 张 | 每层每个时钟的输入比特与 APC 输出 | 14,531,200 | 0 |
| 前 10 张 | 每条突触每个时钟的输出比特 | 66,643,200 | 0 |

生成这些数据的 PyTorch 逐门模拟器还与整数闭式模型逐一核对过全部 1 万张的每个计数（见 `../docs/stage8_gate_networks.md` 第 3e 节）。

## 网络结构

| 层 | 类型 | 输入 → 输出 | 扇入 | 门配置 | 计数最大值 | 之后 |
|---|---|---|---|---|---|---|
| C1 | 门卷积 5×5，填充 2 | 1×28×28 → 6×28×28 | 25 | 150 | 400 | 阈值神经元，2×2 池化 → 6×14×14 |
| C3 | 门卷积 5×5 | 6×14×14 → 16×10×10 | 150 | 2,400 | 2,400 | 阈值神经元，2×2 池化 → 16×5×5 |
| C5 | 门全连接 | 400 → 120 | 400 | 48,000 | 6,400 | 阈值神经元 |
| F6 | 门全连接 | 120 → 84 | 120 | 10,080 | 1,920 | 阈值神经元 |
| OUT | 门全连接 | 84 → 10 | 84 | 840 | 1,344 | argmax |

## 硬件模型

每层 16 个时钟，t = 0..15，同一层所有比特流共用状态 s(t)：

| 部件 | 规则 |
|---|---|
| 序列 | 4 位 de Bruijn 序列：LFSR x⁴+x+1 加一个或非门补全零状态，复位值 1；顺序 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0 |
| 随机源 | R(t) = [s(t) < 8] = s(t) 最高位取反 |
| 输入量化 | m0 = #{k ∈ 0..15 : 255·(2k+1) < 32·pixel}，pixel 为原始 8 位像素，m0 ∈ 0..16 |
| B2S | X(t) = [s(t) < m] |
| 卷积突触 | 位置 p、核索引 n = (c, ky, kx)：z(t) = 真值表[门_(j,n)][2·X_(n 在 p 处)(t) + R(t)] |
| 全连接突触 | z_ij(t) = 真值表[门_ij][2·X_i(t) + R(t)] |
| APC | 对卷积窗口（或扇入）和 16 个时钟精确计数 |
| 神经元 | 每个输出通道 16 个阈值：m = #{k : c ≥ T_k}（dir=+1）或 #{k : c ≤ T_k}（dir=−1） |
| 2×2 最大池化 | 4 个 B2S 比特的 OR。四个流都是 [s(t) < m_k]，所以结果精确等于 [s(t) < max m_k] |
| C1 填充 | 电平 0，即全零比特流，对应背景像素 |
| 读出 | 预测 = argmax OUT 计数，并列时取最小序号 |

阈值由训练得到的 BatchNorm、tanh 和下一层的输入量化折叠而成，推理时只有整数比较。
任何取遍全部 16 个状态的序列都给出完全相同的计数；这里用 de Bruijn 序列。

门的使用比例：Y 8.7%、TRUE 8.6%、¬Y 8.5%、FALSE 8.5%、XNOR（1−|x|）7.8%、XOR（|x|−1）7.7%，其余十个门各 4.0% 到 5.9%。
前四种合计约 34%，它们在 16 个时钟里的计数与输入无关（Y 与 ¬Y 各为 8，TRUE 为 16，FALSE 为 0），
可以折进阈值偏置、在硬件中删除，这只改变逐时钟 APC 值，不改变任何总计数与预测。已在全部 1 万张上核对：删除这些突触并加上对应常数后，五层的所有计数不变。它们在 C1、C3、C5、F6 中各占 32% 到 37%，在输出层占 4.4%。

## 目录

```
model/
  network.json               全部硬件规则、各层结构与文件名、序列、16 个门的编号/真值表/对应函数/使用比例、精度
  {C1,C3,C5,F6,OUT}_gates.hex    每行一个输出通道；每个十六进制字符是一个门编号，按核索引 (c, ky, kx) 排列
  {C1,C3,C5,F6}_thresholds.csv   channel, dir, T1..T16
  debruijn_sequence.csv      clock, state, 二进制, R
  checkpoint.pt              训练得到的 PyTorch 参数，用于复现
data/
  mnist_test_raw.npz         pixels (10000, 28, 28) uint8, labels (10000,) uint8
  golden_all_L16.npz         全部 1 万张：各层计数与电平、输入电平与比特流、预测
  golden_per_clock_first100_L16.npz   前 100 张：每层每个时钟的输入比特与 APC 输出
  synapse_trace_first10_L16.npz       前 10 张：每条突触每个时钟的输出比特
reference/
  cpsnn_lenet5_ref.py        只依赖 numpy 的比特级参考模型，读取 model/
  verify.py                  从原图重算并逐位核对 data/ 中的一切
rtl/
  debruijn4.v, tb_debruijn4.v    de Bruijn 发生器与自检测试平台；sim.log、synth.log 为仿真与综合记录
results/
  build_report.json, verify_report.txt
```

`golden_all_L16.npz`（N = 10000）：

| 名称 | 形状 | 类型 |
|---|---|---|
| label, pred | (N,) | uint8 |
| seq, r_bits | (16,) | uint8 |
| m0 | (N, 28, 28) | uint8 |
| x_bits | (N, 28, 28, 2) | uint8，时钟打包 |
| C1_count / C1_level | (N, 6, 28, 28) | uint16 / uint8 |
| C3_count / C3_level | (N, 16, 10, 10) | uint16 / uint8 |
| C5_count / C5_level | (N, 120) | uint16 / uint8 |
| F6_count / F6_level | (N, 84) | uint16 / uint8 |
| OUT_count | (N, 10) | uint16 |

池化后的电平没有单独存储：它等于对应 `C1_level`、`C3_level` 取 2×2 最大值。前 100 张的 `C3_in_bits`、`C5_in_bits` 就是池化 OR 之后的比特流。

`golden_per_clock_first100_L16.npz`：`{层}_in_bits` 是该层输入比特流，已做过池化 OR，形状为输入形状加上时钟打包的 2 字节，
例如 C3 为 (100, 6, 14, 14, 2)；`{层}_apc` 是每个时钟的 APC 输出，形状 (100, 16, 输出形状…)，uint16。

`synapse_trace_first10_L16.npz`：`{层}_z` 形状 (10, 16, 输出通道, 位置 P, ⌈n/8⌉)，沿最后一维按核索引打包。
卷积层 P 为输出位置数（行优先），全连接层 P = 1。

打包的比特统一用 `np.unpackbits(a, axis=-1, count=N, bitorder="big")` 展开：时钟打包取 N = 16；突触轨迹取 N = 该层扇入。

## 使用

```bash
cd reference && python verify.py
```

只需要 numpy，全部 1 万张约 100 秒；`--n 1000` 只核对前 1000 张。作为库使用：

```python
from cpsnn_lenet5_ref import load_model, infer
net = load_model()
out = infer(net, pixels)          # pixels: (B, 28, 28) 原始 uint8；out["pred"]、out["C1_count"] ...
```

de Bruijn 发生器的仿真，yosys 综合结果为 4 个触发器加 4 个门：

```bash
cd rtl && iverilog -g2012 -o tb.vvp tb_debruijn4.v debruijn4.v && vvp tb.vvp
```

重新训练与构建，在 `cpsnn/` 下执行；目标子目录已存在时构建会拒绝覆盖：

```bash
.venv/bin/python experiments/train_gate_lenet5.py --epochs 15 --hard_ft 3
.venv/bin/python experiments/build_completed_lenet5.py
```

## 限定条件

- 这是行为级硬件模型上的精确结果，不是整个网络的 RTL；只有序列发生器做了 RTL 与综合。
- 结论依赖三个前提：APC 为精确计数器；神经元按 16 个阈值做比较；池化用 OR 且与下一层共用同一状态序列。
- 阈值针对 L = 16 折叠，换其他长度需重新导出。
- C3 采用全连接的通道组合，而不是原始 LeNet-5 的部分连接表。
- 单一训练种子，只在 MNIST 上验证。
- 延迟：五层依次计算，每层 16 个时钟另加一级阈值比较，共约 80 个时钟。

## 来源

训练：`cpsnn/experiments/train_gate_lenet5.py`，15 个 epoch，前 12 个温度退火，后 3 个直通梯度硬微调，
Adam 学习率 0.02，门 logits 初始标准差 0.3，约 90 秒。真实权重参照：同脚本加 `--float`。
方法、对照实验与先验工作见 `../docs/stage8_gate_networks.md`。MNIST 数据集来自 LeCun、Cortes 与 Burges。
