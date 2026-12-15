# completed_cpsnn_mlp：无权重共享源门网络，MNIST 两层 MLP，4 位 de Bruijn 序列

一个已完成、可独立复核的随机计算神经网络。它没有权重：784→256→10 的 203,264 条突触，每条是 16 种双输入逻辑门中的一个，
由一个 4 位门编号表示。一个输入是激活比特流，另一个是与激活共用同一状态的随机源比特。每层 16 个时钟。

## 结果（MNIST 测试集 10,000 张）

| 项目 | 数值 |
|---|---|
| 比特级推理精度，de Bruijn 序列，L = 16 | **97.47%** |
| 浮点解析精度（同一组门） | 97.40% |
| 参照：普通 4 位 LFSR，L = 16（缺全零状态） | 95.18% |
| 参照：同结构、8 位真实权重的随机计算网络（浮点） | 97.81% |

独立参考模型从原始像素出发逐位复核了本目录存储的全部数据，不一致为 0：

| 数据 | 复核的值 | 不一致 |
|---|---|---|
| 输入电平 m0 | 7,840,000 | 0 |
| 输入比特流 X_i(t) | 125,440,000 | 0 |
| 第一层逐时钟 APC | 40,960,000 | 0 |
| 第一层计数 c0 | 2,560,000 | 0 |
| 隐层电平 m1 | 2,560,000 | 0 |
| 隐层比特流 | 40,960,000 | 0 |
| 输出层逐时钟 APC | 1,600,000 | 0 |
| 输出层计数 c1 | 100,000 | 0 |
| 预测 | 10,000 | 0 |
| 前 10 张图第一层每条突触每个时钟的输出比特 | 32,112,640 | 0 |
| 前 10 张图输出层每条突触每个时钟的输出比特 | 409,600 | 0 |

生成数据的 PyTorch 逐门模拟器还与整数闭式模型逐一核对过每个计数（见 `../docs/stage8_gate_networks.md` 第 3c、3d 节）。

## 硬件模型

每层、每个样本 16 个时钟，t = 0..15：

| 部件 | 规则 |
|---|---|
| 序列 | s(t)：4 位 de Bruijn 序列，LFSR x⁴+x+1 加一个或非门补全零状态，复位值 1 |
| 状态顺序 | 1 3 7 15 14 13 10 5 11 6 12 9 2 4 8 0，每个状态恰好一次 |
| 随机源 | R(t) = [s(t) < 8] = s(t) 最高位取反，即一个反相器 |
| 输入量化 | m0 = #{k ∈ 0..15 : 255·(2k+1) < 32·pixel}，pixel 为原始 8 位像素，m0 ∈ 0..16 |
| B2S | X_i(t) = [s(t) < m_i] |
| 突触 | z_ij(t) = 真值表[门编号_ij][2·X_i(t) + R(t)] |
| APC | 精确计数：c_j = 对 16 个时钟和扇入求和 z_ij(t)，第一层最大 12,544 |
| 隐层神经元 | m_j = #{k : c_j ≥ T_jk}（dir=+1）或 #{k : c_j ≤ T_jk}（dir=−1），每个神经元 16 个阈值 |
| 读出 | 预测 = argmax_j c_j，并列时取最小序号 |

隐层阈值由训练得到的 BatchNorm、tanh 和下一层的输入量化折叠而成，推理时只有整数比较。
对共享源网络而言，任何取遍全部 16 个状态的序列（包括普通 4 位计数器）都给出完全相同的计数；这里按要求用 de Bruijn 序列。

最常用的门（全部突触中的比例）：XOR 即 |x|−1 占 9.3%，XNOR 即 1−|x| 占 9.2%，Y 即 0 占 7.0%，TRUE 占 6.9%，
¬Y 占 6.8%，FALSE 占 6.8%，X∧¬Y 即 ReLU(x)−1 占 5.6%，OR 即 ReLU(x) 占 5.5%。完整统计见 `model/network.json`。

## 目录

```
model/
  network.json               全部硬件规则、序列、16 个门的编号/真值表/对应函数/使用比例、精度、训练来源
  layer0_gates.hex           256 行（输出神经元 j）× 784 个十六进制字符（输入 i，像素按行优先），每字符一个门编号
  layer1_gates.hex           10 行 × 256 个字符
  layer0_thresholds.csv      neuron, dir, T1..T16
  debruijn_sequence.csv      clock, state, 二进制, R
  checkpoint.pt              训练得到的 PyTorch 参数（门 logits、BatchNorm），用于复现
data/
  mnist_test_raw.npz         pixels (10000, 784) uint8, labels (10000,) uint8   —— MNIST 测试集原图
  golden_bitlevel_L16.npz    全部 10,000 张图的比特级数据，见下表
  synapse_trace_first10_L16.npz  前 10 张图每条突触每个时钟的输出比特
reference/
  cpsnn_mlp_ref.py           只依赖 numpy 的比特级参考模型，读取 model/
  verify.py                  从原图重算并逐位核对 data/ 中的一切
rtl/
  debruijn4.v                de Bruijn 发生器（输出 state 与 r_bit）
  tb_debruijn4.v             自检测试平台；sim.log 为通过的仿真记录，synth.log 为 yosys 综合日志
results/
  build_report.json          构建时的精度、门使用统计、文件大小
  verify_report.txt          verify.py 的输出
```

`golden_bitlevel_L16.npz` 的数组：

| 名称 | 形状 | 类型 | 含义 |
|---|---|---|---|
| label | (10000,) | uint8 | 真实标签 |
| seq, r_bits | (16,) | uint8 | s(t) 与 R(t) |
| m0 | (10000, 784) | uint8 | 输入电平 0..16 |
| x_bits | (10000, 784, 2) | uint8 | 输入比特流 X_i(t)，按时钟打包 |
| apc0 | (10000, 16, 256) | uint16 | 第一层每个时钟的 APC 输出 |
| c0 | (10000, 256) | uint16 | 第一层 16 个时钟的总计数 |
| m1 | (10000, 256) | uint8 | 隐层电平 0..16 |
| h_bits | (10000, 256, 2) | uint8 | 隐层比特流，按时钟打包 |
| apc1 | (10000, 16, 10) | uint16 | 输出层每个时钟的 APC 输出 |
| c1 | (10000, 10) | uint16 | 输出层总计数 |
| pred | (10000,) | uint8 | 预测 |

打包的比特用 `np.unpackbits(a, axis=-1, count=N, bitorder="big")` 展开：x_bits、h_bits 取 N=16，得到 t = 0..15。
突触轨迹中 z0 形状 (10, 16, 256, 98)，按输入维打包，取 N=784 得到 (图, 时钟, 输出神经元, 输入)；z1 形状 (10, 16, 10, 32)，取 N=256。

## 使用

```bash
cd reference && python verify.py
```

只需要 numpy，全部 1 万张约 30 秒。`--n 500` 只核对前 500 张。作为库使用：

```python
from cpsnn_mlp_ref import load_model, infer
net = load_model()
out = infer(net, pixels)        # pixels: (B, 784) 原始 uint8；out["pred"]、out["apc0"]、out["x_bits"] ...
```

de Bruijn 发生器的仿真：

```bash
cd rtl && iverilog -g2012 -o tb.vvp tb_debruijn4.v debruijn4.v && vvp tb.vvp
```

yosys 综合结果：4 个触发器、2 个 NOR、1 个 NOT、1 个 XNOR，共 8 个单元。

重新构建本目录（在 `cpsnn/` 下执行；目标子目录已存在时会拒绝覆盖）：

```bash
.venv/bin/python experiments/build_completed_mlp.py
```

## 限定条件

- 这是行为级硬件模型上的精确结果，不是整个网络的 RTL；只有序列发生器做了 RTL 与综合。
- 结论依赖三个前提：APC 为精确计数器；隐层按 16 个阈值做比较；输入量化规则与上表一致。
- 阈值是针对 L = 16 折叠的；换其他长度需重新导出。
- 单一训练种子，只在 MNIST 两层 MLP 上验证。
- 延迟：每层 16 个时钟，另加神经元阈值比较一级，两层约 32 个时钟加两级比较。

## 来源

训练：`cpsnn/experiments/train_gates.py --source shr --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02`（温度退火 7 个 epoch，
随后 3 个 epoch 直通梯度硬微调）。方法、对照实验与先验工作见 `../docs/stage8_gate_networks.md`。
MNIST 数据集来自 LeCun、Cortes 与 Burges。
