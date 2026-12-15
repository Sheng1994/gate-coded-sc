# FP32 LeNet-5 → CPC（硬门）LeNet-5：训练后转换的设计说明

代码：`conversion/`（`gate_dictionary.py`、`lenet.py`、`fp_hooks.py`、`weight_mapping.py`、`layer_reconstruction.py`、
`activation_calibration.py`、`activation_stats.py`），脚本：`experiments/analyze_lenet_gate_dictionary.py`、
`convert_fp_lenet_to_cpc.py`、`eval_converted_lenet.py`、`finetune_converted_lenet.py`、`run_lenet_conversion.sh`、
`summarize_lenet_conversion.py`，测试：`tests/test_conversion.py`。CPC 运算机制、L、随机源都没有改动：转换的产物就是一个
普通的 `GateLeNet5` 状态（门 + 折叠后的 BN），经 `export_lenet5()` 导出为门编号与整数阈值，和从头训练的门网络走完全相同的
exact / 部署路径。

## 1. 逐层对应

FP 教师是 `models/gate_conv.py` 的 `FloatLeNet5`（`results/lenet5/mnist_float_lenet5_s0.pt`，MNIST 测试集 99.13%），
CPC 网络是同一文件的 `GateLeNet5`。两者是同一个（非标准的）LeNet-5，逐层一一对应，没有结构差异：

| 层 | FP 层 | FP 形状 | CPC 层 | CPC 形状 | 扇入 | 之后 |
|---|---|---|---|---|---|---|
| C1 | `c1` Conv2d(1,6,5)+bias | 1×32×32 → 6×28×28 | `c1` GateConv2d | 同 | 25 | BN → tanh → 2×2 max-pool |
| C3 | `c3` Conv2d(6,16,5)+bias | 6×14×14 → 16×10×10 | `c3` GateConv2d | 同 | 150 | BN → tanh → 2×2 max-pool |
| C5 | `c5` Conv2d(16,120,5)+bias | 16×5×5 → 120 | `c5` GateConv2d | 同 | 400 | BN → tanh |
| F6 | `f6` Linear(120,84)+bias | 120 → 84 | `f6` GateLinear | 同 | 120 | BN → tanh |
| OUT | `fo` Linear(84,10)+bias | 84 → 10 | `fo` GateLinear | 同 | 84 | FP：logits；CPC：计数 argmax |

与经典 LeNet-5 的差异（两边相同）：tanh 前有 BN；C3 是全连接的通道组合而非原文的部分连接表；池化是 max-pool；28×28 输入
先填充到 32×32。

## 2. 激活编码

* 输入：像素 p ∈ 0..255 → FP 值 x = 2p/255 − 1；CPC 电平 m0 = #{k ∈ 0..15 : 255(2k+1) < 32p}，即对 (1+x)/2 按
  (k+½)/16 网格取整。`convert_fp_lenet_to_cpc.py` 每次运行都断言两种写法在全部测试图像上一致。
* 隐层：FP 为 tanh(z) ∈ (−1,1) 连续值；CPC 为 17 级电平 m = Q17(tanh(z))，由 BN + tanh + 下一层 B2S 折叠成每通道 16 个
  整数阈值，推理时只有比较。
* 电平所代表的双极值 x(m) = 2m/16 − 1：**电平 0 = −1，电平 8 = 0，电平 16 = +1**。FP 的 0 对应 CPC 的电平 8（半数时钟为 1
  的比特流），与计划中的假设一致。
* 可选的激活范围 a_l（`--act_calib`）：m = Q17(clamp(tanh(z)/a_l, −1, 1))，向后传递 a_l·x(m)。a_l = 1 就是现有映射；
  a_l ≠ 1 只改变阈值（重新折叠），下一层按权重 w·a_l 映射，硬件不增加任何东西。

## 3. 门表示

`experiments/analyze_lenet_gate_dictionary.py` 从现有的五种实现（整数闭式 `run_closed`、逐时钟 `run_bit`（de Bruijn 全部
16 个起点、计数器、随机置换）、独立 numpy 参考模型（从原始像素出发）、训练用的浮点解析 `GateLinear`、三值闭式）读出
16×17 的单突触响应表，五者逐位一致（`results/lenet_conversion/gate_dictionary.json`）。结论：

* 单突触在 16 个时钟里贡献的双极值 φ_k(m) = c_k + α_k·min(x,0) + β_k·max(x,0)，α, β, c ∈ {−1, 0, +1}；
* 16 个门给出 15 个不同函数（Y 与 ¬Y 都是常数 0）；9 种 (α, β) 组合全部可达；函数空间秩为 3（去掉常数后为 2）；
* 所以每条突触是作用在 (x⁻, x⁺) 上的“两段三值权重”，**幅值只有 0 或 1**。FP 权重的大小只能通过每个输出通道一个尺度
  s_j 表达：y_j ≈ s_j·u_j + t_j，u_j = Σ_i φ_{k_ji}(m_i)。这就是不能把门当成 INT4 权重的原因：它是带通道尺度的三值量化，
  外加“只对正半轴/负半轴取值”的四种半段门（AND、OR、NOR、NAND 等）和常数偏置。

## 4. 池化

FP：tanh 之后 2×2 max-pool；CPC：4 个 B2S 比特的 OR。同层所有比特流共用 s(t)，OR 精确等于 [s(t) < max m]，而 Q17 单调，
所以“先量化后取 max”与“先取 max 后量化”相同，池化是精确对应的，不引入误差。

## 5. 填充

FP 在 `forward` 中对输入用 **−1** 填充（`F.pad(x, (2,2,2,2), value=-1.0)`，已从教师的 hook 数据核实填充值全为 −1）；
CPC 的 C1 用电平 0（全零比特流，x(0) = −1）填充。两者相同。C3、C5 两边都没有填充。因此不存在“FP 零填充 ↔ 电平 8”
的错位，本项目不需要 warning；若将来换成用 0 填充的 FP 网络，CPC 侧必须改为电平 8，否则边界位置会有 ±1 的系统偏差。

## 6. 偏置与 BN

* C1–F6：FP 卷积/全连接偏置与门常数项 c_k 的和一起并入 t_j；s_j、t_j 与 FP 的 BN 合并为一个作用在 u 上的 BN
  （eps = 0，均值 0，方差 1，weight = γ s/σ，bias = γ(t − μ)/σ + β），再由现有的 `export_lenet5()` 折叠成整数阈值；
  s_j < 0 时自动成为递减型神经元（dir = −1）。**通道尺度与偏置在硬件中完全免费。**
* OUT：没有 BN，读出是计数的 argmax，只有一个所有类别共用的正尺度（`LogitScale`）和共用偏置不改变 argmax。
  逐类尺度或逐类偏置不可部署，因此 OUT 的尺度被约束为共用；FP 的逐类偏置（|b| ≤ 0.14，logit 标准差约 5）只能由门的常数项
  近似。把教师的 OUT 偏置直接置零，FP 精度 99.13% → 99.12%，影响可以忽略。

## 7. 输出尺度

见上：OUT 的 s 为共用正数，折进 `LogitScale`，不影响预测；其余层的 s_j、t_j 折进阈值。

## 8. 精确推理路径与一致性检查

1. `ConvertedLeNet.forward(quant="all")`：浮点仿真（门模块的解析前向 + 折叠 BN + tanh + Q17），即 hard-q；
2. `export_cfg()` → `export_lenet5()`：门编号与整数阈值（a_l ≠ 1 时用 `fold_thresholds` 重新折叠）；
3. exact：`run_closed`，整数多重集闭式；
4. deploy：`run_bit`，逐时钟 B2S 比较器、4 输入 OR 池化、每条突触查自己的 4 位真值表、精确 APC、阈值神经元，4 位 de Bruijn
   序列；
5. 可选：`eval_converted_lenet.py --export_dir … --deploy ref` 导出为 `completed_cpsnn_lenet5/model` 的文件格式，再用独立
   numpy 参考模型从原始像素重算（板上 golden 的来源；`lenet_hardware/tools/pack_model.py` 可直接打包这些文件）。

每次转换都在全部 1 万张测试图像上比对：exact 与 deploy 的每个计数与电平；hard-q 的各层输入电平、OUT 计数与预测与 exact。

## 9. 转换方法

逐层顺序 C1 → OUT。第 l 层的输入电平取自**已经转换的前 l−1 层**（顺序校准，上游误差得到补偿），目标是 FP 教师在自己的
连续输入上的 BN 前输出 Y_l。校准图像取自训练集（固定置换的前 N 张），不加载标签。

| 方法 | 门的选择 | 尺度 |
|---|---|---|
| nearest（B0/B） | 均匀先验下 Σ_m [w x(m) − s φ_k(m)]²，免数据 | s = 1（B0）或每层一个，按同一目标 Lloyd 迭代（B）；t 取先验下的均值 |
| activation-aware（C） | Var_P[w x − s φ_k]，P 为该突触输入的 17 级直方图（默认按输入通道） | 每层一个 s；t 由校准数据的均值确定 |
| + channel scale（D） | 同上 | 每通道 s_j = ⟨Y−Ȳ, Z−Z̄⟩/‖Z−Z̄‖²，与门重映射交替 `--scale_iters` 次，取输出误差最小的一次 |
| layer recon（E） | 从 D 出发，直接最小化 ‖Y − sZ − t‖²：每轮对所有突触的全部 16 个门求精确增益（只依赖 17 级直方图与残差按电平的和），每通道应用增益最大的 `--candidate_fraction` 部分；若该通道误差反而上升则退回只做最优单步 | 每轮后闭式重拟合 s、t |
| + act calib（F） | 同 E，另对每个隐层边界网格搜索 a_l，使量化在教师下一层（BN 后）造成的误差最小 | 同 E |
| soft recon（G/H） | 从 E 出发，每条突触 16 个 logits、软门 Σ p_k φ_k、τ 退火，loss = 归一化输出 MSE + λ·mean(1 − max p)，只训练 logits 与 s、t；最后 argmax 变硬门并重拟合 s、t | 同 E |

只训练门 logits、通道尺度/偏置（= 折叠后的 BN 仿射）和读出尺度；学生网络中不存在任何 FP 卷积权重。

中心化代价（C、D、E 的初始化）的理由：t_j 在硬件中免费，每条突触的常数误差最后都会被 t_j 吸收，所以只有误差的方差重要。
OUT 的偏置不免费，因此 OUT 用非中心化代价。

## 10. 输出的精度口径

| 名称 | 含义 |
|---|---|
| FP32 | 教师，连续激活 |
| FP32 act-q | 教师，输入与激活放到 17 级（只有激活量化误差） |
| mapped-soft | 软重建后的软门混合，连续激活（仅 soft recon；不可部署，只作参考） |
| hard | 硬门，连续激活（只有门表示误差） |
| hard-q | 硬门 + 17 级输入与激活，浮点仿真 |
| exact | 导出的门与整数阈值，整数闭式 |
| deploy | 导出的门与整数阈值，逐时钟硬件模型，de Bruijn 序列 |

最终结论只看 hard-q / exact / deploy。
