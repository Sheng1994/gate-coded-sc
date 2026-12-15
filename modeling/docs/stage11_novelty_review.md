# Stage 11 — 文献新颖性检索（提前执行）

执行时间：项目 Stage 5 结束后立即提前执行，因为 Stage 1/3 的多项结论需要在被当作贡献之前核实。
方法：自动文献检索 + **对最关键的一篇由我本人逐页阅读原文核实**。

---

## A. 结论：核心机制已于 2013 年发表

**Alaghi & Hayes, "Exploiting Correlation in Stochastic Circuit Design", IEEE ICCD 2013, pp. 39–46, DOI 10.1109/ICCD.2013.6657023**
（PDF: https://homes.cs.washington.edu/~armin/ICCD_2013.pdf）

我逐页核对了该文前 5 页，确认它已经包含本项目 Stage 1 的**全部**核心内容：

| 本项目的表述 | 该论文中的位置 | 一致程度 |
|---|---|---|
| 归一化相关参数 c ∈ [−1,1]，分段定义，分母分别为 min(px,py)−px·py 与 px·py−max(px+py−1,0) | **Definition 1 / Eq. (1)**，名为 SCC | **逐字相同**。我们的 c 就是 SCC，不是"等价于某种 SCC"，是同一个定义。 |
| q(c) 为独立点与 Fréchet 端点的凸组合；任意 c 下门输出是 c=0 与 c=±1 两列的凸组合 | **Eq. (3)** | **完全相同**，包括正负两个分支的写法。 |
| 联合分布四个元素 (P00,P01,P10,P11) 在 c=0,−1,+1 下的闭式 | **Table II**（PTM 元素 i0..i3 的三列） | 完全相同。由此表可一行推出全部 16 个门，无需额外工作。 |
| AND 的三个 t-norm：product / min / max(px+py−1,0) | 正文中对 AND 的 F0, F−1, F+1 明确列出 | 完全相同。 |
| 相关 XOR 给出绝对差 \|px−py\| | **Figure 4** 及其正文 | 完全相同。 |
| MUX 混合共享 RNG 与独立 RNG，选择概率 α=\|c\|，符号决定是否反相 | **Figure 7**："Generating SNs with a specified SCC"，含 3 个 RNG、比较器、以 SCC_sign 与 SCC_magn 为选择信号的 MUX | **就是我们的生成器电路**，包括用符号位与幅度位分别控制的结构。 |
| 把相关性当作连续可优化变量，与门的真值表联合优化 | **Figure 8, CCC 算法 Step 3**：调整 t_k 与 SCC 使误差最小 | 已经在做联合优化，只是用 L2 函数拟合而非反向传播。 |

另外该文引用 Parker & McCluskey (IEEE Trans. Computers, 1975) 作为多线性表示的更早来源。

---

## B. 逐条判定

### Claim 1（16 门仿射表 + 三态算子表）—— **已发表**
Alaghi & Hayes 2013 的 Eq. (3) + Table II 已给出全部所需内容；
本项目做的是把它改写到 bipolar 坐标并把 16 行列全。**这是整理工作，不是新颖性。**
Frasser 等人的 TNNLS 基线论文把它复述为其 Eq. (2)。
补充：Parhi, Riedel & Parhi (ICCD 2015) 进一步给出了**方差**的闭式，这是我们目前没有的。

"三大 t-norm" 的观察也不是发现：min 与 max(a+b−1,0) 就是 Fréchet–Hoeffding 上下界，
product 是独立 copula；SCC = +1/0/−1 就是 comonotone / independent / countermonotone 三分。

### Claim 2（可训练的逐突触相关性）—— **直接扩展；三个组成部分各自已发表**
1. 函数形式 Φ 是 **Fréchet copula 族** C = αM + (1−α−β)Π + βW（Fréchet, 1958），令 α=max(c,0), β=max(−c,0)。
2. 硬件是 **Alaghi & Hayes 2013 Figure 7**，我已亲自核实。
3. 用梯度下降学习依赖参数在 SC 之外已有：参数化 Schweizer–Sklar / Frank t-norm 族的梯度学习
   （arXiv:1907.11468, Applied Intelligence 2023）、可学习 copula 参数的可微网络（arXiv:2505.22997）。

检索未找到"在 SC 神经网络中把 SCC 作为逐突触参数用 SGD 训练"的论文。
但这是三块已发表工作的直接组合，且 CCC 算法本身已在连续优化 SCC。
审稿人若熟悉 ICCD 2013，会判定为扩展而非发现。

### Claim 3（约化定理）—— **可能新颖，但证据很弱，且它是一个否定性结果**
代数已独立验证正确。检索未在 SC、模糊逻辑、copula 文献中找到该命题的表述，
但它只是"|x| ≥ |w| ⇒ |x±w| = sign(x)(x±w)"这一步的直接推论，
完全可能作为某篇 copula 分析中未加评论的中间步骤出现。**"没找到"在这里不构成新颖性证据。**

### Claim 4（Boolean 算子的可微选择 + 低秩相关性）—— **两半都已发表**
- 逐单元对 16 个二输入门做松弛并端到端反向传播学习，正是
  **Petersen et al., "Deep Differentiable Logic Gate Networks", NeurIPS 2022**（其 Table 1、Eq. 2，推理时取 argmax）。
  **Gumbel 变体也已发表**（Kim, IEEE Access 11:122488, 2023；arXiv:2506.07500）。卷积版见 arXiv:2411.04732。
  Petersen 的补充材料 D 甚至已经讨论用 min / Łukasiewicz / Hamacher t-norm 替换松弛，
  这正是我们"在非独立相关态下做 difflogic"的那一步。
- N×N SC 相关性矩阵与其块对角结构：**Hoffend & Hayes (2021)**。
  可实现性计数：Liu, Parhi, Riedel & Parhi (Asilomar 2017)，N 条流需 N 个边缘加 2^N−N−1 个相关系数。
  共享 RNG 降秩是标准做法：Frasser 的 TNNLS 架构本身就是 K=2 的 latent-RNG 设计。
  Bernoulli 相关矩阵可行性属经典统计（correlation/CUT polytope、dichotomized Gaussian）。

---

## C. 对项目的影响

原贡献清单需要大幅重写：

| 原定贡献 | 判定 |
|---|---|
| C1 相关性作为可训练自由度 | 组合式扩展；且 Stage 5 实验与约化定理都表明它在标准设置下收益为零 |
| C2 同一 primitive 通过联合统计实现一族算子 | **已发表（ICCD 2013）**，不能作为贡献 |
| C3 value + correlation 双通道表示 | 未验证，且需与 Hoffend & Hayes 的相关矩阵分析区分 |
| C4 低秩 latent RNG 架构 | 已发表（Hoffend & Hayes 2021；Frasser 的 K=2 架构） |
| C5 hardware-aware correlation training | 前提不成立时价值有限 |
| C6 correlation propagation / realizability | Hoffend & Hayes 已做传播分析；可实现性属经典统计 |

**仅存的可辩护定位**：一篇否定性/限制性的实证与理论短文——
"把 SCC 变成可训练的逐突触参数（这是 ICCD 2013 的生成器加上反向传播），
在 MNIST 上它不带来收益；原因是一个精确的约化定理，
它说明当 |w| 小于 |x| 时相关性突触恒等于一个普通 MAC 加一个线性项。"
这类"我们试了这个显然的组合，并解释了它为什么不work"的论文是有价值的，但不是原计划的框架性贡献。

---

## D. 未能核实的部分

- Frasser 等人 TNNLS 最终版为付费墙，检索使用的是 arXiv 预印本（arXiv:2006.12439），
  因此关于最终版页码级的引用需再确认。确认信息：IEEE TNNLS 34(12):10408–10418, 2023, DOI 10.1109/TNNLS.2022.3166799。
- 约化定理是否作为未加评论的中间步骤出现在某篇 copula 文献中，无法排除。
- Alaghi & Hayes Table II 的部分数学符号在自动提取时丢失，但我通过页面图像核对了结构与 min/max 形式。

---

## E. 下一步建议

1. **立即停止把 Stage 1 的 16 门表当作贡献**，改为"背景/预备"章节并引用 ICCD 2013。
2. 把项目重心移到约化定理及其设计推论（|w| = O(1) 才有意义），这是目前唯一可能新颖且可辩护的部分。
3. 正在跑的 w_scale=1 对照是检验该推论的关键实验：
   - 若在 |w|=O(1) 区相关性确有收益 → 论文变成"何时相关性有用"的正面结果，仍需与 difflogic 划清界限；
   - 若仍无收益 → 论文是纯否定性结果，价值在于为该方向画一条止损线。
4. 若要继续找正面贡献，应避开已被覆盖的方向（门选择 NAS、低秩相关矩阵），
   考虑尚未被触及的：higher-order（三阶以上）相关性作为神经表示，以及相关性在**有限比特流长度**下的
   方差收益（Stage 1 已观测到 c=+1 使单突触估计 std 从 0.249 降到 0.147；
   Parhi/Riedel/Parhi 2015 给了方差闭式，可直接引用并在网络层面检验）。
