# 同行对比：随机计算神经网络 / XC7Z020 / 常规加速器（2026-09-13 文献调研）

用途：选定论文里要报告的"网络 + 数据集"组合与指标，找齐可以逐行对比的同行。YOLO 在 7020 上的同行见 `yolo_zynq7020_peers.md`，本文不重复。

**来源标记**
- F：读过全文。
- A：只读到摘要。
- S：转引自其他论文的对比表，括号内注明出处。
- n/r：原文未报告。
- "推算"：我根据原文数字换算得到，不是原文值。

**检索限制**
- IEEE Xplore、ScienceDirect、ResearchGate、Springer、PeerJ 和 MDPI 网页都拒绝访问。MDPI 的 PDF 改从 mdpi-res.com 取得。
- 只读到摘要的 IEEE 论文，数字来自其他论文的对比表。
- 没有覆盖 CNKI 和万方。

## 0. 结论

1. **随机计算神经网络（SC-NN）最常见的组合是 LeNet-5 / MNIST**：35 篇里有 10 篇，而且有板测结果的 FPGA 同行几乎都在这一组。
   - 在 XC7Z020 上的 SC 同行只找到 1 篇：Muthappa et al., ICCD'20。
   - 我们的 LeNet-5 在同一颗芯片上，精度 98.96% 对它的 98.13%，吞吐 24,060 对 170 img/s，LUT 26.2k 对 28k，DSP 都是 0。
2. **CIFAR-10 上 SC 同行用 VGG-16 和 CNN-4，全部是 ASIC 仿真，没有 FPGA 板测。**
   - 最强的是 GEO：VGG-16 88.7%，28 nm 仿真。
   - 我们转换得到的 VGG16：1 万张测试集 91.35%，板上 1,000 张 91.60% 且逐位一致，85.38 img/s。
   - 在检索范围内，这是唯一板测的 VGG-16 级 SC 或逻辑门网络。
3. **在 7020 上所有 CIFAR-10 分类器里，我们的精度最高**，此前最高是 88.8%（Zhao'17，BNN）。
   - 但吞吐落后于二值数据流设计：FBNA 520.8 fps；FINN-R 的 CNV 推算约 2.9k fps。
   - 论文里要主动解释这个差距：VGG16 的计算量约为 CNV 的 5 倍，而且我们的设计是时分复用。
4. **7020 上找不到任何做逻辑门网络或 LUT 网络的工作**：LogicNets、DWN、LUTNet、ConvDiffLogic 都在更大的芯片上。
5. **MLPerf Tiny 图像分类（IC）是唯一在同一颗 xc7z020 上有公开数据的基准。**
   - Pynq-Z2 上的 hls4ml 和 FINN 两套设计，延迟、能耗、资源、板上精度四项都有。
   - 这是最能直接对比的补充任务，但参考模型 ResNet-8 有残差相加，现有引擎不支持。见第 7 节。
6. **我们缺功耗和能耗数据。** 几乎所有同行都报 W、img/J 或 µJ/推理，我们目前一个都没有测。这是补数据时优先级最高的一项。

## 1. 我们自己的对照行（全部来自仓库，板上 = MicroZed 7020，xc7z020clg400-1）

| 网络 / 数据集 | 精度（FP 基线） | 位流 | 时钟 | 吞吐 | LUT / FF / BRAM36 / DSP | 功耗 | 板上核验 | 来源 |
|---|---|---|---|---|---|---|---|---|
| MLP 784-256-10 / MNIST（门网络，训练） | 97.47%（8 位权重 SC 基线 97.81%） | L = 16 | — | 未上板 | — | — | 仅数值参考模型 | `completed_cpsnn_mlp/` |
| LeNet-5 / MNIST（门网络，训练） | **98.96%**（同结构实数权重 99.13%） | L = 16 | 100 MHz | **24,060 img/s** 端到端；加速器忙时 41.4 µs/张 | 26,167 / 46,633 / 24 / **0** | 未测 | 1 万张，与 golden 0 差异 | `lenet_hardware/artifacts/reports/microzed_lenet_f100_v1_20260911_1840` |
| LeNet-5 / MNIST（免训练转换，独立源） | 98.86%（FP 99.00% 为转换上限） | L = 16 | — | 未上板 | — | — | 数值 / 整数 / 逐拍一致 | `results/lenet_conversion/streams/summary.md` |
| VGG16（门网络，训练）/ CIFAR-10 | 80.10%（FP tanh-BN 84.27%） | L = 16 | 100 MHz | 66.2 img/s | 31,452 / – / – / 0 | 未测 | 1,000 张，0 差异 | `vgg_hardware` v1 |
| **VGG16-BN（免训练转换）/ CIFAR-10** | **91.35%**（1 万张；FP32 93.63%） | L = 16 | **142.9 MHz** | **85.38 img/s** | 20,756 / 51,095 / 92 / **0** | 未测 | 1,000 张 91.60%，0 差异 | commit 16a2c4d；`conversion_design_vgg16.md` |
| YOLOv3-tiny 416 / COCO val2017 | AP50 3.02（FP 37.09，17 电平上限 29.87） | L = 16 | — | 未上板（计划约 9.5 fps） | — | — | 数值一致 | `conversion_design_yolov3_tiny.md` |

**推算的等效运算**（FP 网络 MAC 数 × 2 × 吞吐）

| 网络 | MAC / 张 | 吞吐 | 等效运算 | img/s/MHz |
|---|---|---|---|---|
| LeNet-5 | 约 0.416 M | 24,060 img/s | 约 20 GOPS | 240.6 |
| VGG16-CIFAR | 约 0.314 G | 85.38 img/s | 约 53.6 GOPS | 0.60 |

MAC 数是按网络结构逐层手算的，写进论文前要用脚本复核。

## 2. 随机计算神经网络同行（精选；35 篇完整清单见第 8 节）

### 2.1 MNIST（LeNet-5 / MLP）：可以逐行对比的 FPGA 板测同行

| 工作 | 网络 | 位宽 / 位流 | 软件 → 硬件精度 | FPGA、时钟 | 吞吐 | 功耗 / 能效 | 资源 | 来源 |
|---|---|---|---|---|---|---|---|---|
| **Muthappa, Neugebauer, Polian, Hayes, ICCD 2020**，10.1109/ICCD50377.2020.00064 | LeNet-5 | 9 / 9 位 | 98.67 → **98.13%** | **XC7Z020**，60 MHz | 170 img/s | 3.7 W，46 img/J | 28K LUT，0 DSP，1.7 Mbit | A + S（Frasser'24 表 3/4） |
| Frasser et al., TNNLS 2022，10.1109/TNNLS.2022.3166799 | LeNet-5，全并行 | 8 位（255 周期） | 98.6 → 97.6% | Arria 10 GX1150，150 MHz | 294.1 k img/s | 21 W，14 k img/J | 343.4K ALM，0 DSP，0 BRAM | F（arXiv 2006.12439） |
| Frasser et al., Electronics 13:2846, 2024，10.3390/electronics13142846 | LeNet-5（与上一行同一硬件） | 8 / 6 位 | 98.98 → 98.97%（8 位）；97.64%（6 位） | Arria 10，150 MHz | 1.19 M img/s（6 位） | 4.9 W，243 k img/J | 318K ALM | F |
| Y.Y. Lee et al., Research 2024，10.34133/research.0307 | 2 conv + 1 FC | 8 位（256 周期） | 98.36 → 98.22% | Kintex-7 XC7K325T，110 MHz | 429.7 k img/s（Frasser'24 记为 1.72 M，对应 64 周期提前终止的配置） | 6.757 W，15.72 µJ/img | 153,151 LUT，0 DSP，0 BRAM | F |
| Ardakani et al., TVLSI 2017，10.1109/TVLSI.2017.2654298 | MLP 784-100-200-10 | 256 / 1024 | 错误率 2.33%（L=256；FP 2.29%） | Virtex-7 | 1.705 µs（L=256） | n/r | 1,013,002 LUT（L=256） | F |
| Nobari &amp; Jahanirad, Appl. Soft Comput. 2023，10.1016/j.asoc.2023.110166 | SC-MLP | 1024 / 256 | 损失 1.48–2.24% | XC7V2000T，100 MHz | 16.3–65.4 k img/s | 0.798 W | 19.3k–14.9k LUT | A + S（Lee'24） |
| ReSCom，arXiv 2606.13560，2026 | SNN 256-256-10 | **16** | 97.71 → 92.80%（LIF） | Artix-7，100 MHz | 7.24 ms/张 | 7 mW，0.05 mJ/张 | 77,848 LUT，60 BRAM | F |
| 参照：fpgaConvNet（二进制实现） | LeNet-5 | 16 位 | — | **XC7Z020**，100 MHz | 0.13 k img/s（7,916 µs） | n/r | 9,682 LUT | S（Frasser arXiv 表 I） |

**这组对比里我们的位置**
- **精度：** 板上 98.96%，高于 Muthappa、Frasser'22 和 Lee'24，只比 Frasser'24 的 8 位版本低 0.01 个点。
- **位流：** 我们是 L = 16，同行是 255–1024 个周期。这是延迟上的主要卖点。
- **与唯一的同芯片同行（Muthappa）比：**
  - 吞吐是它的 141 倍（24,060 对 170 img/s）。
  - 按每 MHz 的吞吐算是 85 倍（240.6 对 2.83 img/s/MHz）。
  - 用的 LUT 相近（26.2k 对 28k）。
- **全并行设计（Frasser、Lee）吞吐更高**，但用的芯片大 6–12 倍。比较时应该用 img/s/kLUT 或 img/J 归一化。
- **拓扑不同：** 我们的 MLP 是 784-256-10，同行 Ardakani 用的是 784-100-200-10。如果要直接对比，需要按它的拓扑补跑一次。

### 2.2 CIFAR-10 / SVHN / ImageNet：同行全部是 ASIC 仿真或流片

| 工作 | 网络 / 数据集 | 位流 | 精度（基线） | 平台 | 吞吐 / 能效 | 来源 |
|---|---|---|---|---|---|---|
| GEO, T. Li et al., DATE 2021，10.23919/DATE51398.2021.9473911 | **VGG-16** / CIFAR-10；CNN-4；VGG-16 / SVHN；LeNet-5 | 16–128，分层配置 | VGG-16 88.7%（8 位定点 90.9%）；CNN-4 80.2%（85.1%）；SVHN 96.0%；LeNet-5 99.3% | 28 nm 综合 | LP 配置：VGG 5.2 k fr/s，797 mW；ULP 配置：CNN-4 14 k fr/s，48 mW | F |
| ACOUSTIC, Romaszkan et al., DATE 2020，10.23919/DATE48585.2020.9116289 | CNN-4、VGG / CIFAR-10；SVHN；LeNet-5 | 128 / 256 | CNN-4 78.0%（位流 256）；LeNet-5 99.3% | ASIC，按 GEO 缩放到 28 nm | VGG 1.3 k fr/s，1160 mW | A + S（GEO） |
| Zhakatayev et al., DAC 2018（符号-幅值 SC），10.1109/DAC.2018.8465807 | CNN-4 / CIFAR-10 | 128 | 80% | ASIC | 延迟比双极性 SC 低约 32 倍 | A + S（GEO） |
| J. Yang, T. Li, Romaszkan, Gupta et al., ASSCC 2022 | 4 层 / 5 层 CNN / CIFAR-10、MNIST | 256 | "与 8 位定点相当" | 65 nm 流片 | 7.96 TOPS/W | F |
| Zhu J. et al., TVLSI 2025，10.1109/TVLSI.2025.3550786 | SC 与二进制混合的脉动阵列 / CIFAR-10 | n/r | 91.9% | 28 nm 综合 | 能效是二进制的 3.4 倍 | A |
| Abdellatef et al., Neurocomputing 2022，10.1016/j.neucom.2021.10.105 | ResNet-20 / CIFAR-10 | n/r | 86.5% | FPGA 原型（型号 n/r） | n/r | A |
| Sim &amp; Lee, Frontiers in Neuroscience 2020，10.3389/fnins.2020.543472 | AlexNet / ImageNet（top-5） | 可变 | 79.99%（FP 80.70%） | ASIC 综合 | — | F |
| **与门网络理论上最接近的同行（三值网络，SC 排序网络）** | | | | | | |
| Y. Zhang et al., DATE 2020，10.23919/DATE48585.2020.9116390 | 三值网络 | 并行位流 + 双调排序网络 | n/r | ASIC | 能效至少是二进制的 2.8 倍 | A |
| Hu Y. et al., IEEE SSCL 2022，10.1109/LSSC.2022.3194954 | 三值网络 / MNIST | 确定性温度计码 | 98.28% | 28 nm 流片 | 198.9 TOPS/W | A + S（arXiv 2401.15332） |

**我们可以宣称的：**
- 在检索范围内，没有 SC-NN 在 FPGA 板上跑过 VGG-16 级网络，而我们有。
- 精度对比：我们 91.35%，GEO 88.7%。但 GEO 是 ASIC 仿真，而且它的 VGG 是 CIFAR 专用的变体，结构可能和我们的不同，写论文前要核对原文。

**不能宣称的：** 目标检测 / COCO 上找到 0 篇 SC 工作。Lee'24 有一个旁支实验：用 SC 做 YOLOv3 车牌识别，AP 下降 20%，作者因此认为 SC 不适合回归类任务。所以论文里只能写"在我们检索范围内首个"。

## 3. XC7Z020 上的分类加速器（非 SC；芯片已核实为 7020）

### 3.1 MNIST

| 工作 | 板卡 | 网络 | W/A | 精度 | 吞吐 / 时钟 | 资源 | 功耗 | 来源 |
|---|---|---|---|---|---|---|---|---|
| FINN-R, Blott et al., ACM TRETS 2018，arXiv 1809.04570 | PYNQ-Z1 | MLP-4（LFC） | W1A1 | 97.69%（FP 98.74%） | 974 GOp/s，100 MHz（推算约 16 万 fps） | 25,358 LUT，220 BRAM18 | 板级 2.5 W | F |
| Kalapothas et al., Information 2022，10.3390/info13060279 | ZedBoard，DPU B1152 | LeNet-5 | INT8 | 98.54% | 1,237.62 fps，90 MHz | 30,074 LUT / 117.5 BRAM / 194 DSP | 系统 4.68 W（空闲 3.84 W） | F |
| Spiker+, Carpegna et al., IEEE TETC 2024，arXiv 2401.01141 | XC7Z020 | SNN 784-128-10 | — | 93.85% | 780 µs/张，100 MHz | 4,314 LUT，18 BRAM | 180 mW，0.14 mJ/张 | F |
| Borras et al., MLPerf Tiny KWS，arXiv 2206.11791 | Pynq-Z2 | FINN MLP / Speech Commands | 3 位 | 82.5% | 0.017 ms | 33,732 LUT，37 BRAM36，1 DSP | 30.9 µJ/次 | F |

### 3.2 CIFAR-10 / SVHN

| 工作 | 板卡 | 网络 | W/A | 精度 | 吞吐 / 时钟 | 资源 | 功耗 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Zhao et al., FPGA'17，10.1145/3020078.3021741 | ZedBoard | 二值 CNN（类 VGG） | 1/1 | 88.8% | 168.4 fps，143 MHz | 46.9 kLUT | 4.7 W | A + S（FracBNN、ELB-NN） |
| FBNA, Guo et al., FPL 2018 | ZC702 | 全二值 CNN | 1/1 | 88.6% | 520.8 fps，722 GOPS | — | 3.3 W | A + S（FracBNN） |
| ReBNet, Ghasemzadeh et al., FCCM 2018，arXiv 1711.01243 | ZC702 | Arch-2 CNN | 1 位 × M 个残差级 | 80.59 / 85.94 / 86.98%（M = 1/2/3）；SVHN 95.46–97.00% | 6k / 3k / 2k 样本/s，200 MHz（Vivado 综合值） | 只有归一化柱状图 | n/r | F |
| FINN-R（同 3.1） | PYNQ-Z1 | CNV-6（类 VGG） | W1A1 | **80.10%**（GTSRB 98.08%，SVHN 94.90%） | 341 GOp/s，100 MHz（推算约 2.9k fps） | 25,770 LUT，242 BRAM18 | 板级 2.25 W | F |
| **Borras et al.，MLPerf Tiny IC**，arXiv 2206.11791 | Pynq-Z2 | FINN CNV | 1/1 | 84.5% | 1.5 ms | 24,502 / 34,354 / 100 / 0 | 2,535 µJ/次（EEMBC 实测） | F |
| 同上 | Pynq-Z2 | hls4ml 5 层 CNN | 8–12 位 | 83.5% | 27.3 ms | 28,544 / 49,215 / 42 / 4 | 44,330 µJ/次 | F |
| SyncNN, Panchapakesan et al., ACM TRETS 2022，10.1145/3514253 | ZedBoard（另有 ZCU104/102） | SNN VGG / CIFAR-10 | 4 / 8 位混合 | 90.98% | fps 只在对数坐标图中给出 | n/r | n/r | F |
| Kalapothas 2022（同 3.1） | ZedBoard，DPU | ResNet-50 / CIFAR-10 | INT8 | n/r | 19.82 fps | 同上 | 系统 4.68 W | F |

**我们的位置：**
- 精度：我们 91.35%（1 万张），高于表中所有 7020 设计，其中最高的是 SyncNN（SNN）90.98% 和 Zhao'17 88.8%。
- 吞吐：我们 85.38 img/s，低于 FBNA 和 FINN，但高于 DPU 上的 ResNet-50。
- 我们训练得到的门 VGG16 精度也是 80.10%，恰好和 FINN-R CNV 相同。

### 3.3 ImageNet（只作量级参照，不建议我们去做）

| 工作 | 网络 | 精度 | 吞吐 | 资源 | 功耗 | 来源 |
|---|---|---|---|---|---|---|
| Angel-Eye, Guo et al., IEEE TCAD 2018 | VGG16，8/8 位 | top-1 67.62% | 卷积层 84.3 GOPS，214 MHz，364 ms/帧 | 29,867 / 35,489 / 85.5 / 190 | 3.5 W | F |
| FILM-QNN, Sun et al., FPGA 2022（PYNQ-Z2） | ResNet-18 / ResNet-50 / MobileNetV2 | 70.47 / 77.25 / 65.67% | 27.8 / 13.3 / 132.3 fps，100 MHz | 41.3k / – / 123 / 208 | 3.5 W | F |
| Mix and Match, Chang et al., HPCA 2021（PYNQ-Z2） | ResNet-18 / MobileNetV2，W4A4 | 70.27 / 65.64% | 21.3 / 120.7 fps | 28.3k / – / 56 / 220 | n/r | S（FILM-QNN 表 5） |
| SqueezeJet, ARC 2018（ZC702） | SqueezeNet v1.1 | top-5 80.29% | 3.0 fps | 20,631 / 30,554 / 134.5 / 186 | 2.275 W（XPE 估算） | F |
| T-DLA, ISVLSI 2019（XC7Z020-CLG484） | ResNet-18，三值 | top-1 65.6% | 20.48 fps，250 MHz | 37,921 / – / 97 / 202 | 2.58 W | A + S（FracBNN） |
| FINN-R（PYNQ-Z1） | DoReFa-Net，W1A2 | top-1 50.3% | 129 GOp/s（推算约 59 fps） | 35,657 LUT | 2.5 W | F |

**不建议做 ImageNet 的原因：**
- 7020 上的对手多，而且都是 4–8 位 CNN。
- 门网络精度风险大：17 电平上限本身就会丢不少精度。
- 权重和激活都得放 DDR。

**参考格式：** 如果以后要做，列可以照 FILM-QNN 表 5：Top-1、频率、kLUT、DSP、BRAM36、功耗、FPS、GOPS、GOPS/kLUT、GOPS/DSP、GOPS/W。

### 3.4 常被误标为 7020 的工作（引用对比表时注意）

| 工作 | 实际芯片 |
|---|---|
| FINN FPGA'17 的 SFC / LFC / CNV-max（CNV 21.9k fps、80.1%） | ZC706（XC7Z045）；7020 上的 FINN 数字要看 FINN-R 的 PYNQ-Z1 行 |
| Qiu FPGA'16、ELB-NN、Winograd（Electronics 2025） | XC7Z045 |
| LUTNet | XCKU115 |
| DWN 的板级数字 | Z-7045 |
| ConvDiffLogic 的 MNIST 部署 | XC7Z045 |
| FracBNN、Synetgy、FINN-R 的 ImageNet 200 fps | ZU3EG |
| ReBNet 的 MNIST 结果 | XC7S50（它的 CIFAR-10 / SVHN 结果在 ZC702 = 7020 上） |
| Toolflows survey 里的"Angel-Eye 187.8 GOPS" | 7045 版本；7020 版本是 84.3 GOPS |

## 4. 常规加速器的基准套件

### 4.1 MLPerf Tiny（Banbury et al., NeurIPS D&amp;B 2021，arXiv 2106.07597，F）

| 任务 | 数据集（输入） | 参考模型 | 质量门槛 | 7020 上的已有提交（Pynq-Z2，v0.7 open division，arXiv 2206.11791） |
|---|---|---|---|---|
| IC | CIFAR-10（32×32） | ResNet-8（3 个 stack，96 KB） | 85% | FINN CNV 84.5% / 1.5 ms / 2,535 µJ；hls4ml 83.5% / 27.3 ms / 44,330 µJ |
| KWS | Speech Commands v2（49×10 MFCC） | DS-CNN | 90% | FINN MLP 82.5% / 0.017 ms / 30.9 µJ |
| AD | ToyADMOS（5×128 mel） | FC 自编码器 | AUC 0.85 | hls4ml AUC 0.83 / 0.019 ms / 30.1 µJ（205 个 DSP） |
| VWW | COCO-2014（96×96） | MobileNetV1-0.25 | 80% | 无 |

**规则要点：**
- 延迟在 batch = 1 下测，跑 5 次取中位数。
- 能耗用 EEMBC EnergyRunner 实测。
- 片上精度只用一个子集：IC 200 张，KWS 1,000 条。
- 我们改动了模型，所以只能算 open division，而且没有正式提交，只能写"MLPerf-Tiny-style, unofficial"。
- 7020 上的四项已有提交都没达到 closed division 的门槛。

**后续版本：** v1.3（2025-09）和 v1.4（2026-07）的公告里没有 7020 上的提交。v1.4 里 Leeds 在 Versal 上跑 IC，达到 1,849.7 IPS。

### 4.2 其他常用模型库与基准

- **FINN / Brevitas：** MNIST 上的 SFC / LFC / TFC，CIFAR-10 上的 CNV（类 VGG-11），ImageNet 上的 MobileNet-v1 W4A4。另有 KWS、UNSW-NB15、RadioML、GTSRB。
- **hls4ml：** 喷注子结构分类 JSC（16 特征、5 类，MLP 64-32-32），SVHN 量化 CNN。
- **MLPerf Inference Edge：** ResNet50 / ImageNet、YOLO11l / COCO 等。对 7020 不现实，只作量级说明。

### 4.3 综述对"标配组合"的归纳

资料来源：Guo et al. TRETS 2019（arXiv 1712.08934，F）、Su et al. Sensors 2023（F）、Yan et al. arXiv 2412.15666（F）。

| 类别 | 标配组合 |
|---|---|
| 通用 CNN 加速器 | ImageNet 上的 AlexNet / VGG16 / ResNet-18/50 / MobileNetV1-V2 |
| 二值 / 低位宽 | MNIST（SFC / LFC）、CIFAR-10（CNV）、SVHN，可选 ImageNet |
| LUT 网络 | JSC、MNIST、UNSW-NB15 |
| 检测 | Tiny-YOLO v2/v3，在 VOC 或 COCO 上报 mAP |

另外，按 Yan 2024 的统计，FPGA 顶会上的 CNN 推理论文在逐年减少。

## 5. 逻辑门 / LUT 网络（FPGA 上的"每突触一个布尔函数"路线）

| 工作 | 数据集 | 代表结果 | 平台 | 来源 |
|---|---|---|---|---|
| DiffLogic, Petersen et al., NeurIPS'22 | MNIST、CIFAR-10、表格数据 | MNIST 98.47%（384K 门）；CIFAR-10 60.78% | CPU / GPU | F |
| ConvDiffLogic（LogicTreeNet）, NeurIPS'24 | CIFAR-10、MNIST | CIFAR-10 86.29%（61M 门），80.17%（16M 门，VU13P 上 24 ns） | VU13P / XC7Z045 | F |
| LogicNets, FPL'20 | JSC、UNSW-NB15 | JSC-L 71.8%，37.9k LUT，13 ns | xcvu9p，综合结果不含 I/O | F |
| PolyLUT, FPT'23 | MNIST、JSC、NID | MNIST 96%，70,673 LUT | xcvu9p | S（TreeLUT） |
| NeuraLUT, FPL'24 | MNIST、JSC | MNIST 96%，54,798 LUT，12 ns | xcvu9p | F / S |
| DWN, ICML'24 | MNIST、JSC 等 | 板级：Z-7045 上 MNIST 98.31%，4.6K LUT，125 ns，19 nJ/样本；综合：xcvu9p 上 MNIST 97.8%，2,092 LUT（两组数字是不同配置） | Z-7045 / xcvu9p | F / S |
| TreeLUT（GBDT，不是 NN）, FPGA'25 | MNIST、JSC、NID | MNIST 96.6%，4,478 LUT，2.5 ns | xcvu9p | F |

**与我们的差别：**
- 这条线的设计都是完全展开的，指标是 LUT、Fmax、ns 延迟和面积×延迟，而且多数是不含 I/O 的综合结果。我们是板级、时分复用的设计，延迟没法直接比。
- 他们几乎不做 CIFAR-10 上的深层网络，唯一例外是 ConvDiffLogic，而它要 16M–61M 个门。

## 6. 指标口径（审稿人会看的点）

1. **等效运算。**
   - 按原浮点网络的 MAC 数 × 2 × 吞吐计算，这是 Guo TRETS 2019 的口径：加法和乘法各算一次运算。
   - 不要按门翻转或 bit 操作计。FINN 的"binary TOPS"比 8 位定点高约 16 倍，不能放进同一张表比较，可以在脚注里拿它当反例。
2. **精度要分三列报：** 软件精度、硬件精度（板上测了多少张），以及逐位一致核验过的张数。
   - 同行里真正在板上测完整测试集的不多。
   - 我们的 LeNet 做了 1 万张逐位一致，是明显的区别点。VGG16 目前只核验了 1,000 张，最好补齐 1 万张。
3. **功耗要写明口径：** 整板功耗（P_wall）和片上功耗（P_chip）分开报，并注明是否包含 PS 和 DDR、是实测还是 XPE 估算。
   - 以 FINN 为例：CNV 的片上功耗是 3.6 W，整板是 11.7 W。
4. **归一化指标：**
   - img/s/MHz：SC 同行的 Frasser 表在用。
   - img/J 或 µJ/张。
   - img/s/kLUT 或等效 GOPS/kLUT。
   - DSP 为 0 时，写"DSP = 0"，不报 GOPS/DSP。
5. **延迟：** 在 batch = 1 下报延迟（ms），同时报持续吞吐。Sze et al., IEEE SSC Magazine 2020 强调过：只报峰值 TOPS/W 是不够的。
6. **可以照搬的表格格式：**

| 对比对象 | 照搬的表 | 列 |
|---|---|---|
| SC 同行 | Frasser'24 表 3 | 年份、并行度、计算范式、激活 / 权重位宽、FPGA、频率、软件精度、硬件精度、精度损失、img/s、img/s/MHz、W、img/J、LUT、DSP、存储；另加一列精度测量方式 |
| 7020 常规同行 | FILM-QNN 表 5 | 见 3.3 节 |
| LUT 网络同行 | TreeLUT 表 5 | 精度、LUT、FF、DSP、BRAM、Fmax、延迟、面积×延迟 |

## 7. 建议

| 优先级 | 事项 | 可比同行 | 成本 / 前提 |
|---|---|---|---|
| 1 | **测功耗**：板级功率计测 LeNet 和 VGG16 的空闲与运行功耗，得出 µJ/张 | 所有表 | 需要功率计或 USB 电流表，Sheng 在板上操作 |
| 2 | 按 Frasser'24 表 3 的格式重排 **LeNet-5 / MNIST** | Muthappa（同芯片）、Frasser'22/'24、Lee'24 | 只整理数据 |
| 3 | 以 **VGG16 / CIFAR-10**（转换版，91.35%）为主结果，补齐 1 万张板上逐位一致核验 | GEO、ACOUSTIC；7020 上的 Zhao'17、FBNA、FINN-R、MLPerf Tiny FINN | 板上约 2 分钟（85 img/s） |
| 4 | 补一个 **CNN-4 / CIFAR-10** | GEO 80.2%、ACOUSTIC 78.0%、SM-SC 80% | 纯卷积，现有引擎不用改；转换加评测在 1 小时内 |
| 5 | **MLPerf-Tiny 式的 IC**（ResNet-8） | 同一颗 xc7z020 上的 hls4ml 和 FINN | 残差相加要改引擎，与"不改网络结构和计算底层逻辑"的约束冲突，需要 Sheng 决定。退一步可以不改模型，只按 MLPerf Tiny 的规则跑现有 VGG16 或 CNN-4 |
| 6 | MLP 按 784-100-200-10 补跑 | Ardakani TVLSI'17 | 训练一次，几分钟 |
| 可选 | JSC / NID | LogicNets、PolyLUT、NeuraLUT、DWN、TreeLUT | 只能比 LUT 数和精度；我们是时分复用设计，延迟没法比 |
| 不做 | ImageNet | — | 见 3.3 节 |

YOLOv3-tiny / COCO 找不到 SC 同行，只能和 7020 上的定点 YOLO 加速器比，见 `yolo_zynq7020_peers.md`。

## 8. 未核实与存疑

**只读到摘要或转引、没读到全文：**
- Muthappa ICCD'20：数字转引自 Frasser'24。它是唯一的同芯片 SC 同行，写论文前必须取得原文核对。
- Zhao'17、FBNA、T-DLA、Jiao FPL'17：没有全文，功耗是板级还是片上未知。

**数字或拓扑存疑：**
- Lee'24 的吞吐：原文是 429.7 k img/s，Frasser'24 记成了 1.72 M img/s（对应另一个配置）。
- SyncNN 在 ZedBoard 上的 fps 只在图里出现，没有具体数值。
- GEO 用的 VGG-16 是否与我们的 VGG16-BN 结构一致，没有核对。

**没能打开：**
- Tensil 在 PYNQ-Z1 上跑 ResNet-20（返回 403）。
- IEEE Xplore 文档 9950581（BNN/QNN 评估，板卡不明）。

**SC-NN 其他条目**（为计数而收录，数字见各自原文）：
- SC-DCNN（ASPLOS'17）
- V.T. Lee 等人的混合随机-二进制 SC（DATE'17）
- Sim &amp; Lee（DAC'17）
- D.W. Kim 等（FPT'17）
- HEIF（TCAD'19）
- SkippyNN（DAC'19）
- Lammie 两篇（ISCAS'19，MWSCAS'19）
- Y. Zhang 等（SiPS'19）
- Hirtzlin（2019）
- Sadi &amp; Mahani（Integration 2021）
- uGEMM（ISCA'20）
- Parmar 等（Frontiers 2022）
- Romaszkan 14 nm 流片（SSCL'22）
- H. Li &amp; Y. Chen 40 nm 流片（TVLSI'23）
- SCONNA（IPDPS'23）
- ASCEND（DATE'24）
- Lu 等 RFET（arXiv 2512.22131）
- Kim、Lim、Kim（Electronics 2026）

**组合计数**（35 篇，一篇可以计入多类）：
- LeNet-5 / MNIST 10 篇
- MLP / 小 CNN / SNN 在 MNIST 上 8 篇
- CIFAR-10 CNN-4 类 6 篇
- CIFAR-10 VGG-16 3 篇
- CIFAR-10 ResNet 2 篇
- ImageNet 2–3 篇
- SVHN 2 篇
- 检测 0 篇
