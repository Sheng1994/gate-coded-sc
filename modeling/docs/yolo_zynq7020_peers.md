# XC7Z020 上的 YOLO 同行工作（2026-09-12 文献调研）

用途：选定 MicroZed 7020 上部署的 YOLO 版本，并作为论文对比表的底稿。只收在 XC7Z020 上实测的工作（PYNQ-Z1/Z2、ZedBoard、
MicroZed 7020、Zybo Z7-20、Z-turn 等）；UltraScale+、7035/7045/7100 排除。

标记：F = 读过全文，A = 只读到摘要，S = 转引自其他论文的对比表；n/r = 未报告；FLAG = 数据可疑。
检索限制：IEEE Xplore、ScienceDirect、ResearchGate、Springer 网页拒绝访问（仅 IEEE 发表的只读到摘要），CNKI / 万方不可访问，
中文期刊覆盖不全。

## 1. 各版本在 7020 上已核实的工作数

| 版本 | 已核实 | 年份 | 报告 COCO/VOC 标准精度 |
|---|---|---|---|
| Tiny-YOLOv2 | 2 | 2018–2023 | 1（FINN-R，VOC07） |
| **YOLOv3-tiny** | **7**（1 篇 arXiv；4 篇是大幅剪枝或二值化的衍生网络） | 2020–2026 | **3**（Yu、Miranda：COCO；Zhao X.：VOC） |
| YOLOv4-tiny | 4 | 2021–2025 | 0 |
| YOLOv5 | 1（FLAG） | 2024 | 0 |
| YOLOv7-tiny / YOLOv8 / v9 / v10 / v12 | 0 | — | — |
| YOLO11 | 1（FLAG） | 2025 | 0 |

未找到 7020 上用 DPU/DNNDK 或 hls4ml 跑 YOLO 的同行评审论文。

## 2. 对比表

| # | 论文 | DOI / URL | 板 / 芯片 | 模型 · 输入 · 数据集 | 精度（FP 基线） | W/A | 吞吐 · 时钟 | LUT / FF / BRAM / DSP | 功耗 | 板上测精度 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T2-1 | Blott et al., FINN-R, ACM TRETS 11(3):16, 2018 | 10.1145/3242897 | PYNQ-Z1, XC7Z020-1CLG400C | Tincy YOLO（改 Tiny YOLOv2，运算 −36%，4.44 GOp/帧），VOC 2007 | mAP 50.1%（FP Tiny YOLO 57.1%；W1A3 48.7%） | 隐层 W1A3，首末 W8A8 | 133 GOp/s；100 MHz | 46,507 / n/r / 280 BRAM18 / n/r | 2.5 W | 软件 | F |
| T2-2 | Zhao Y. et al., YOLOv2-tiny on PYNQ-Z2, ISEAE 2023 (SPIE) | 10.1117/12.2689581 | PYNQ-Z2 | YOLOv2-tiny | n/r | 16 位定点 | 2.94× i7-10710U | n/r | CPU 的 3.1% | n/r | A |
| V3-1 | Yu Z., Bouganis C.-S., A Parameterisable FPGA-Tailored Architecture for YOLOv3-Tiny, ARC 2020, LNCS 12083:330–344 | 10.1007/978-3-030-44534-8_25 | ZedBoard, XC7Z020 | YOLOv3-tiny, 416, COCO val5k | **mAP50 30.9%（FP 33.4%）** | 16 位定点（8 位小数） | 532 ms（1.88 fps），10.45 GOPS；100 MHz | 25.9k / 46.7k / 185 BRAM18 / 160 | 3.36 W（实测） | 软件（定点模型）；延迟板上实测 | F（Miranda 2021 对比表把 DSP 写成 120，与原文不符） |
| V3-2 | Wei K., Honda K., Amano H., CANDAR 2020, 228–234 | 10.1109/CANDAR51075.2020.00039 | PYNQ-Z1 | 缩小并二值化的 tiny YOLOv3，COCO 8 类 [S] | "0.89 mAP" [S] | 二值（I/O 层除外）[S] | 0.4 fps [S] | n/r | 2.8 W [S] | n/r | A + S（LPYOLO §2） |
| V3-3 | Zhou Z. et al., YOLOv3-Tiny accelerator on PYNQ-Z2, EITCE 2020 (ACM) | 10.1145/3443467.3443911 | PYNQ-Z2 | YOLOv3-tiny | n/r | n/r | n/r | n/r | n/r | n/r | A（无数字） |
| V3-4 | Miranda et al., Configurable Hardware Core for IoT Object Detection, Future Internet 13(11):280, 2021 | 10.3390/fi13110280 | ZYNQ7020 | Tiny-YOLOv3, 416, "MS COCO 2017 test" | **mAP50 31.5（16 位）/ 30.8（8 位）**，比 FP 低 1.4 / 2.1 | 16 / 8 位定点 | 140 ms（7.1 fps）/ 68 ms（14.7 fps）；100 MHz | 16 位 27,454 / n/r / 120 BRAM36 / 208；8 位 33,346 / n/r / 120 / 208 | 约 0.5 W（仅加速器） | 软件 | F |
| V3-5 | Gunay et al., LPYOLO, EECSS'22 MVML 108（arXiv 2207.10482） | 10.11159/mvml22.108 | PYNQ-Z2 | 重设计 TinyYOLOv3（核 1/5，单 13×13 头），416, WIDER FACE val | W4A4 E/M/H 0.757 / 0.590 / 0.261（FP 0.765 / 0.631 / 0.294） | W4A4，首末 8 位 | 18 fps 视频流；CNN 52.3 ms；100 MHz | 74% / 51% / 65% / 92% | 整板 2.4 W | 未说明 | F（FINN） |
| V3-6 | Calì R. et al., Optimized YOLOv3-Tiny on FPGA, Electronics 14(20):3993, 2025 | 10.3390/electronics14203993 | MYiR Z-turn V2, Zynq-7020 | 剪枝 YOLOv3-tiny（通道 1/5，单头，无上采样/拼接），416, VisDrone car | mAP@0.5 17.68%（未剪枝 FP 41.76%） | 内部 W4A4，首末 W8 | 208.69 fps（200 MHz，batch 100）/ 164.79（batch 1） | 41,605 / n/r / 138 BRAM（原文单位矛盾）/ 204 | 整板 2.55 W | 软件 | F（FINN） |
| V3-7 | Zhao X. et al., BNN-Based Object Detection on FPGA, arXiv 2605.03396, 2026（预印本） | arxiv.org/abs/2605.03396 | PYNQ-Z2, XC7Z020 | 类 YOLOv3-tiny BNN（0.74 M 参数），320, VOC | mAP50 39.6%（FP n/r） | 主干 W1A8 | 795.58 ms（1.26 fps）；30 MHz | 61% / 14% / 73% / 91% | 2.047 W（估算） | 软件；RTL 仿真对 ONNX r = 0.999964 | F |
| V4-1 | Li P., Che C., Mapping YOLOv4-Tiny ... Dynamic Fixed-Point, PAAP 2021 | 10.1109/PAAP54281.2021.9720468 | ZedBoard, Zynq-7020 | YOLOv4-tiny, COCO | "精度损失 3–5%" | 16 位动态定点 | 18.025 s [S1]；0.4 GOPS [S2] | 31K / 31K / 132 / 149 [S2] | 2.384 W [S1] / 1.994 W [S2] 矛盾 | n/r | A + S（S1 = Xu 2022 表 4，S2 = Kim 2025） |
| V4-2 | Xu S. et al., YOLOv4-Tiny Coal Gangue ..., Micromachines 13(11):1983, 2022 | 10.3390/mi13111983 | ZYNQ-7020 | YOLOv4-tiny, 416, 自建煤矸石（2 类） | FPGA mAP 96.35%（FP32 97.60%） | 16 位定点 | 0.376 s/张；9.24 GOPS | 41,953 / 47,652 / 96 BRAM36 / 216 | 2.86 W | 是 | F |
| V4-3 | Zhang F. et al., Apply Yolov4-Tiny on an FPGA-Based Accelerator, J. Phys. Conf. Ser. 2303:012032, 2022 | 10.1088/1742-6596/2303/1/012032 | ZYNQ-7020 | YOLOv4-tiny, COCO | "average accuracy above 0.95"（指标未定义） | 静态定点 | 383 ms（题图）；COCO 498.89 ms/张 | n/r | n/r | n/r | A |
| V4-4 | Liu Y. et al., FPGA Accelerated Deep Learning ..., Electronics 14(4):703, 2025 | 10.3390/electronics14040703 | XC7Z020CLG400-2 | YOLOv4-tiny, 金属表面缺陷 | "识别准确率" 90.3% | ap_fixed<16,6> | 185 ms/帧；36.97 GOPS；200 MHz | 39,328 / 48,077 / 96 BRAM36 / 215 | 4.19 W | 未说明 | F |
| V5-1 FLAG | Saidani T. et al., YOLOv5 on Xilinx Zynq, ETASR 14(1):13066–13071, 2024 | 10.48084/etasr.6761 | XC7Z020-CLG484-1 | YOLOv5（型号、输入未报告），MS-COCO | 无精度 | INT8 | 120 fps；250 MHz | 42,025 / 56,141 / 65.5 / 19 | n/r | — | F（19 DSP 跑 120 fps 不可信，工具链自相矛盾） |
| V11-1 FLAG | Ghodhbani R. et al., YOLOv11 and FPGA, IJACSA 16(4), 2025 | 10.14569/IJACSA.2025.0160494 | PYNQ-Z1 | YOLO11n, 640, 采矿数据集（214 张） | mAP@50 97.1%（软件） | n/r | 18 fps；100.33 GOP/s | 70% / 50% / DSP 80% | 4.8 W | 软件 | F（硬件数字与 Zhang et al. NCA 2022 的 YOLOv2 摘要一字不差；8.3 Mbit 超过 7020 的 4.9 Mbit BRAM） |

范围外参照（完整 YOLOv2，确认 7020）：Kim H., Kim T.-K., Sensors 25(20):6359, 2025（10.3390/s25206359），Zybo Z7-20，416，INT16，
100 MHz，约 12.6 s/帧，2.33 GOPS，26,147 / 17,605 / 98 / 126，2.035 W，板上测精度（相对 FP32 约 ±0.2 点，只有分类 AP）。

## 3. 各版本常用的指标与输入

- **YOLOv3-tiny**：可直接对比的基准是 **COCO mAP50 @416**，16 位定点：Yu 2020（val5k 30.9，FP 33.4）、Miranda 2021（31.5 / 30.8）。
  FINN 的低比特工作（LPYOLO、Calì）都剪枝了网络并换成领域数据集，不能直接比。
- **YOLOv4-tiny**：7020 上没有人给出 COCO AP50@416 或 VOC mAP 的数值；COCO 的两篇只给相对损失或未定义的 ">0.95"，其余是私有数据集。
  输入写明的都是 416，精度都是 16 位定点，185–499 ms（约 2–5 fps）。
- **YOLOv5 / v7-tiny / v8**：7020 上没有可信工作。
- 除 Xu 2022（和范围外的 Kim 2025）外都是软件或定点模型测的精度；**板上逐位一致地测精度本身就是区别点**。

## 4. 未核实

1. Bao et al., IEEE Access 8:94307, 2020（10.1109/ACCESS.2020.2995330），Winograd YOLO，"PYNQ"，2.7 W，精度损失 < 3%；7020 仅见于搜索片段，
   LPYOLO 引用的 "78.25 VOC mAP、124 ms" 对应不到具体网络。
2. Zhao S. et al., DSP 141:104188, 2023（10.1016/j.dsp.2023.104188）：Liu 2025 表 7 列为 ZYNQ 7020、383 ms、219 DSP、18.32 GOPS；
   是否 YOLOv4-tiny 未核实（383 ms 与 Zhang F. 2022 相同）。
3. Xia F. et al., FGCS 2025（10.1016/j.future.2025.108189）：片段称 Zynq7020 YOLOv4-tiny，mAP 97.76%，2.77 W，未能打开。
4. Qu Y., Wang J., ICAACE 2024（10.1109/ICAACE61206.2024.10548891）：带注意力的 YOLOv4-tiny，COCO mAP +1.9%，150 MHz，3.415 W；板未写。
5. Hou Y. et al., Optoelectronics Letters 2022（10.1007/s11801-022-2044-3）：改进 YOLOv4-tiny + HLS，板未知。
6. Hosseiny, Jahanirad, JRTIP 2023（10.1007/s11554-023-01324-5）：YOLOv7-tiny HLS，15 ms，板未知。
7. Xu G. et al., IEEE EIT 2024（10.1109/EIT63098.2024.10762700）：YOLOv2 / v2-tiny，"ZYNQ"，16 位，1.917 W，11.96 GOP/s，芯片未写。
8. Adiono T. et al., IEEE Access 2021（10.1109/ACCESS.2021.3120629）：YOLOv3-tiny，8.3 fps，31.5 GOPS，"low-cost FPGA"，板未核实；
   TVLSI 2023 多核版（10.1109/TVLSI.2023.3305937）同。
9. Ma J. et al., IFTC 2017（10.1007/978-981-10-8108-8_21）：Tiny-YOLO，板未知。
10. Li Z., Wang J., ICCST 2020（10.1109/ICCST50977.2020.00092）："improved YOLO" on ZYNQ，版本与芯片未知。
11. Babu, Parthasarathy, JRTIP 2022（10.1007/s11554-022-01234-y）：完整 YOLOv4，"Zynq-7000"，型号未知。
12. GitHub "YOLOv8 custom detection head on Zynq-7020（division-free NMS, INT8）"：只见于搜索片段。
13. Parameshwara, Mokashi, arXiv 2511.06955（2025）：PYNQ-Z2 上 RISC-V + "YOLO Tiny" 基准，无检测精度。

## 5. 核实后排除（不是 XC7Z020，引用他人对比表时注意）

Tincy YOLO（Preußer, DATE 2018）是 XCZU3EG；Pestana et al., IEEE Access 2021 是 XCKU040；Zhai et al., Sensors 2023 是 XC7Z035；
Jiang et al. arXiv 2605.06745、Xiong et al. ACAI 2021 是 7035；Chen et al. Sensors 2023、Oh et al. ICCE-Asia 2020、Danilowicz & Kryjak
ARC 2025（YOLOv8）、Yan et al. Micromachines 2024、Tsai et al. CSSP 2025、Karki et al. arXiv 2607.13106、Al Amin & Obermaisser
arXiv 2507.18174 是 UltraScale+；Wang et al. Electronics 2026（YOLOv5n）是 7100；Valadanzoj et al. 2023 是 ZC706；Ahmad et al.
ISCAS 2020 是 Virtex-7；Velicheti et al. HPEC 2022、Wai et al. IJRES 2019 是 Intel。

## 6. 门引擎上的成本估算（现有 4,096 lane 引擎，142.857 MHz，只算计算，未计约 10% 的 ob 边界开销与 DDR）

| 版本 | 输入 | GMAC | 门数 | lane 利用率 | 帧率上限 | 门包 / 帧 | 最大激活张量（80 位字） |
|---|---|--:|--:|--:|--:|--:|--:|
| YOLOv3-tiny | 416 | 2.78 | 8.85 M | 72% | 9.5 fps | 4.72 MB | 173k（conv0） |
| YOLOv4-tiny | 416 | 3.45 | 6.05 M | 76% | 8.0 fps | 3.41 MB | 86.5k（conv0） |
| YOLOv5n | 416 / 640 | 0.94 / 2.23 | 1.86 M | 39% | 15.2 / 6.4 fps | 1.94 MB | 43k / 102k |
| YOLOv8n | 416 / 640 | 1.85 / 4.37 | 3.15 M | 61% | 12.2 / 5.1 fps | 2.61 MB | 43k / 102k |

片上激活存储 24,576 字（CIFAR 用），所有候选都要改为激活放 DDR、按行流式读写；v5n / v8n 另有残差相加、SPPF、SiLU。
