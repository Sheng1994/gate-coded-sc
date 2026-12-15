# Stage 3/4 — XNOR 可编程突触与 PyTorch 解析实现

## A. 结论

1. `CorrelationXNORFunction(x, w, theta)` 已实现，含手写 backward；与闭式 autograd 在非折点处梯度一致（1e-7），
   `gradcheck` 在广播形状 (B,1,in)×(1,out,in) 上通过。
2. 通用门族 `phi_gate_bank` 用 (a0,a1,a2,a3)·(1,px,pw,q(c)) 一次性算出 K 个门，用于 Model F 的算子混合。
   算子集合取 Stage 1 得到的 5 个等价类代表 {XNOR, AND, OR, X∧¬Y, X∨¬Y}，输出取反在 SC 中免费所以不单列。
3. 六个模型 A–F、CNN 层、Mode B 有限比特流模拟器、三种相关性生成器 + MUX 连续生成器全部落地，14 项单元测试通过。
4. **实现阶段发现的第一个实际问题**（正是 Stage 1 §7.2 预言的）：c=+1 的相似度层在初始化时就把 tanh 推到饱和
   （headroom mean(1−|x|) = 0.000），因为 Σ_i(1−|x_i−w_i|) ≈ 0.33·fan_in 是一个大正数。
   修正：在 APC 输出后加每神经元的可学习 scale/offset（BatchNorm1d，部署时折叠到 S2B 阈值，硬件上是免费的数字仿射）。
   修正后各模型初始 headroom ≈ 0.42–0.45。

## B. 关键实现细节

- 紧凑梯度形式（s=sign(c), a=|c|, d=x−s·w）：
  Φ=(1−a)xw + s·a(1−|d|)，∂x=(1−a)w − s·a·sign(d)，∂w=(1−a)x + a·sign(d)，∂c=(1−|d|) − s·xw；c=0 取右导数。
  ∂θ = (1−c²)·∂c。
- 权重约束 |w|≤1：clamp + straight-through。
- Ternary（Model E）：c = round(tanh θ)，STE；因此 θ_init=0 时 E 在训练初期与 B 完全一致（smoke test 中两者逐位相同，
  作为正确性 sanity）。这也意味着 E 需要 `--theta_init` 或 `--reg_ternary` 退火才可能离开 c=0，Stage 7 要专门处理。
- Model F：每突触 softmax/Gumbel-softmax（τ=1）混合 5 个门，初始化偏向 XNOR（logit 4 ⇒ p≈0.93）；参数量 3.5× Model D，
  这在 MLP 上不公平，只用于 Ablation 4 的定性结论。
- Mode B：`layer_apc_stochastic` 按 L 分块生成 (l,B,out,in) 比特，权重流按 |c_ij| 在共享/反相共享 RNG 与独立 RNG 间做 MUX，
  所有激活共享一个 RNG（与基线论文一致）。未分块版本在 L=1024 时会申请 ~20 GB，已被 OOM 杀掉一次，现已改分块。

## C. 潜在问题

1. 参数量不公平：D/E 的参数是 A/B 的 2 倍。公平对照需要 A/B 用 `--hidden 512`（≈407k 参数）。
2. 第三个 RNG（MUX 选择）在 Mode B 中带来额外方差；Stage 6 要分离"共享噪声降低方差"与"MUX 噪声增加方差"两个效应。
3. BatchNorm 让 "c 是否会被 W 与激活函数吸收" 这个反驳更尖锐：BN 提供了逐神经元 affine，需要在 Ablation 中把 BN 固定给所有模型。
4. Readout 层没有 BN，其 Φ 求和在 Mode B 下方差最大（L=16 时 logit MSE≈18）；这是 Stage 6 stream-length 实验的主要噪声源。

## D. 待跑实验（需要 Sheng 启动）

见 README 的 runbook。预计成本（M 系列 Mac，MPS）：单模型 10 epoch MNIST ≈ 1–2 min；六模型 + 参数匹配版 ≈ 15 min；
Stage 6 stream-length（1000 张，L=16..1024）CPU ≈ 15 min。

## E. 下一步

Stage 5：跑 MNIST；首先看 (i) Model D 的 c 是否离开 0，(ii) headroom 是否随训练下降到 0（c 被饱和杀死），(iii) D vs B(h512) 的精度差。
