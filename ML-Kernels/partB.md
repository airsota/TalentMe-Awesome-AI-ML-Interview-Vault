# 💻 Part B · Normalization Family

> **5 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partB) · [← All 105 Kernels](../ML-KERNELS.md)

## B1. Layer Normalization with Affine Transformation · LayerNorm（层归一化与仿射变换）

- **Difficulty:** `Easy` · **Time:** `O(B * S * D) 线性耗时` · **Space:** `O(1) 无额外持久化状态，推理零额外显存`
- **Core Summary:** Per-token normalization across the feature dimension with consistent train/eval behavior and learned gamma/beta.

$$
\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \quad y = \gamma \odot \hat{x} + \beta
$$

**Numerical Stability & Edge-Case Checklist:**
- Add eps (typically 1e-5) inside the square root in the denominator, never outside.
- Keep keepdims=True so (B, S, 1) broadcasts cleanly against (B, S, D).
- Sum gradients for gamma and beta across the (B, S) axes during backpropagation.

<details>
<summary>中文核心要点与边界提醒</summary>

跨特征维度归一化，训练与推理行为完全一致，包含可学习参数 gamma 和 beta。

- 分母开方内必须加上 eps（一般 1e-5），绝对不可写在根号外
- keepdims=True 必不可少，保证 (B, S, 1) 与 (B, S, D) 能够自动广播
- 反向传播时，gamma 的梯度需对 (B, S) 维度做求和规约

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/layernorm-layer-normalization?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=layernorm-layer-normalization)

---

## B2. Root Mean Square Normalization (RMSNorm) · RMSNorm（均方根归一化）

- **Difficulty:** `Easy` · **Time:** `O(B * S * D) 相比 LayerNorm 减少约 30% 指令周期` · **Space:** `O(1) 仅需保存 RMS 标量供反向传播`
- **Core Summary:** Omit mean centering and normalize solely by root-mean-square to save memory passes in modern LLMs.

$$
\mathrm{RMS}(x) = \sqrt{\frac{1}{D} \sum_{i=1}^D x_i^2 + \epsilon}, \quad y = \frac{x}{\mathrm{RMS}(x)} \odot \gamma
$$

**Numerical Stability & Edge-Case Checklist:**
- LLaMA and DeepSeek typically use eps around 1e-5 or 1e-6; overly large eps distorts feature scale.
- Upcast x^2 accumulation and sqrt to FP32 in mixed-precision kernels before casting back to FP16/BF16.

<details>
<summary>中文核心要点与边界提醒</summary>

省略均值中心化计算，仅通过均方根缩放特征并减少全局访存的现代 LLM 归一化方案。

- LLaMA 和 DeepSeek 将 eps 设为 1e-5 或 1e-6，若设过大（如 1e-3）会导致特征方差失真
- 在 FP16 下计算 x^2 时可能溢出，底层 CUDA/Triton 核函数必须将累加与开方过程提升（Upcast）至 FP32 计算，再转回低精度

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/rmsnorm-root-mean-square-norm?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=rmsnorm-root-mean-square-norm)

---

## B3. BatchNorm1d with Train vs Eval Distinction · BatchNorm1d（批归一化与训练/推理行为差异）

- **Difficulty:** `Medium` · **Time:** `O(B * D) 线性操作` · **Space:** `O(D) 维护 running_mean 与 running_var 两个全局向量`
- **Core Summary:** Track batch statistics with momentum into running stats during training; freeze and apply running stats at inference.

$$
\text{Train: } \hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad \text{Eval: } \hat{x} = \frac{x - \mu_{\text{run}}}{\sqrt{\sigma_{\text{run}}^2 + \epsilon}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Never use current batch stats in eval mode (batch_size=1 collapses variance to zero).
- Frameworks like PyTorch apply Bessel's correction N/(N-1) when updating running_var.
- Fold BatchNorm affine parameters into preceding Conv/Linear weights before deployment (Conv-BN fusion).

<details>
<summary>中文核心要点与边界提醒</summary>

面试官深度必问考点：训练期用当前 Batch 统计并以动量更新全局均值方差，推理期冻结并采用全局统计量。

- 切忌在推理期重新计算 batch_mean！若 batch_size=1 时方差为 0 导致崩溃
- 更新 running_var 时，工业框架（如 PyTorch）采用样本无偏估计方差因子 N/(N-1)
- 在模型部署前（如转 ONNX / TensorRT），通常将 BatchNorm 折叠融入前一层的 Conv2d / Linear 卷积权重中（Conv-BN Fusion）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/batchnorm1d-train-eval?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=batchnorm1d-train-eval)

---

## B4. Group Normalization & Instance Normalization · GroupNorm 与 InstanceNorm（分组与实例归一化）

- **Difficulty:** `Medium` · **Time:** `O(B * C * H * W)` · **Space:** `O(1) 原地归一化`
- **Core Summary:** Partition channels into G groups and normalize independently per sample, removing batch-size dependence.

$$
x \in \mathbb{R}^{B \times C \times H \times W} \xrightarrow{\text{Reshape}} (B, G, C/G, H, W) \implies \mu, \sigma \text{ over } (C/G, H, W)
$$

**Numerical Stability & Edge-Case Checklist:**
- Ensure channel count C is evenly divisible by num_groups G.
- Diffusion U-Nets commonly replace BatchNorm with GroupNorm(32) for small-batch stability.
- Behavior is identical in training and evaluation modes.

<details>
<summary>中文核心要点与边界提醒</summary>

何恺明团队经典架构，将通道划分为 G 个组独立归一化，彻底解除对 Batch Size 大小的依赖。

- 必须确保 C % num_groups == 0
- 在 Diffusion 架构（如 Stable Diffusion / DiT）中，ResNetBlock 普遍采用 GroupNorm(32) 代替 BatchNorm
- 训练和测试完全无需切换模式，表现恒定一致

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/groupnorm-instancenorm?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=groupnorm-instancenorm)

---

## B5. Inverted Dropout with Train/Eval Scaling · Inverted Dropout（倒置丢弃法与缩放因子）

- **Difficulty:** `Easy` · **Time:** `训练期 O(N) 掩码采样与乘法；推理期 O(1) 零计算恒等` · **Space:** `训练期需临时保存 mask 用于反传；推理期 0 额外显存`
- **Core Summary:** Scale kept activations by 1/(1-p) during training so expectations match without extra work at inference.

$$
\text{Train: } y = \frac{x \odot m}{1 - p}, \quad m \sim \mathrm{Bernoulli}(1 - p); \quad \text{Eval: } y = x
$$

**Numerical Stability & Edge-Case Checklist:**
- Keep drop probability p strictly < 1.0 to avoid division by zero.
- Skip random masking and scaling completely during evaluation.
- Propagate backward gradients through the same training mask / keep_prob.

<details>
<summary>中文核心要点与边界提醒</summary>

训练期按 1/(1-p) 进行倒置缩放，保证输出数学期望在训练与推理期恒定一致，使推理期实现完全零计算开销。

- 丢弃概率 p 必须小于 1.0，防止除以零崩溃
- 测试阶段绝对不要进行 mask 随机采样与缩放
- 在反向传播时，梯度通过同一份 mask / keep_prob 进行反传传递

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/inverted-dropout-scaling?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=inverted-dropout-scaling)

---
