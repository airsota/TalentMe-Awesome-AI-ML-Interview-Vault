# 💻 Part A · Core Kernels & Activation Functions

> **5 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partA) · [← All 105 Kernels](../ML-KERNELS.md)

## A1. Numerically Stable Softmax · Softmax（数值稳定）

- **Difficulty:** `Easy` · **Time:** `O(N * C)` · **Space:** `O(N * C)`
- **Core Summary:** Numerically stable implementation subtracting the axis maximum to prevent exponent overflow while preserving dimensional broadcasting.

$$
\mathrm{softmax}(x)_i = \frac{e^{x_i - \max_j x_j}}{\sum_{k} e^{x_k - \max_j x_j}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Must subtract max(x, keepdims=True) prior to exp; never call np.exp(x) directly
- Keep keepdims=True on both max and sum for correct multi-dimensional broadcasting
- In backpropagation, use the closed-form dlogits = probs - labels instead of manual chain rule

<details>
<summary>中文核心要点与边界提醒</summary>

减去沿维度的最大值防止指数上溢，保持指定维度归一化的数值稳定实现。

- 必须先减沿维度的最大值 max(x, keepdims=True)，绝不能直接计算 np.exp(x)
- sum 与 max 必须保留 keepdims=True，否则在多维批次 (B, S, C) 上无法正确广播
- 反向传播时，直接使用 dlogits = probs - labels 闭式解，避免链式求导下溢

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/softmax-numerical-stability?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=softmax-numerical-stability)

---

## A2. Numerically Stable Sigmoid & Log-Sigmoid · Sigmoid 与 Log-Sigmoid（数值稳定）

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Piecewise formulation avoiding overflow on large negatives; Log-Sigmoid powered by logaddexp for robust BCE training.

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \log \sigma(z) = -\log(1 + e^{-z}) = -\mathrm{logaddexp}(0, -z)
$$

**Numerical Stability & Edge-Case Checklist:**
- Do not evaluate 1.0 / (1.0 + np.exp(-z)) unconditionally
- Never compute Log-Sigmoid as np.log(sigmoid(z)); use np.logaddexp(0.0, -z)
- Sigmoid derivative satisfies d_sigmoid = s * (1.0 - s)

<details>
<summary>中文核心要点与边界提醒</summary>

正负区间分段避免大负数指数溢出，Log-Sigmoid 采用 logaddexp 解决二元损失下溢。

- 切忌直接返回 1.0 / (1.0 + np.exp(-z))，在 z < -709 时直接报溢出警告或返回 0
- Log-Sigmoid 切忌写成 np.log(sigmoid(z))，必须使用 np.logaddexp
- 梯度导数计算：d_sigmoid = s * (1.0 - s)

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/sigmoid-log-sigmoid-stability?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=sigmoid-log-sigmoid-stability)

---

## A3. Gaussian Error Linear Unit (GELU) · GELU 激活函数（Tanh 近似与精确式）

- **Difficulty:** `Medium` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Stochastic regularizer gating activation based on standard Gaussian CDF, standard in BERT and GPT-2.

$$
\mathrm{GELU}(x) = x \Phi(x) \approx 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} (x + 0.044715 x^3)\right)\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Memorize the constants: sqrt(2/pi) approx 0.79788456 and cubic coefficient 0.044715
- Use fused kernel implementations (fast_gelu) to eliminate intermediate tensor allocations

<details>
<summary>中文核心要点与边界提醒</summary>

基于高斯累积分布的自适应随机正则化门控激活，现代 GPT/BERT 标配算子。

- 记住系数：根号(2/pi) 约等于 0.79788456，立方系数为 0.044715
- 在 GPU Triton/CUDA 算子中，使用 fast_gelu 可避免显存反复读写中间张量

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/gelu-activation-function?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=gelu-activation-function)

---

## A4. SwiGLU Gated Feed-Forward Network · SwiGLU 门控前馈算子（LLaMA / DeepSeek 核心）

- **Difficulty:** `Medium` · **Time:** `O(3 * B * S * D * D_ffn)` · **Space:** `O(B * S * D_ffn)`
- **Core Summary:** Flagship FFN operator powering LLaMA and DeepSeek, combining SiLU gated branch with up-projection and down-projection.

$$
\mathrm{SwiGLU}(x) = \left(\mathrm{SiLU}(x W_{\mathrm{gate}}) \odot x W_{\mathrm{up}}\right) W_{\mathrm{down}}
$$

**Numerical Stability & Edge-Case Checklist:**
- SiLU requires piecewise exp protection for extreme negative logits
- Fuse W_gate and W_up into [W_gate, W_up] (D, 2*D_ffn) for single GEMM invocation
- Ensure D_ffn aligns to multiples of 128 or 256 for Tensor Core memory layout

<details>
<summary>中文核心要点与边界提醒</summary>

现代大模型最核心的 FFN 算子，由 Gate/Up 投影与 SiLU 逐元素相乘并 Down 投影降维。

- SiLU 包含 sigmoid，在底层需要防御大负数的 exp 溢出
- 工业实现中通常将 W_gate 和 W_up 拼接为一个矩阵 [W_gate, W_up] 执行单次 GEMM
- D_ffn 必须是 256 或 128 的整数倍以满足硬件 Tensor Core 内存对齐

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/swiglu-gated-ffn?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=swiglu-gated-ffn)

---

## A5. Softplus & LeakyReLU with Overflow Guards · Softplus 与 LeakyReLU（数值防溢出分段）

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Softplus with threshold clipping against overflow, alongside LeakyReLU negative slope leak.

$$
\mathrm{Softplus}(x) = \frac{1}{\beta} \log(1 + e^{\beta x}), \quad \mathrm{LeakyReLU}(x) = \max(x, \alpha x)
$$

**Numerical Stability & Edge-Case Checklist:**
- Use np.log1p instead of np.log(1 + ...)
- Switch to identity mapping for beta * x > 20

<details>
<summary>中文核心要点与边界提醒</summary>

Softplus 的阈值截断防溢出实现，以及 LeakyReLU 负斜率泄漏机制。

- Softplus 必须使用 np.log1p 而非 np.log(1 + ...)
- 输入大于 20 时必须线性截断退化为恒等映射

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/softplus-leaky-relu?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=softplus-leaky-relu)

---
