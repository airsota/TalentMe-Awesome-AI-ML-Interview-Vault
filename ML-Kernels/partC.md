# 💻 Part C · Positional Encoding Evolution

> **4 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partC) · [← All 105 Kernels](../ML-KERNELS.md)

## C1. Sinusoidal Positional Encoding · Sinusoidal 绝对位置编码（正余弦几何交变）

- **Difficulty:** `Easy` · **Time:** `O(S * D) 单次前向构造` · **Space:** `O(S * D) 常驻只读常量表`
- **Core Summary:** Classic Transformer fixed sine/cosine encodings across geometric wavelengths enabling linear relative shifts.

$$
\mathrm{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad \mathrm{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Compute inverse frequencies as exp(-2i/d * ln 10000) to avoid power overflow/underflow issues.
- Original Transformer scales token embeddings by sqrt(d_model) before adding PE.

<details>
<summary>中文核心要点与边界提醒</summary>

Attention Is All You Need 原文经典，偶数正弦奇数余弦，具备相对位置线性变换性质。

- 计算分母时使用 exp(-2i/d * ln 10000) 替代 1.0 / (10000 ** (2i/d))，规避大指数数值误差
- 生成的 PE 在与词嵌入相加时，原始论文通常将 Token Embedding 预乘 np.sqrt(d_model) 保持能量平衡

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/sinusoidal-positional-encoding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=sinusoidal-positional-encoding)

---

## C2. Rotary Position Embedding (RoPE) · RoPE 旋转位置编码（复数旋转矩阵与张量分块）

- **Difficulty:** `Medium` · **Time:** `O(B * H * S * D) 纯逐元素乘加` · **Space:** `O(S * D) 只读旋转缓存`
- **Core Summary:** Apply 2D pairwise rotations to Q and K so dot products depend strictly on relative token distance.

$$
R_{\Theta, m}^d = \mathrm{diag}\left(R_{\theta_1, m}, \dots, R_{\theta_{d/2}, m}\right), \quad \langle R_m q, R_n k \rangle = g(q, k, m - n)
$$

**Numerical Stability & Edge-Case Checklist:**
- Ensure Q and K use the exact same rotate_half pairing convention (interleaved vs. split-half).
- Apply RoPE only to Queries and Keys—never rotate Value vectors.
- Long-context variants raise theta base from 10,000 (e.g., 500,000 in LLaMA-3) to preserve phase resolution.

<details>
<summary>中文核心要点与边界提醒</summary>

现代大模型（LLaMA/Mistral/DeepSeek/Qwen）通用标配，复数平面 2D 旋转保持点积内积的纯相对位置依赖。

- rotate_half 的切分实现方式有交错配对与前后半切分两种，必须保证 Q 和 K 的实现完全严格对齐
- RoPE 仅作用于 Query 和 Key，严禁作用于 Value 张量！
- 在长文本扩展时，原始 theta_base=10000 会在高频段分辨率不足，LLaMA-3 将 base 提升至 500000

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/rope-rotary-position-embedding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=rope-rotary-position-embedding)

---

## C3. Attention with Linear Biases (ALiBi) · ALiBi 线性偏置注意力（斜率衰减与外推）

- **Difficulty:** `Medium` · **Time:** `O(S^2) 一次性构建偏置网格` · **Space:** `O(H * S^2) 注意力矩阵偏置`
- **Core Summary:** Add fixed head-specific negative distance biases directly to QK^T logits without vector position embeddings.

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}} - m \cdot |i - j|\right) V
$$

**Numerical Stability & Edge-Case Checklist:**
- Ensure bias penalties are negative and grow with distance |i - j| via positive slopes m.
- FlashAttention-2 kernels accept alibi_slopes directly in fused SRAM evaluation.

<details>
<summary>中文核心要点与边界提醒</summary>

无需位置向量嵌入，直接在 Query-Key 点积上添加静态线性距离惩罚偏置，外推能力极强。

- ALiBi 的惩罚偏置为负值，斜率 m 为正，越远惩罚越大
- 在 FlashAttention-2 中由于融合算子直接在 SRAM 内部计算，支持通过注入 alibi_slopes 变量实现原生硬件加速

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/alibi-attention-linear-biases?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=alibi-attention-linear-biases)

---

## C4. NTK-Aware Scaled RoPE Extrapolation · RoPE 长度外推（NTK-Aware Scaled 动态基频缩放）

- **Difficulty:** `Hard` · **Time:** `O(D) 初始化开销` · **Space:** `O(D) 仅常数频率向量`
- **Core Summary:** Rescale rotary base frequency non-uniformly via NTK intuition to preserve high-frequency local discrimination.

$$
b' = b \cdot \alpha^{\frac{d}{d - 2}}, \quad \theta_i' = \frac{1}{(b')^{2i/d}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Bypass scaling when alpha <= 1 so short contexts retain native base frequencies.
- YaRN builds on NTK scaling by adjusting Softmax temperature to stabilize entropy on very long contexts.
- Dynamic NTK adapts alpha at inference time based on active sequence length.

<details>
<summary>中文核心要点与边界提醒</summary>

解决直接线性插值造成高频信息丢失的缺陷，基于神经正切核理论动态非线性缩放基频。

- alpha <= 1 时不应做任何缩放，退化为原生基底
- 后续进阶方案还包括 YaRN（Yet another RoPE extensioN），通过引入温度系数修正 Softmax 熵增
- 动态 NTK（Dynamic NTK）在推理时可根据实际 prompt 长度实时自适应调节 alpha

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/rope-length-extrapolation-ntk?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=rope-length-extrapolation-ntk)

---
