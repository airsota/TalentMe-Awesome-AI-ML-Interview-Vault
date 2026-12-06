# 💻 Part G · Architectures & Parameter-Efficient Fine-Tuning

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partG) · [← All 105 Kernels](../ML-KERNELS.md)

## G1. Conv2d from Scratch with Stride & Padding · Conv2d 卷积算子纯手写（四层循环实现）

- **Difficulty:** `Medium` · **Time:** `O(B * C_out * H_out * W_out * C_in * Kh * Kw)` · **Space:** `O(B * C_in * (H+2P) * (W+2P)) 填充后的中间张量`
- **Core Summary:** From-scratch 2D sliding-window convolution showing exact output sizing, zero padding, and channel reduction.

$$
H_{\text{out}} = \left\lfloor\frac{H_{\text{in}} + 2P - K_h}{S}\right\rfloor + 1, \quad O_{b, c_{\text{out}}, h, w} = \sum_{c_{\text{in}}} \sum_{i} \sum_{j} X_{b, c_{\text{in}}, h\cdot S + i, w\cdot S + j} W_{c_{\text{out}}, c_{\text{in}}, i, j}
$$

**Numerical Stability & Edge-Case Checklist:**
- Use floor integer division `//` for output spatial dimensions `(H + 2P - Kh) // S + 1`.
- Pad only spatial axes (H, W), never batch or channel axes.
- Optimized libraries lower Conv2d to `im2col + GEMM` matrix multiplication for high throughput.

<details>
<summary>中文核心要点与边界提醒</summary>

计算机视觉底层基石，纯手写前向滑动窗口，清晰展示输出尺寸公式、零填充与通道累加。

- 输出尺寸计算必须使用整数向下取整地板除 //，而非浮点除
- Padding 必须只作用在后两维 (H, W)，绝不能在 Batch 或 Channel 维度上补零
- 工业实现中使用 im2col 将感受野拉平为 (H_out*W_out, Cin*Kh*Kw) 执行矩阵乘，以额外临时显存换取更高访存连续性与 GEMM 算力吞吐

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/conv2d-pure-numpy-implementation?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=conv2d-pure-numpy-implementation)

---

## G2. LoRA (Low-Rank Adaptation) · LoRA 低秩矩阵微调（前向传播与权重合并）

- **Difficulty:** `Easy` · **Time:** `前向仅增加极轻量 O(2 * B * S * D * r) 计算` · **Space:** `可训练参数量压缩 99% 以上（r=8 时仅为千分之几）`
- **Core Summary:** Freeze pretrained weights and learn low-rank bypass updates A*B that merge seamlessly for inference.

$$
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (x A) B, \quad A \in \mathbb{R}^{d \times r}, B \in \mathbb{R}^{r \times k}
$$

**Numerical Stability & Edge-Case Checklist:**
- Initialize B to all zeros so delta-W = 0 at step 0 and pretrained behavior starts intact.
- Multiply `(x @ A) @ B` left-to-right to keep intermediate rank r small instead of materializing `A @ B`.
- Scaling by `alpha / r` helps keep learning-rate tuning stable when changing rank r.

<details>
<summary>中文核心要点与边界提醒</summary>

微软大模型高效微调工业标配，冻结预训练权重，利用低秩矩阵 A 和 B 注入旁路梯度增量。

- B 矩阵必须初始化为纯全零，保证训练首步不破坏原预训练模型性能
- 矩阵乘顺序千万别写反：x @ A @ B 复杂度为 O(B*S*D*r + B*S*r*K)，比先算 A@B 节省巨大算力
- 缩放因子 alpha/r 是超参数，当修改秩 r 时保持 alpha 不变能够减少学习率重调的工作量

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/lora-low-rank-adaptation?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=lora-low-rank-adaptation)

---

## G3. MoE Top-K Routing & Auxiliary Load Balancing Loss · MoE Top-K 门控与负载均衡损失

- **Difficulty:** `Hard` · **Time:** `O(N * D * E + N * E log k) 门控开销远低于 FFN` · **Space:** `O(N * E)`
- **Core Summary:** Route each token to top-k experts while preventing routing collapse via auxiliary load-balancing loss.

$$
G(x) = \mathrm{softmax}(\mathrm{TopK}(x W_g, k)), \quad \mathcal{L}_{\mathrm{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \cdot P_i
$$

**Numerical Stability & Edge-Case Checklist:**
- Re-normalize Top-K expert weights across the selected k candidates so weighted expert outputs stay scaled.
- Keep auxiliary loss coefficient `alpha` modest (e.g., ~0.01) to balance load without degrading routing specialization.
- DeepSeek-V3 replaces aux loss with dynamic per-expert routing biases adjusted outside gradient descent.

<details>
<summary>中文核心要点与边界提醒</summary>

Mixtral / DeepSeek-V3 核心架构，稀疏门控路由分发，辅助负载均衡损失防止专家饿死坍塌。

- Top-K 权重提取后必须在 k 个候选之间再次执行局部 Softmax 重新归一化，保证各专家输出加权和尺度为 1
- 辅助损失系数 alpha 不宜过大（一般 0.01），否则门控会为了均摊而强制把不相关的 Token 分给错位专家，损害主任务性能
- DeepSeek-V3 提出了无需辅助损失的 Auxiliary-loss-free 偏置调优策略，直接在门控上加上自适应 Bias 偏置调整流量

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/moe-topk-gating-load-balancing?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=moe-topk-gating-load-balancing)

---

## G4. adaLN-Zero (Adaptive LayerNorm with Zero Init) · adaLN-Zero（DiT 扩散模型条件注入）

- **Difficulty:** `Medium` · **Time:** `O(B * C * 6D + B * S * D)` · **Space:** `O(B * 6D) 条件调制参数`
- **Core Summary:** Modulate DiT LayerNorm scale/shift and residual gates from conditioning vectors with zero initialization.

$$
y = \alpha \cdot \mathrm{Attention}\left((1 + \gamma) \cdot \mathrm{LN}(x) + \beta\right) + x, \quad (\gamma, \beta, \alpha) \sim \mathrm{MLP}(c)
$$

**Numerical Stability & Edge-Case Checklist:**
- Zero-initialize the conditioning MLP output layer so every block begins as an identity residual pass.
- Apply scale as `(1 + gamma)` so `gamma = 0` starts cleanly at unit scale `1.0`.

<details>
<summary>中文核心要点与边界提醒</summary>

Sora / DiT 核心，基于时间步与标签条件动态生成缩放、平移与残差门控参数，全零初始化保证初始等价于恒等映射。

- MLP 输出层必须全零初始化，保证训练第 0 步网络处于平稳恒等映射
- 采用 (1 + gamma) 的形式使得 gamma 初始化为 0 时对应 1.0 的标准缩放，不会导致特征瞬间归零

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/adaln-zero-dit-conditioning?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=adaln-zero-dit-conditioning)

---

## G5. Pre-LN Transformer Residual Block Assembly · Pre-LN Transformer 残差块装配（完整层实现）

- **Difficulty:** `Medium` · **Time:** `O(B * S^2 * D + B * S * D^2)` · **Space:** `O(B * S * D)`
- **Core Summary:** Place normalization before Attention and FFN inside residual branches to preserve a clean residual gradient path.

$$
x = x + \mathrm{MHA}(\mathrm{LN}(x)), \quad x = x + \mathrm{MLP}(\mathrm{LN}(x))
$$

**Numerical Stability & Edge-Case Checklist:**
- Always apply a final normalization layer (`norm_f`) after the last Pre-LN block before the LM head.
- Keep the residual trunk un-normalized across layers so early-layer gradients propagate cleanly.

<details>
<summary>中文核心要点与边界提醒</summary>

现代大模型标配层结构，将 LayerNorm/RMSNorm 置于注意力与 MLP 分支内部，主干保留无损纯净残差流。

- Pre-LN 架构在 Transformer 输出最终分类器之前，必须在最末尾补齐一个最后的 Final LayerNorm（如 norm_f），否则主干方差会随层数累加
- 所有归一化均在分支内部完成，残差相加的另一端必须保持纯净输入

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/pre-ln-transformer-block?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=pre-ln-transformer-block)

---

## G6. Vision Transformer (ViT) Patch Embedding · ViT Patch Embedding（图片切片投影与序列化）

- **Difficulty:** `Easy` · **Time:** `O(B * H * W * C * D / P^2)` · **Space:** `O(B * N * D)`
- **Core Summary:** Divide 2D images into non-overlapping P x P patches flattened and projected into Transformer token embeddings.

$$
X \in \mathbb{R}^{H \times W \times C} \to X_p \in \mathbb{R}^{N \times (P^2 \cdot C)}, \quad N = \frac{HW}{P^2}
$$

**Numerical Stability & Edge-Case Checklist:**
- Prepend a learnable `[CLS]` token when doing classification (`(B, N+1, D)`).
- Add positional embeddings before feeding patch tokens into Transformer encoder layers.

<details>
<summary>中文核心要点与边界提醒</summary>

An Image is Worth 16x16 Words 原理，将 2D 图像划分为小切片并展平成 1D Token 序列，单次卷积等价实现。

- 切片展平后通常需要在序列最开头拼接一个可学习的 [CLS] Token，形状变为 (B, N+1, D)
- 必须叠加对应的 1D 或 2D 位置编码后方可送入 Transformer 编码器

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/vit-patch-embedding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=vit-patch-embedding)

---
