# 💻 Part D · Attention Mechanisms & Transformer Blocks

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partD) · [← All 105 Kernels](../ML-KERNELS.md)

## D1. Scaled Dot-Product Attention with Causal Mask · Scaled Dot-Product Attention 与因果掩码

- **Difficulty:** `Easy` · **Time:** `O(B * H * S_q * S_k * D) 经典二次复杂度` · **Space:** `O(B * H * S_q * S_k) 显存瓶颈所在`
- **Core Summary:** Scale dot products by 1/sqrt(d_k) to stabilize Softmax variance and apply a causal mask to block future tokens.

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
$$

**Numerical Stability & Edge-Case Checklist:**
- Use upper-triangular offset k=1 (`np.triu(..., k=1)`) so each token still attends to itself (k=0).
- Fill masked positions with large negative finite values (e.g. -1e9 in FP32, -1e4 in FP16), never NaN.
- Divide by sqrt(d_k) before applying masks and Softmax.

<details>
<summary>中文核心要点与边界提醒</summary>

除以根号 d 保持方差稳定，融入上三角无穷大掩码阻断未来信息泄漏。

- 因果掩码 np.triu 的对角线偏移参数 k=1，绝不能将自身主对角线（k=0）遮蔽
- 掩码值使用 -1e9 或 -1e4（FP16 安全）而不是 np.nan
- 除以 np.sqrt(d_k) 必须在加掩码之前完成

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/scaled-dot-product-causal-attention?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=scaled-dot-product-causal-attention)

---

## D2. Multi-Head Attention (MHA) · Multi-Head Attention 多头注意力（MHA 分头与拼接）

- **Difficulty:** `Medium` · **Time:** `O(B * S^2 * D + B * S * D^2)` · **Space:** `O(B * H * S^2) 注意力矩阵缓存`
- **Core Summary:** Project Q, K, V into parallel attention heads across subspaces, concatenate heads, and project output.

$$
\mathrm{MHA}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h) W^O
$$

**Numerical Stability & Edge-Case Checklist:**
- Maintain contiguous memory layout (`.contiguous()` in PyTorch) before reshaping concatenated heads.
- Production layers often fuse W_q, W_k, W_v into one (D, 3*D) linear projection for fewer GEMM calls.

<details>
<summary>中文核心要点与边界提醒</summary>

输入线性映射切分多头、多子空间并行计算、拼接输出残差降维，Transformer 骨架核心。

- 分头置换后，在恢复连续内存前必须保证 reshape 维度对齐，在 PyTorch 中需显式调用 .contiguous()
- 工业实现通常将 W_q, W_k, W_v 拼接为单一大矩阵 (D, 3*D) 执行单次 GEMM 提高吞吐

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/multi-head-attention-mha?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=multi-head-attention-mha)

---

## D3. Grouped-Query & Multi-Query Attention · GQA / MQA 分组查询注意力（共享 KV 头）

- **Difficulty:** `Medium` · **Time:** `O(B * H_q * S^2 * D_k) 计算量微弱节省` · **Space:** `KV Cache 显存开销降为原先的 H_kv / H_q`
- **Core Summary:** Share K/V heads across Query head groups (GQA/MQA) to cut autoregressive KV-cache footprint and memory bandwidth.

$$
H_Q \text{ 个 Query 头分为 } G \text{ 组，每组共享 } 1 \text{ 个 Key/Value 头，KV 显存缩减至 } \frac{1}{H_Q / H_{KV}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Optimized CUDA/Triton kernels index K/V heads via modular arithmetic without copying repeated tensors.
- Store only H_kv heads in KV cache, reducing cache memory to H_kv / H_q of standard MHA.

<details>
<summary>中文核心要点与边界提醒</summary>

大幅降低自回归解码阶段 KV Cache 显存占用的关键创新，MHA 到 MQA 的完美折中。

- 在实际底层 CUDA / Triton 实现中，无需物理上执行 repeat 显存拷贝，直接在读取指针寻址时做模运算索引即可
- KV Cache 存储时只需存储原始的 H_kv 形状，显存占用严格减少为 H_kv / H_q

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/gqa-mqa-grouped-query-attention?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=gqa-mqa-grouped-query-attention)

---

## D4. KV Cache Autoregressive Generation Loop · KV Cache 自回归生成推理（增量更新与状态拼接）

- **Difficulty:** `Hard` · **Time:** `Decode 单步计算复杂度仅 O(S * D)，极大加速生成速度` · **Space:** `O(B * H * S * D) 随序列长度线性持久驻留显存`
- **Core Summary:** Cache past Keys and Values so decoding steps attend in O(t) incrementally instead of recomputing O(t^2) history.

$$
K_{\text{new}} = \mathrm{Concat}(K_{\text{past}}, K_t), \quad V_{\text{new}} = \mathrm{Concat}(V_{\text{past}}, V_t), \quad Q_t \in \mathbb{R}^{B \times 1 \times D}
$$

**Numerical Stability & Edge-Case Checklist:**
- Single-token decode queries only attend to prior cached keys, so an explicit triu mask matrix is unnecessary.
- Serving engines (like vLLM) pair KV cache with PagedAttention blocks to minimize memory fragmentation.

<details>
<summary>中文核心要点与边界提醒</summary>

将自回归推理复杂度由 O(S^2) 降至 O(S) 的工程生命线，Prefill 预填充与 Decode 增量步骤实现。

- Decode 单步时，Query 只有一个词，所有已缓存历史均在其之前，因此在单步推断中因果掩码天然满足，无需增加 triu 掩码矩阵
- 在实际大模型服务框架（如 vLLM）中，为解决动态增长内存碎片问题，普遍采用 PagedAttention 虚拟分页内存管理

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/kv-cache-autoregressive-inference?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=kv-cache-autoregressive-inference)

---

## D5. Cross-Attention Mechanism · Cross-Attention 跨模态/跨序列注意力

- **Difficulty:** `Easy` · **Time:** `O(B * S_q * S_kv * D)` · **Space:** `O(B * H * S_q * S_kv)`
- **Core Summary:** Attend target Queries against external encoder/conditioning Keys and Values across heterogeneous sequence lengths.

$$
Q = X_{\text{dec}} W_Q, \quad K = X_{\text{enc}} W_K, \quad V = X_{\text{enc}} W_V
$$

**Numerical Stability & Edge-Case Checklist:**
- Query length S_q and context length S_kv can differ; scores have shape (S_q, S_kv).
- Apply padding masks over context_mask when encoder/prompt sequences have variable lengths.
- Core mechanism injecting text prompt embeddings into U-Net spatial latents in Stable Diffusion.

<details>
<summary>中文核心要点与边界提醒</summary>

Query 来自解码器/当前序列，Key 与 Value 来自编码器/跨模态提示条件，文本生成与 Diffusion 条件注入基石。

- S_q 与 S_kv 长度可以完全不同，点积矩阵形状为 (S_q, S_kv)
- 编码器/上下文如果是可变长序列（如带 Padding 的文本），需要传入 context_mask 遮蔽无意义填充
- 在 Stable Diffusion 中，Cross-Attention 是将文本 Token 注入 U-Net 图像特征的关键模块

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cross-attention-mechanism?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cross-attention-mechanism)

---

## D6. FlashAttention Online Softmax Block-wise Algorithm · FlashAttention Online Softmax 概念手撕（分块增量归一化）

- **Difficulty:** `Hard` · **Time:** `O(S^2 * D) 计算量与标准注意力相当，但 I/O 访存次数减少为 1/Block_size` · **Space:** `O(S * D) 彻底消除了 O(S^2) 的全局注意力矩阵存储`
- **Core Summary:** Tile Q/K/V into SRAM blocks and merge exact Softmax statistics online without materializing the SxS matrix in HBM.

$$
m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}), \quad l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + e^{\tilde{m} - m_{\text{new}}} \tilde{l}
$$

**Numerical Stability & Edge-Case Checklist:**
- Rescale prior accumulator O_prev by exp(m_prev - m_new) * l_prev / l_new on every block update.
- Initialize running max m to -inf and running denominator sum l to 0.
- Backward pass recomputes attention blocks from Q, K, V, O, and logsumexp rather than storing SxS weights.

<details>
<summary>中文核心要点与边界提醒</summary>

Tri Dao 经典突破，SRAM 分块平铺计算与指数动量增量合并，避免向 HBM 回写 N×N 注意力矩阵。

- 更新公式中前一轮输出需要乘以 (l_prev * p_prev) / l_new 进行重新归一化
- 初始化时 m 置为 -inf，l 置为 0
- 在反向传播时，FlashAttention 不保存中间注意力矩阵，而是重新执行一次单块前向（Recomputation），以计算时间换巨大的显存空间

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/flashattention-online-softmax?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=flashattention-online-softmax)

---
