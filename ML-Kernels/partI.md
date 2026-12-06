# 💻 Part I · Inference, Decoding & Quantization

> **8 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partI) · [← All 105 Kernels](../ML-KERNELS.md)

## I1. INT8 Affine & Symmetric Quantization · INT8 仿射与对称量化（Scale 与 Zero-Point）

- **Difficulty:** `Medium` · **Time:** `O(N)` · **Space:** `显存压缩至原先的 1/4`
- **Core Summary:** Map FP32 tensors to INT8 and dequantize back using scale S and zero-point Z.

$$
q = \mathrm{clip}\left(\mathrm{round}\left(\frac{x}{S}\right) + Z, -128, 127\right), \quad \hat{x} = S \cdot (q - Z)
$$

**Numerical Stability & Edge-Case Checklist:**
- Guard `scale = 1.0` when `max == min` (constant tensors) to prevent zero division.
- Cast back to FP32 before applying `(q - Z) * S` during dequantization to prevent int8 wraparound.

<details>
<summary>中文核心要点与边界提醒</summary>

模型推理加速标配，浮点 FP32 到低位整数 INT8 的映射与反量化重构。

- scale 计算时若 max=min（常量数组），必须设安全默认 scale=1.0 防止除零
- 反量化时必须先转回 float32 再做乘减法，否则在 int8 整数内做算术运算极易溢出翻转

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/int8-affine-symmetric-quantization?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=int8-affine-symmetric-quantization)

---

## I2. LLM Generation Sampler (Temperature, Top-K & Top-P) · 大模型生成采样器（Temperature + Top-K + Top-P）

- **Difficulty:** `Medium` · **Time:** `O(V log V) 排序开销，V 为词表大小` · **Space:** `O(V)`
- **Core Summary:** Three-stage LLM decoding sampler combining Temperature scaling, Top-K masking, and Top-P nucleus filtering.

$$
P_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}, \quad \sum_{i \in \mathrm{TopP}} P_i \ge p, \quad \mathrm{TopK}: i \le K
$$

**Numerical Stability & Edge-Case Checklist:**
- Handle `temperature == 0` directly via `argmax` rather than dividing by zero.
- Always retain at least the highest-probability token in Top-P so remaining probabilities never sum to zero.

<details>
<summary>中文核心要点与边界提醒</summary>

现代大模型输出控制核心三剑客，温度调节概率尖锐度，Top-K 截断前 K 项，Top-P 动态核采样累计概率。

- Temperature 为 0 时必须直接分支调用 argmax，绝对不可做除以 0
- Top-P 截断时必须确保至少保留第 1 个最高概率 Token，防止在极端情况下候选全被过滤为 0 导致归一化 NaN

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/llm-generation-sampler?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=llm-generation-sampler)

---

## I3. Speculative Decoding Verification & Accept/Reject · 投机解码（Speculative Decoding 验证与接收拒绝）

- **Difficulty:** `Hard` · **Time:** `大模型调用次数缩减至原先的 1/(1 - 平均接受率)` · **Space:** `需同时在显存中维护大模型和小模型的 KV 缓存`
- **Core Summary:** Verify K draft tokens in one parallel target forward pass with exact acceptance/residual resampling.

$$
\alpha = \min\left(1, \frac{p(x)}{q(x)}\right), \quad \text{Reject Residual: } p'(x) = \frac{\max(0, p(x) - q(x))}{\sum \max(0, p(y) - q(y))}
$$

**Numerical Stability & Edge-Case Checklist:**
- Guard `q_val` denominator with small epsilon (e.g., 1e-12) against division by zero.
- Normalize `max(0, p - q)` cleanly and fall back to `p` if numerical rounding leaves sum <= 0.

<details>
<summary>中文核心要点与边界提醒</summary>

小草稿模型猜测 K 步，大目标模型单次并行验证，在保证输出分布数学无损的同时加速访存受限解码。

- 分母 q_val 加上 1e-12 防除零
- 残差分布求和若为 0（罕见数值截断），直接降级取大模型的 argmax
- 若所有 K 个 Token 全部被接受，可以直接从大模型的第 K+1 个位置免费获得一个 Token，单次验证最多产生 K+1 个词

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/speculative-decoding-verification?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=speculative-decoding-verification)

---

## I4. Beam Search Decoding with Length Penalty · Beam Search 束搜索（束宽更新与长度惩罚）

- **Difficulty:** `Medium` · **Time:** `O(T * B * V)` · **Space:** `O(B * T)`
- **Core Summary:** Maintain top-B partial decoding hypotheses scored with GNMT length penalty normalization.

$$
\mathrm{Score}(y_1, \dots, y_t) = \frac{\sum_{i=1}^t \log P(y_i \mid y_{<i})}{LP(t)}, \quad LP(t) = \frac{(5 + t)^\alpha}{(5 + 1)^\alpha}
$$

**Numerical Stability & Edge-Case Checklist:**
- Move hypotheses hitting `[EOS]` into completed beams while continuing search on active beams.
- Open-ended chat models generally prefer stochastic Top-P / Min-P sampling to avoid repetitive beam output.

<details>
<summary>中文核心要点与边界提醒</summary>

机器翻译与语音识别经典确定性搜索，保持前 Beam_Width 个最高累计对数似然候选路径。

- 一旦候选生成 [EOS] 终止符，需将其移入已完成序列集合（Completed Beams），剩余活跃 Beam 继续向下扩展
- 在大模型开放式自由对话中，Beam Search 容易造成复读机单调重复，现代大模型更倾向于使用 Top-P / Min-P 采样

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/beam-search-decoding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=beam-search-decoding)

---

## I5. PagedAttention KV Block Allocator & Mapping · PagedAttention 物理块分配与虚拟块表映射

- **Difficulty:** `Medium` · **Time:** `O(新增 Token / block_size)` · **Space:** `O(SeqCount * MaxBlocksPerSeq) 块表映射开销，内部碎片 < block_size / 序列`
- **Core Summary:** Allocate non-contiguous fixed-size KV physical blocks on demand via block tables to eliminate external fragmentation.

$$
\text{PhysicalAddr}(t) = \mathrm{BlockTable}\left[\lfloor t / B \rfloor\right] \cdot B + (t \bmod B)
$$

**Numerical Stability & Edge-Case Checklist:**
- Check free block availability before committing partial pops so failed allocations never leak blocks.
- Track reference counts on shared prefix blocks so Copy-on-Write triggers only when sequences diverge.

<details>
<summary>中文核心要点与边界提醒</summary>

模拟虚拟块到离散物理 KV 块的按需分页分配、释放与内部碎片上限控制，打破连续显存预留浪费。

- 空闲块不足时必须回滚已弹出的部分块或预先检查总块数差值，避免 OOM 异常时出现物理块泄漏
- 当多条请求共享系统前缀时，可在物理块上维护引用计数（RefCount > 1），仅在写入分叉时触发 Copy-on-Write

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/paged-attention-block-allocator?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=paged-attention-block-allocator)

---

## I6. Continuous Batching Iteration-Level Scheduler · Continuous Batching 连续批处理调度器

- **Difficulty:** `Medium` · **Time:** `O(|Batch|) 每解码步调度` · **Space:** `O(|Waiting| + |Running|)`
- **Core Summary:** Schedule requests at each decoding iteration so newly queued requests fill freed slots immediately instead of waiting for the longest request.

$$
\sum_{r \in \mathrm{Active}(t)} (\text{prompt}_r + \text{decoded}_{r,t}) \le B_{\mathrm{kv}}, \quad \sum_{r \in \mathrm{Step}(t)} \text{tokens}_{r,t} \le B_{\mathrm{step}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Enforce both batch-count caps and cumulative KV token budgets before admitting new requests.
- Plan preemption (recompute or CPU swap) when active decode lengths outgrow remaining KV cache capacity.

<details>
<summary>中文核心要点与边界提醒</summary>

按 Iteration（单步）维度释放已结束请求并在下一解码步立即插入新请求，消除静态批处理的木桶空转等待。

- 准入判断时除了看条数上限 `max_batch_size`，还必须核对活跃请求的 KV 总预算，防止中途显存 OOM 触发大规模抢占换出
- 当长请求连续占位而突发短请求需要优先进入或发生 KV 满载时，需支持抢占回退（Preemption / Swap / Recompute）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/continuous-batching-scheduler?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=continuous-batching-scheduler)

---

## I7. RadixAttention Prefix Cache Tree & LRU Eviction · RadixAttention 前缀树缓存匹配与 LRU 淘汰

- **Difficulty:** `Hard` · **Time:** `O(|Prompt|) 前缀匹配与插分边` · **Space:** `O(CachedTokens) 基数树压缩节点`
- **Core Summary:** Store shared prompt and multi-turn KV prefixes in a compressed radix tree with edge splitting and ref-counted LRU leaf eviction.

$$
\text{PrefillTokens} = |P| - \mathrm{LCP}(P, \mathcal{T}_{\mathrm{radix}})
$$

**Numerical Stability & Edge-Case Checklist:**
- Increment `lock_ref` along active prefix paths during execution so running requests cannot lose cached blocks.
- Split compressed edges cleanly when a new prompt diverges partway along an existing edge.

<details>
<summary>中文核心要点与边界提醒</summary>

用带边压缩的 Radix 树管理系统提示、多轮对话与 Few-Shot 公共 KV 前缀，支持局部切边分裂与引用计数 LRU 淘汰。

- 正在执行前向的请求必须锁定整条前缀路径的 `lock_ref > 0`，绝不能在计算途中被后台 LRU 淘汰
- 注意部分边命中（edge_match < len(child.tokens)）时，不能直接删除子节点；插入新分支时需原地做 Edge Split

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/radix-prefix-cache-tree?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=radix-prefix-cache-tree)

---

## I8. AWQ Activation-Aware Group-Wise INT4 Quantization · AWQ 激活感知缩放与 Group-Wise INT4 量化

- **Difficulty:** `Hard` · **Time:** `O(B * D_in * D_out)` · **Space:** `分组缩放因子额外开销约 0.5 bit/参数`
- **Core Summary:** Combine group-wise INT4 weight quantization with activation-aware per-channel scaling to reduce rounding loss on salient channels.

$$
Y = X W = (X \cdot \mathrm{diag}(s)^{-1}) (\mathrm{diag}(s) \cdot W), \quad Q(w \cdot s) / s
$$

**Numerical Stability & Edge-Case Checklist:**
- Tune scaling factors carefully; overly large $s$ increases group max and hurts non-salient channels sharing that group.
- Fuse division by $s$ into the preceding LayerNorm/RMSNorm scale parameter so inference adds zero runtime overhead.

<details>
<summary>中文核心要点与边界提醒</summary>

按分组缩小权重量化粒度，并用激活异常通道反比缩放因子降低 INT4 舍入误差在关键通道上的输出放大。

- 显著缩放因子 $s_j$ 不可调得过大，否则同一个量化组内的其余普通权重会被新拉高的 `max_abs` 挤占动态范围而丢失精度
- 与 GPTQ 需要计算 Hessian 逆矩阵逐列更新不同，AWQ 只需在前向校准样本上搜索通道激活均值与最优缩放幂次 $\alpha$

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/awq-activation-aware-quantization?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=awq-activation-aware-quantization)

---
