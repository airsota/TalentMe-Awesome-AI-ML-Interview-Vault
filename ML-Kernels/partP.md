# 💻 Part P · MLE Production Engineering & Calibration

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partP) · [← All 105 Kernels](../ML-KERNELS.md)

## P1. Training-Serving Skew Audit via Two-Sample KS Test · 训练-推理特征漂移审计（手写双样本 KS 检验算子）

- **Difficulty:** `Medium` · **Time:** `O((N+M) log(N+M))` · **Space:** `O(N+M)`
- **Core Summary:** Implement a SciPy-free empirical two-sample Kolmogorov-Smirnov test with np.searchsorted to catch training-serving distribution skew.

$$
$$D_{\text{KS}} = \sup_x |F_{\text{train}}(x) - F_{\text{serve}}(x)|,\quad \text{pass} \iff D_{\text{KS}} < c(\alpha)\sqrt{\frac{n+m}{nm}}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Pass side='right' to np.searchsorted to represent right-continuous empirical CDFs P(X <= x)
- Combine statistical thresholds with practical effect-size bounds (e.g. D > 0.05) on multi-million-row streams
- Track NaN-rate divergence separately before dropping NaNs

<details>
<summary>中文核心要点与边界提醒</summary>

不依赖 scipy，纯 NumPy 通过有序数组 np.searchsorted 计算经验 CDF 上确界差距，定位离线训练集与线上推理日志的 Skew。

- searchsorted 务必使用 side='right' 才符合经验 CDF P(X <= x) 的闭区间定义
- 对比超大样本（N > 100 万）时 KS p-value 极易过敏感，需配合 PSI / Wasserstein 效应量使用
- 必须先剔除 NaN 并单独监控训练/线上空值率差异

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/training-serving-skew-ks-audit?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=training-serving-skew-ks-audit)

---

## P2. Dual-Budget Token & Item Batch Packer for Async Embeddings · Token 预算与条数双约束动态组批器（RAG 批量 Embedding 队列）

- **Difficulty:** `Medium` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Pack variable-length documents under simultaneous item-count and token-memory ceilings to maximize GPU throughput without OOM.

$$
$$\text{batches} = \left\lceil \frac{\sum_{i \in B} \text{tokens}_i \le T_{\max} \land |B| \le B_{\max}}{\text{flush}} \right\rceil$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Isolate single oversized items cleanly so they never stall or break loop invariants
- Pair with length sorting over a lookahead buffer to minimize intra-batch padding waste
- Enforce bounded async queue capacity to apply upstream backpressure

<details>
<summary>中文核心要点与边界提醒</summary>

实现按「最大文档条数 + 最大总 Token 显存预算」双重边界切分的微批组包器，防止长文档混入固定 Batch Size 引发 GPU OOM。

- 单条文档本身 token 数超过 max_batch_tokens 时绝不能死循环或丢弃，需单独隔离输出或切片
- 入 GPU 前按批内最大长度做动态 Padding（甚至可事先按长度排序 buckets 再分组以省掉 50% 无效 Padding 计算）
- 配合有界队列（Bounded Queue Backpressure）防止生产者速率远超 GPU 消费导致主机内存爆仓

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/async-bounded-embedding-queue?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=async-bounded-embedding-queue)

---

## P3. ONNX / FP16 / INT8 Export Parity Audit (Cosine & Top-K) · ONNX / FP16 / INT8 导出精度等价性审计（Cosine + Top-K Overlap）

- **Difficulty:** `Medium` · **Time:** `O(B * C log C)` · **Space:** `O(B * C)`
- **Core Summary:** Verify exported runtime outputs against FP32 reference models across max absolute error, cosine similarity, and rank-sensitive Top-K overlap.

$$
$$\text{CosSim}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2},\quad \text{MSE} = \frac{1}{D}\|u - v\|_2^2,\quad \text{TopKOverlap} = \frac{|T_{\text{ref}} \cap T_{\text{export}}|}{K}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Promote both tensors to float64 inside the audit harness so metrics are exact
- Pair cosine similarity with rank-order Top-K agreement and calibration ECE checks
- Pin LayerNorm and Softmax accumulations to FP32 when FP16 drift trips CI

<details>
<summary>中文核心要点与边界提醒</summary>

验证 PyTorch FP32 基准与导出引擎（ONNX Runtime / TensorRT / INT8）输出之间的数值余弦一致性、最大绝对误差及 Top-K 排序重合度。

- 对比前先统一升维至 float64 计算范数与内积，避免在 float16 下审计本身引入溢出误差
- 分类与召回场景中，Top-1/Top-K flip rate 比单纯 MSE 更接近业务线上无损目标
- 针对 LayerNorm 与 Softmax 算子保持 FP32 累加可大幅消减导出漂移

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/onnx-quantization-cosine-parity?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=onnx-quantization-cosine-parity)

---

## P4. Idempotent CDC Incremental Vector Sync Planner · 幂等 CDC 增量向量同步与墓碑集合 Diff 规划器

- **Difficulty:** `Easy` · **Time:** `O(C * L)` · **Space:** `O(C)`
- **Core Summary:** Compute content-addressed SHA-256 diff plans to skip unchanged chunks, upsert new embeddings, and garbage-collect stale tombstones idempotently.

$$
$$h(c) = \text{SHA256}(\text{doc\_id} \parallel \text{chunk\_text}),\quad \text{Delete} = S_{\text{old}} \setminus S_{\text{new}},\quad \text{Upsert} = S_{\text{new}} \setminus S_{\text{old}}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Always upsert new chunks before deleting stale ones to prevent zero-hit search gaps
- Keep positional index as mutable payload metadata when shifting edits shouldn't invalidate downstream hashes
- Ensure retries produce identical vector database state (strict idempotency)

<details>
<summary>中文核心要点与边界提醒</summary>

基于文档内容确定性 SHA-256 指纹计算最小增量计划：未修改切片零成本跳过、变更/新增执行 Upsert、失效旧切片生成 Delete 清单。

- 执行顺序务必先 Upsert 新切片成功后再 Delete 旧切片（Write-Then-Delete），避免查询空窗断档
- 哈希键若包含顺序索引 idx，前部插入会导致后续切片整串错位重算；对超长文档可用纯内容哈希 + 单独位序元数据
- 重复执行同一 Sync 计划必须产生严格一致索引状态（100% 幂等性）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/idempotent-cdc-chunk-diff?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=idempotent-cdc-chunk-diff)

---

## P5. Beta-Bernoulli Thompson Sampling for Cold-Start & Routing · Thompson Sampling 贝塔后验采样探索（冷启动与动态流量分配）

- **Difficulty:** `Medium` · **Time:** `O(T * K)` · **Space:** `O(K)`
- **Core Summary:** Implement conjugate Beta-Bernoulli Thompson Sampling to balance uncertainty exploration and exploitation in RecSys cold-start and model routing.

$$
$$\theta_a \sim \text{Beta}(\alpha_0 + S_a,\; \beta_0 + F_a),\quad a^* = \arg\max_a \theta_a$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Apply exponential decay gamma < 1 to alpha/beta when click preferences shift over time
- Handle delayed conversions carefully so unattributed clicks do not permanently starve true winners
- Aggregate updates in micro-batches under high QPS to avoid lock contention

<details>
<summary>中文核心要点与边界提醒</summary>

实现基于共轭先验 Beta-Bernoulli 更新的 Thompson Sampling 赌博机算子，自动平衡冷启动探索与高 CTR 候选利用。

- 存在延迟反馈（Delayed Feedback）时不能等最终转化才更新；可用点击先更新或按时间窗口折现衰减历史计数
- 若业务 CTR 非平稳漂移（Non-stationary），需加遗忘因子 gamma < 1 对 alpha/beta 做指数衰减
- 线上高并发推理时支持 Batch 更新而不必每单同步锁写

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/thompson-sampling-beta-bandit?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=thompson-sampling-beta-bandit)

---

## P6. Platt Scaling & Expected Calibration Error (ECE) for Ads pCTR · 广告概率校准 Platt Scaling 与预期校准误差 ECE 算子

- **Difficulty:** `Medium` · **Time:** `O(S * N)` · **Space:** `O(N)`
- **Core Summary:** Implement Expected Calibration Error (ECE) and NLL-fitted Platt Scaling to calibrate uncalibrated logits back into true bid-safe probabilities.

$$
$$\hat{p} = \sigma(a \cdot z + b),\quad \text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} |\text{acc}(B_m) - \text{conf}(B_m)|$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Fit calibration parameters strictly on a held-out calibration split rather than training rows
- Include exact 1.0 in the rightmost ECE bin
- Clip pre-sigmoid logits within [-30, 30] to prevent exp() overflow

<details>
<summary>中文核心要点与边界提醒</summary>

手写概率校准指标 ECE（Expected Calibration Error）及单调保序 Platt Scaling（NLL 梯度拟合参数 a, b），修正负采样导致的高估。

- Platt Scaling 必须在独立留出验证集（OOT/Calibration Split）上拟合，不能使用训练集以防过拟合加剧
- 最后一桶边界须包含 1.0（closed interval），防止概率恰好等于 1.0 的样本丢失
- 裁剪 a*logits+b 防 exp 溢出

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/platt-scaling-ece-calibration?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=platt-scaling-ece-calibration)

---
