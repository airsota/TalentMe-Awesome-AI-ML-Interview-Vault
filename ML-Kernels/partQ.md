# 💻 Part Q · AI Infra Hardware & Memory Scheduling

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partQ) · [← All 105 Kernels](../ML-KERNELS.md)

## Q1. GPU Roofline Arithmetic Intensity & Ridge-Point Analyzer · GPU Roofline 计算强度与 Ridge Point 瓶颈诊断器

- **Difficulty:** `Medium` · **Time:** `O(1)` · **Space:** `O(1)`
- **Core Summary:** Calculate hardware ridge points and classify GEMM shapes as HBM memory-bound vs TensorCore compute-bound from first principles.

$$
$$I = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}},\quad I_{\text{ridge}} = \frac{\text{Peak FLOPS}}{\text{Peak HBM Bandwidth}},\quad T_{\text{ideal}} = \max\left(\frac{\text{FLOPs}}{P_{\text{comp}}},\; \frac{\text{Bytes}}{B_{\text{mem}}}\right)$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Match byte widths carefully (2 for FP16/BF16, 1 for FP8/INT8) when turning elements into bytes
- Use ridge point peak_tflops / hbm_bandwidth to derive the exact crossover intensity
- Recognize that increasing batch size M or fusing elementwise ops shifts workloads rightward on the roofline

<details>
<summary>中文核心要点与边界提醒</summary>

根据硬件峰值 FLOPS 与 HBM 带宽计算硬件拐点 Ridge Point，定量诊断任意 GEMM 是 Memory-Bound（Decode）还是 Compute-Bound（Prefill）。

- 严格区分 TFLOPS 与 TB/s 单位对齐（2 字节 FP16/BF16 vs 1 字节 FP8）
- 实际内核还要考虑 L2 Cache 命中率及非对齐 TensorCore Padding 惩罚
- 增大 Batch M 或合并小算子（Kernel Fusion）是跨越 Ridge Point 的核心工程手段

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/roofline-arithmetic-intensity-bound?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=roofline-arithmetic-intensity-bound)

---

## Q2. Contiguous KV Memory Defragmentation vs PagedAttention · 显存碎片压缩与 PagedAttention 页式零碎片设计对照

- **Difficulty:** `Hard` · **Time:** `O(N log N)` · **Space:** `O(N)`
- **Core Summary:** Simulate greedy contiguous memory compaction overhead to understand why PagedAttention's non-contiguous paging eliminates external fragmentation.

$$
$$\text{FragRatio} = \frac{\sum_{\text{free}} b_j - \max_{\text{free}} b_j}{\text{TotalFree}}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Sort blocks ascending by start offset before compacting leftward so copies never overwrite unread spans
- Quantify relocation bytes moved to prove why paging beats stop-the-world compaction
- Keep block sizes near 16–32 tokens to balance internal waste against coalesced HBM loads

<details>
<summary>中文核心要点与边界提醒</summary>

模拟连续显存分配产生外部碎片后需触发 Compaction 搬运代价，对比解释为何 PagedAttention 物理非连续分页彻底消灭外部碎片。

- 拷贝前必须按原起始位置由小到大排序（左移覆盖安全），避免后段尚未读取即被覆盖
- 即使采取左压缩，线上搬迁大块 KV 依然触发 GPU Stall；页式非连续映射才是更优解
- 检测连续空闲最大块，避免新大 Prompt 在未压缩前假性 OOM

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/kv-cache-slab-defragmentation?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=kv-cache-slab-defragmentation)

---

## Q3. CUDA Dual-Stream Compute & Communication Overlap Simulator · CUDA 双流计算-通信流水掩盖（Compute/AllReduce Overlap）仿真

- **Difficulty:** `Medium` · **Time:** `O(L)` · **Space:** `O(1)`
- **Core Summary:** Model compute-vs-NCCL two-stage stream pipelining to quantify makespan reduction via asynchronous event-synchronized gradient/activation overlap.

$$
$$T_{\text{step}} = \sum_{\text{tiles}} \max(t_{\text{comp}, i},\; t_{\text{comm}, i-1}) + \text{Prologue/Epilogue}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Enforce stream synchronization boundaries (t_comm_ready = max(t_comm_end, t_comp_end)) so transfers never race compute
- Avoid overly tiny micro-tiles whose kernel-launch overhead and lower TensorCore occupancy outweigh overlap
- Bucket backward gradients in reverse layer execution order

<details>
<summary>中文核心要点与边界提醒</summary>

构建两阶段流水线时间戳追踪器，定量计算异步 NCCL Stream 与 Compute Stream 重叠带来的端到端步长节省。

- 必须记录通信流依赖前置计算的 Event（cudaStreamWaitEvent），切忌直接无同步发射导致读取半成品梯度
- 若计算流切太细（如过度分块 micro-GEMM），可能因 SM 占用率与 NCCL Launch 开销反降总性能
- 反向场景下按计算倒序（由深层到浅层）立即触发 Buckets All-Reduce 可最大化前向尾流重叠

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cuda-dual-stream-overlap-scheduler?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cuda-dual-stream-overlap-scheduler)

---

## Q4. Speculative Decoding Expected Speedup & Optimal Gamma Calculator · 投机采样期望吞吐增益模型与 Gamma 最优步长分析

- **Difficulty:** `Medium` · **Time:** `O(1)` · **Space:** `O(1)`
- **Core Summary:** Model expected accepted tokens (1 - alpha^(gamma+1))/(1 - alpha) over relative verification step cost to pick optimal draft lookahead gamma.

$$
$$E[\text{Tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha},\quad \text{Speedup} = \frac{E[\text{Tokens}]}{\gamma \cdot c + 1}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Verify speedup > 1.0 before enabling; oversized gamma with low alpha wastes verification FLOPs
- Monitor batch size saturation: under compute-bound high concurrency, target verification cost grows linearly with gamma
- Pair rejection-sampling acceptance guarantees with exact target-distribution fidelity

<details>
<summary>中文核心要点与边界提醒</summary>

根据起草步长 gamma、平均接受率 alpha 与草稿/主模型开销比 c，定量计算单步无损投机解码预期产出与端到端加速比。

- 记住草稿步长 gamma 并非越大越好，接受率下降会使尾部验证白跑浪费预算
- 线上 Batch Size 扩大进入 Compute-Bound 后，主模型并行校验 gamma+1 个 token 的代价不再约等于 1，增益会随并发显著收缩
- 严格使用损失矫正采样规则保障输出分布与原 Target Model 完全一致（无损）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/speculative-decoding-acceptance-speedup?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=speculative-decoding-acceptance-speedup)

---

## Q5. Edge GGUF VRAM & Max Context Length Capacity Planner · 端侧 GGUF / 消费卡推理显存与最大上下文窗口精确规划器

- **Difficulty:** `Easy` · **Time:** `O(1)` · **Space:** `O(1)`
- **Core Summary:** Compute exact static quantized weight footprint, GQA KV-cache scaling, and maximum context window fitting within edge/consumer VRAM limits.

$$
$$\text{VRAM} = M_{\text{weights}}(\text{bpw}) + M_{\text{KV}}(L, n_{\text{kv}}, d_h, S_{\text{ctx}}, B) + M_{\text{act}}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Multiply KV bytes by n_kv_heads rather than total n_q_heads on GQA architectures
- Include quantization metadata overhead (e.g. 4.85 bpw vs nominal 4.0) and GiB 1024^3 conversions
- Leave fixed runtime scratchpad headroom (~0.8–1.5 GB) for activations and CUDA graph buffers

<details>
<summary>中文核心要点与边界提醒</summary>

给定模型参数规模、量化位宽（bpw）、GQA KV 头数与硬件显存上限，精确拆解静态权重、动态 GQA KV Cache 与最大可支撑上下文长度。

- 切记 GQA 结构使用 n_kv_heads 而不是总 n_q_heads 来估算 KV Cache
- 计算带宽/容量均使用二进制 GiB (1024^3) 与 bits/8 转换，避免 GB 与 GiB 差出 7% 引发爆卡
- 超长上下文（>32K）下 KV Cache 极易反超模型静态权重，需同时考虑 FP8/Q8_0 KV 量化

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/edge-gguf-vram-context-planner?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=edge-gguf-vram-context-planner)

---

## Q6. LLM Gateway Anti-Cascade Load Shedding & KV Preemption Gate · 推理网关防雪崩水线门控（KV 高水位拒载 + 高优抢占退避）

- **Difficulty:** `Hard` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Simulate high-watermark KV admission control, queue-wait SLA load shedding, and priority preemption to prevent continuous-batching OOM cascades.

$$
$$\text{Admit}(r) \iff U_{\text{KV}} + K(r) \le \tau_{\text{high}} \land \text{EstQueueWait} + T_{\text{prefill}}(r) \le \text{SLA}_{p99}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Reserve 10–15% KV headroom exclusively for in-flight autoregressive token expansion
- Decide carefully between CPU-swap vs stateless recomputation upon preemption
- Pair early 429 shedding with Retry-After headers so client retries do not amplify saturation

<details>
<summary>中文核心要点与边界提醒</summary>

模拟高负载推理调度器在 KV 显存逼近高水位或预估排队超时时的准入拒载（Load Shedding）与高优请求抢占（Preemption），避免全群连环 OOM 雪崩。

- 必须保留 10%~15% 显存安全垫给存量运行请求自回归吐字增长（每步新申请块）
- 区别可重算 Recompute Preemption 与 Swap-to-CPU：小批重算常比 PCIe 来回搬迁 KV 更快
- 返回 429 时附带 Retry-After 指导上游指数退避，切断重试放大器

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/oom-tail-latency-admission-shedder?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=oom-tail-latency-admission-shedder)

---
