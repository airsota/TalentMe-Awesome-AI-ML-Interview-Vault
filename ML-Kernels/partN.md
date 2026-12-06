# 💻 Part N · Data Pipelines & Production SysOps

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partN) · [← All 105 Kernels](../ML-KERNELS.md)

## N1. Cohort Retention Matrix (SQL-to-Python Bridge) · 队列留存矩阵与 SQL->Python 事件流归因

- **Difficulty:** `Easy` · **Time:** `O(E)` · **Space:** `O(U * K)`
- **Core Summary:** Transition from nested SQL self-joins to a single-pass O(E) Python cohort retention matrix with exact user deduplication.

$$
R_k(t) = \frac{|\{u \in C_t : \text{active}(u, t+k)\}|}{|C_t|}, \quad \text{CVR}_{i\to j} = \frac{|S_i \cap S_j|}{|S_i|}
$$

**Numerical Stability & Edge-Case Checklist:**
- Deduplicate unique user IDs per `(cohort, offset)` bucket so multiple events on one day never inflate retention above 100%.
- Clamp offset bounds strictly (`0 <= offset <= max_offset`) to ignore late/corrupted timestamps prior to signup.

<details>
<summary>中文核心要点与边界提醒</summary>

脱离 BI 手工透视表，用 O(E) 一次扫描从行为日志构建精确去重的 Cohort Day-N 留存矩阵。

- 必须按 `user_id` 去重统计每日活跃人数，防止单个高频用户在 Day-1 刷出 >100% 留存率
- 严格约束 `0 <= event_day - signup_day <= max_offset`，过滤历史脏数据回溯导致的负偏移
- 空队列分母做 `denom = 1.0` 零保护避免 NaN 污染下游特征矩阵

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/vectorized-funnel-retention-cohort?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=vectorized-funnel-retention-cohort)

---

## N2. Feature Store Point-in-Time AS-OF Join · Feature Store 无穿越 Point-in-Time AS-OF 拼接

- **Difficulty:** `Medium` · **Time:** `O(F log F + E log F)` · **Space:** `O(F)`
- **Core Summary:** Leakage-free binary-search AS-OF join enforcing strict `feat_ts <= event_ts` and TTL freshness parity with online feature stores.

$$
\text{ASOF}(e_t, F_u) = \arg\max_{f \in F_u : f.\tau \le e_t - \delta_{\text{ttl}}} f.\tau
$$

**Numerical Stability & Edge-Case Checklist:**
- Sort out-of-order feature update logs per entity before building bisect lookup indices.
- Align training `ttl_window` identically with online feature store TTL expiration rules.

<details>
<summary>中文核心要点与边界提醒</summary>

用二分查找实现满足 feat_ts <= event_ts 且受 TTL 有效期约束的 Point-in-Time Join，根治训练数据未来穿越与在线-离线偏差。

- 特征日志到达往往乱序，建立索引前必须按实体分组并以 `feat_ts` 严格升序排序
- 使用 `bisect_right(tss, ets) - 1` 保证相等时间戳（`feat_ts == ets`）生效且不越界
- 训练与线上 Redis 必须配置完全一致的 `ttl_window`，防止线上过期键已淘汰但离线仍无限回溯

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/feature-store-point-in-time-join?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=feature-store-point-in-time-join)

---

## N3. Population Stability Index (PSI) Drift Monitor · 生产特征分布漂移监测：PSI 稳定度指标计算

- **Difficulty:** `Medium` · **Time:** `O((N + M) log B)` · **Space:** `O(B)`
- **Core Summary:** Quantify online vs baseline feature distribution shift using training-derived quantile buckets and clipped symmetric KL divergence.

$$
\text{PSI} = \sum_{b=1}^{B} (p_b - q_b) \ln\left(\frac{p_b}{q_b}\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Always anchor bin edges on the baseline training distribution with `-inf`/`+inf` outer bounds.
- Clip zero-count buckets cleanly with `eps` before taking logarithms.

<details>
<summary>中文核心要点与边界提醒</summary>

基于训练集等频分箱边界计算线上真实流量相对于基线的 PSI（对称 KL 散度），触发模型重训与降级。

- 分箱边界必须且只能由**基线训练集**等频分位数确定（首尾扩展为 $-\infty, +\infty$ 接住线上极端离群值）
- 线上分桶命中率为 0 时必须加 `eps` 截断并重新归一化，否则 $\ln(0)$ 直接产生 `NaN / Inf`
- 离散高基数特征存在重复分位数边界时，生产实现需对重复边做去重或按 Top-K + Other 类别计算

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/population-stability-index-drift?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=population-stability-index-drift)

---

## N4. Prefill / Decode Disaggregated Serving Simulator · Prefill / Decode 分离式推理调度仿真 (DistServe / Mooncake)

- **Difficulty:** `Hard` · **Time:** `O(R log R)` · **Space:** `O(R)`
- **Core Summary:** Simulate disaggregated Prefill (compute-bound) and Decode (memory-bandwidth-bound) pools with explicit KV-transfer latency accounting.

$$
L_{\text{E2E}} = \text{TTFT}_{\text{P}} + L_{\text{KV\_xfer}} + N_{\text{out}} \cdot \text{TPOT}_{\text{D}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Model KV-transfer duration explicitly; disaggregation degrades TTFT when network bandwidth lags HBM.
- Prefer chunked prefill co-location for short-context workloads lacking high-speed RDMA fabrics.

<details>
<summary>中文核心要点与边界提醒</summary>

模拟大模型 Prefill 计算密集池与 Decode 访存密集池解耦调度，消除长提示词 Pre-fill 打断流式解码引起的 TPOT 抖动。

- 必须同时计入 `kv_xfer_dur` 跨机传输延迟，不能假设分离后 KV 免费瞬移
- 若网络带宽成为瓶颈（如单千兆网无 RDMA），PD 分离反而劣化长上下文 TTFT
- 工程实现中常用逐层异步发送 KV Cache（Layer-wise Streaming Transfer）隐藏大部分传输开销

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/prefill-decode-disaggregation-sim?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=prefill-decode-disaggregation-sim)

---

## N5. Multi-Tenant Token Bucket with Pre-Reserve & Settlement · 多租户 LLM TPM 令牌桶预扣减与流式核销限流器

- **Difficulty:** `Medium` · **Time:** `O(1) per op` · **Space:** `O(Tenants)`
- **Core Summary:** Enforce strict LLM TPM fairness across tenants despite unknown stream output lengths via atomic pre-reservation and post-stream settlement.

$$
B(t) = \min\big(C_{\max},\; B(t_0) + (t - t_0)\cdot r\big), \quad \text{reconcile} = T_{\text{reserved}} - T_{\text{actual}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Clamp `elapsed >= 0` to defend against clock jitter across distributed gateway nodes.
- Always trigger `settle` inside a stream `finally` block even when clients abort connections early.

<details>
<summary>中文核心要点与边界提醒</summary>

解决流式 LLM 输出事先未知长度的限流难题：请求发出前按 worst-case 原子预占配额，流结束按实际 usage 多退少补。

- 必须先做 `elapsed = max(0.0, now_s - last_ts)` 保护，避免跨机器轻微时钟回拨扣成负数
- 并发请求发出前必须用 **Pre-Reserve + Post-Settle** 而非事后记账，否则 50 个并发大上下文请求可瞬时穿透日配额
- 客户端中途断开 SSE 连接时必须在服务端 `finally` 块核销已生成 Token，防止预占额度永久泄漏或绕过计费

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/token-bucket-tenant-tpm-limiter?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=token-bucket-tenant-tpm-limiter)

---

## N6. Ring-AllReduce (Reduce-Scatter + All-Gather) · 分布式通信 Ring-AllReduce 两阶段带宽最优仿真

- **Difficulty:** `Hard` · **Time:** `O(N^2)` · **Space:** `O(N^2)`
- **Core Summary:** Simulate two-phase bandwidth-optimal Ring AllReduce achieving asymptotically constant 2S per-rank payload transfer.

$$
V_{\text{Ring}} = 2 \cdot \frac{N - 1}{N} \cdot S_{\text{payload}}, \quad T_{\text{Ring}} = 2(N - 1)\alpha + 2\frac{N - 1}{N}\frac{S}{\beta}
$$

**Numerical Stability & Edge-Case Checklist:**
- Snapshot ring buffers per hop cleanly so in-flight receives never overwrite un-forwarded shard inputs within the same round.
- Fuse tiny gradient tensors into 25MB buckets in real DDP to amortize per-hop network latency $\alpha$.

<details>
<summary>中文核心要点与边界提醒</summary>

模拟并证明 Ring-AllReduce 通过 Reduce-Scatter + All-Gather 实现与节点数 N 渐近无关的 $2(N-1)/N \cdot S$ 通信体积。

- Ring 逻辑环对链路物理最慢一跳高度敏感（Straggler Problem），大型跨机集群常叠加 Tree-AllReduce（NCCL Double Binary Tree）缩短 $\alpha$ 延迟项
- 小张量高频 All-Reduce 受限于启动延迟 $(2N-2)\alpha$，工程中用 **Gradient Bucketing (25MB 桶融合)** 摊平微包延迟
- Reduce-Scatter 写累加前切记用 `next_buf = buf.copy()` 分步双缓冲模拟同步屏障，防止同轮读写竞态

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ring-allreduce-bandwidth-simulator?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ring-allreduce-bandwidth-simulator)

---
