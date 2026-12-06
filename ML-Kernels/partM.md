# 💻 Part M · LLM Eval & RAG/Agent Ops

> **5 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partM) · [← All 105 Kernels](../ML-KERNELS.md)

## M1. LLM-as-a-Judge Position Swap & Cohen's Kappa · LLM-as-a-Judge 位置消偏与 Cohen's Kappa 校准

- **Difficulty:** `Medium` · **Time:** `O(N * |Labels|)` · **Space:** `O(N)`
- **Core Summary:** Mitigate pairwise judge position bias via order swapping and quantify human-judge agreement beyond chance with Cohen's Kappa.

$$
\kappa = \frac{p_o - p_e}{1 - p_e}, \quad p_e = \sum_{k} \frac{n_{k,1} \cdot n_{k,2}}{N^2}
$$

**Numerical Stability & Edge-Case Checklist:**
- Flag contradictory swapped pairs (e.g., picking first slot twice) as TIE or ambiguous rather than keeping a single pass.
- Guard the denominator (1 - p_e) against division by zero when both raters collapse onto one label.
- Pairwise swaps double judge token cost; calibrate on a golden validation subset before rolling out to large runs.

<details>
<summary>中文核心要点与边界提醒</summary>

通过正反位置交换检测成对裁判的位置偏置，并用 Cohen's Kappa 扣除随机一致率度量人机对齐度。

- 位置互换后若两次都判首位胜出（A, A），决不能取其中一次结果，必须降级为平局或冲突样本
- 当某一方全部输出同一标签且 $p_e \to 1$ 时，分母 $1 - p_e$ 接近 0，必须做零分母保护
- 评测提示词与少样本示例顺序也应平衡正负例，避免引入提示词锚定偏差

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/llm-judge-swap-kappa-calibration?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=llm-judge-swap-kappa-calibration)

---

## M2. Constrained JSON Decoding via FSM Logit Masking · FSM 状态机结构化约束解码（Logit Masking）

- **Difficulty:** `Medium` · **Time:** `O(|V|) 位掩码过滤每步` · **Space:** `O(|States| * |V|) 预编译允许表`
- **Core Summary:** Mask disallowed vocabulary logits per FSM state prior to Softmax so schema-violating tokens receive zero sampling probability.

$$
\tilde{z}_v = \begin{cases} z_v & \text{if } v \in \mathcal{V}_{\text{allowed}}(s_t) \\ -\infty & \text{otherwise} \end{cases}
$$

**Numerical Stability & Edge-Case Checklist:**
- Assert at least one valid token exists in the mask to avoid vacuous masks.
- Precompile state-to-token-bitmask lookup tables offline across full BPE subword vocabularies for sub-millisecond inference overhead.

<details>
<summary>中文核心要点与边界提醒</summary>

在自回归采样前基于有限状态机屏蔽非法 Token 的 Logits，从数学概率层面保证工具调用与 JSON Schema 100% 合法。

- 词表允许掩码若全为 False（状态死锁）必须提前报错诊断，否则全部 `-1e9` 相减做 Softmax 会给出意外均匀分布
- 真实 BPE 分词器中一个 Token 可能跨多个 JSON 字符（如 `": `），工业界需离线预构建 state × vocab 稀疏掩码索引以实现微秒级查表（Jump-Forward Decoding）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/constrained-json-fsm-token-mask?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=constrained-json-fsm-token-mask)

---

## M3. RAG Chunk Boundary Collapse & Overlap Recall Audit · RAG 切分断层（Chunk Boundary Collapse）检测与重叠滑窗审计

- **Difficulty:** `Medium` · **Time:** `O(doc_len / (chunk_size - overlap))` · **Space:** `O(NumChunks)`
- **Core Summary:** Detect evidence tearing across zero-overlap chunk splits and verify sliding-window overlap recovery over golden evidence spans.

$$
\mathrm{Chunk}_i = [i(S - O), \; i(S - O) + S), \quad \text{Containment} = \mathbb{I}(\exists i:\; a \ge c_i^{\text{start}} \land b \le c_i^{\text{end}})
$$

**Numerical Stability & Edge-Case Checklist:**
- Assert `0 <= overlap < chunk_size` so window stride stays strictly positive.
- Prefer structural boundaries (headers/tables) paired with parent-document lookup over blind character cuts.

<details>
<summary>中文核心要点与边界提醒</summary>

模拟并审计固定切片无重叠导致的关键证据跨界撕裂，以及滑动重叠（Overlap）或父子块索引对完整语义召回的修复效果。

- 严格约束 `0 <= overlap < chunk_size`，否则步长 `stride <= 0` 会引发无限死循环
- 对于 Markdown/PDF 表格或代码段，切忌按纯字符硬切，优先按结构分隔符（标题/整张表）+ Parent-Child 回溯完整父块

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/rag-chunk-boundary-recall-audit?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=rag-chunk-boundary-recall-audit)

---

## M4. Agent Tool Loop Breaker & Idempotency Guard · Agent 工具循环熔断与幂等调用护栏

- **Difficulty:** `Medium` · **Time:** `O(|ArgsJSON|) 哈希校验` · **Space:** `O(MaxSteps)`
- **Core Summary:** Enforce bounded execution steps, canonical argument-hash cycle breaking, and idempotency keys to stop runaway retries and duplicate writes.

$$
\text{Execute}(t, k) \iff \text{steps} < S_{\max} \land \text{rep}(t, \text{args}) \le R_{\max} \land k \notin \mathcal{K}_{\text{done}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Always serialize arguments with `sort_keys=True` before hashing so key permutation does not evade loop detection.
- Pair idempotency keys with human-approval checkpoints for destructive or financial write operations.

<details>
<summary>中文核心要点与边界提醒</summary>

针对 ReAct/Tool Agent 常见死循环重复调参、Token 失控与超时重放重复扣款故障，实现步数/循环熔断与幂等键缓存。

- 序列化 `args` 做哈希前必须加 `sort_keys=True`，防止字典键顺序不同绕过重复调用检测
- 区分只读工具与写状态工具：高危写操作应结合人工二次审批断点（HITL Interrupt）与幂等键使用

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/agent-loop-idempotent-guard?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=agent-loop-idempotent-guard)

---

## M5. Semantic Cache & Confidence-Based Cascading Router · 语义缓存拦截与大小模型置信度级联路由

- **Difficulty:** `Medium` · **Time:** `O(M_cache * D + |C|)` · **Space:** `O(M_cache * D)`
- **Core Summary:** Intercept repeat queries via cosine semantic cache and route remaining traffic through small models before escalating uncertain queries.

$$
\text{Route}(x) = \begin{cases} \text{Cache} & \max_c \cos(e_x, e_c) \ge \tau_{\text{cache}} \\ \text{Small} & \max_y P_{\text{small}}(y \mid x) \ge \tau_{\text{conf}} \\ \text{Frontier} & \text{otherwise} \end{cases}
$$

**Numerical Stability & Edge-Case Checklist:**
- Scope semantic cache keys strictly by `tenant_id` and authorization context to prevent cross-tenant data leakage.
- Calibrate small-model probabilities (e.g., Temperature Scaling) and verify entities/numbers on near-match cache hits.

<details>
<summary>中文核心要点与边界提醒</summary>

结合余弦语义缓存拦截与小模型 Softmax 置信度阈值判断，仅对低置信疑难请求升级调用高成本大模型。

- 语义缓存的 Key 必须同时绑定 `tenant_id` 与工具权限状态，绝不能把租户 A 的私有答案跨租户命中返回给租户 B
- 小模型的未校准 Raw Logits 容易“盲目自信”，上线阈值 `conf_threshold` 需在验证集上配合 Temperature Scaling 校准

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cascading-router-semantic-cache?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cascading-router-semantic-cache)

---
