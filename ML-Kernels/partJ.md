# 💻 Part J · RecSys & Search Metrics

> **7 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partJ) · [← All 105 Kernels](../ML-KERNELS.md)

## J1. Factorization Machine (FM) O(kd) Implementation · FM 因子分解机（二阶特征交叉 O(kd) 手撕）

- **Difficulty:** `Hard` · **Time:** `O(B * D * K) 严格线性时间复杂度` · **Space:** `O(D * K) 隐向量存储`
- **Core Summary:** Factorize pairwise feature interactions cleanly from O(k*d^2) down to linear O(k*d) complexity.

$$
\sum_{i=1}^d \sum_{j=i+1}^d \langle v_i, v_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^k \left[ \left(\sum_{i=1}^d v_{i, f} x_i\right)^2 - \sum_{i=1}^d v_{i, f}^2 x_i^2 \right]
$$

**Numerical Stability & Edge-Case Checklist:**
- Initialize latent factors V with small variance (e.g., 0.01) to prevent initial gradient blow-up.
- Pass raw FM logits through Sigmoid for binary CTR click prediction.

<details>
<summary>中文核心要点与边界提醒</summary>

推荐系统经典里程碑，通过代数平方差化简将 O(k*d^2) 的全特征交叉降至 O(k*d) 线性复杂度。

- V 必须使用小方差（如 0.01）初始化，防止二阶交叉在初期产生巨大数值导致发散
- 在实际 CTR 点击率预估中，最后通常通过 Sigmoid 输出预估点击率概率

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/factorization-machine-fm?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=factorization-machine-fm)

---

## J2. AUC-ROC Calculation with Rank Ties Handling · AUC-ROC 排序法实现（并列 Ties 处理）

- **Difficulty:** `Medium` · **Time:** `O(N log N) 排序开销` · **Space:** `O(N)`
- **Core Summary:** Exact O(N log N) ROC-AUC computation via Wilcoxon-Mann-Whitney rank sums with tie averaging.

$$
\mathrm{AUC} = \frac{\sum_{i \in \mathrm{Pos}} \mathrm{Rank}_i - \frac{M(M+1)}{2}}{M \cdot N}
$$

**Numerical Stability & Edge-Case Checklist:**
- Assign average rank to identical scores (ties); arbitrary tie ordering skews binary or discrete-score AUC.
- Return safe fallback (e.g., 0.5) if all labels belong to a single class.

<details>
<summary>中文核心要点与边界提醒</summary>

推荐排序与风控评估核心，从 Wilcoxon-Mann-Whitney 统计检验角度，基于秩排序 O(N log N) 并列均值求解。

- 打分相同时必须赋予平均秩（例如第 2、3 位并列，秩均为 2.5），否则在二值输出或离散打分下计算结果会严重失真
- 全正或全负样本无法定义 AUC，需捕获异常返回 0.5

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/auc-roc-rank-order-ties?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=auc-roc-rank-order-ties)

---

## J3. NDCG@K (Normalized Discounted Cumulative Gain) · NDCG@K 贴现累计增益与理想 IDCG 归一化

- **Difficulty:** `Medium` · **Time:** `O(K log K) 理想排序开销` · **Space:** `O(K)`
- **Core Summary:** Evaluate Top-K ranking quality using exponential relevance gains discounted logarithmically by slot position.

$$
\mathrm{DCG}@K = \sum_{i=1}^K \frac{2^{rel_i} - 1}{\log_2(i + 1)}, \quad \mathrm{NDCG}@K = \frac{\mathrm{DCG}@K}{\mathrm{IDCG}@K}
$$

**Numerical Stability & Edge-Case Checklist:**
- Use `log2(rank + 1)` with 1-based rank (`i + 2` for 0-based indices) so position 0 has denominator `log2(2) = 1`.
- Return `0.0` explicitly when `IDCG == 0` (no relevant items exist).

<details>
<summary>中文核心要点与边界提醒</summary>

搜索排序与大模型 RAG 评测金标准，越靠前的相关结果给予越高的对数位置增益权重。

- discounts 分母必须加 2（即第 0 个位置 $i=0$ 时分母为 $\log_2(0 + 2) = 1$），切忌从 $\log_2(1) = 0$ 开始引发除零崩溃
- 若候选全为无关文档（IDCG=0），必须特判返回 0.0

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ndcg-at-k-ranking?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ndcg-at-k-ranking)

---

## J4. Confusion Matrix, Precision, Recall & Macro/Micro F1 · 混淆矩阵与综合指标（Precision/Recall/F1）

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(1)`
- **Core Summary:** Compute binary confusion matrix counts alongside Precision, Recall, and Macro/Micro F1 scores.

$$
\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}, \quad \mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}, \quad \mathrm{F1} = 2 \cdot \frac{P \cdot R}{P + R}
$$

**Numerical Stability & Edge-Case Checklist:**
- Guard zero denominators (`TP+FP == 0` or `P+R == 0`) by safely returning `0.0`.
- Prioritize Recall when missed positives are costly (fraud/medical), Precision when false alarms hurt UX.

<details>
<summary>中文核心要点与边界提醒</summary>

分类模型评估全家桶，TP/FP/TN/FN 纯手写矩阵构建，精确率、召回率与 Macro/Micro 调和平均。

- 分母为 0（如模型预测全为 0 导致 TP+FP=0）时必须安全分支返回 0.0
- 在极端风控反欺诈场景中，召回率 Recall 往往置于第一优先级（宁可多查，绝不放过）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/confusion-matrix-precision-recall-f1?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=confusion-matrix-precision-recall-f1)

---

## J5. Cosine Similarity & Vector Top-K Retrieval · 余弦相似度矩阵与向量 Top-K 检索

- **Difficulty:** `Easy` · **Time:** `O(N * M * D + N * M)` · **Space:** `O(N * M)`
- **Core Summary:** L2-normalize embeddings and use dot-product GEMM + `argpartition` for fast Top-K cosine retrieval.

$$
\cos(\theta) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = \left(\frac{u}{\|u\|}\right) \left(\frac{v}{\|v\|}\right)^\top
$$

**Numerical Stability & Edge-Case Checklist:**
- Clamp vector norms with `np.maximum(norm, 1e-12)` to prevent NaNs on all-zero vectors.
- Use `np.argpartition` (O(M)) plus small local sort over K items instead of full O(M log M) sort.

<details>
<summary>中文核心要点与边界提醒</summary>

向量数据库与 RAG 检索底层基石，L2 模长归一化与高效 Top-K 堆排序抽取。

- 分母范数使用 np.maximum(norm, 1e-12) 防止全零向量除零产生 NaN
- 使用 np.argpartition 复杂度为 O(M)，避免对全局 M 个元素做 O(M log M) 全排序

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cosine-similarity-vector-topk?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cosine-similarity-vector-topk)

---

## J6. BM25 (Okapi BM25) Ranking Algorithm · BM25 词频检索打分算法（Okapi BM25）

- **Difficulty:** `Medium` · **Time:** `O(|Q| * 命中倒排链长)` · **Space:** `O(词表 + 倒排索引索引空间)`
- **Core Summary:** Sparse lexical scoring balancing saturating term frequencies, IDF rarity, and document length normalization.

$$
\mathrm{Score}(D, Q) = \sum_{q \in Q} \mathrm{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\mathrm{avgdl}}\right)}
$$

**Numerical Stability & Edge-Case Checklist:**
- Use smooth positive IDF (`log((N - df + 0.5)/(df + 0.5) + 1.0)`) to avoid negative IDF terms.
- RAG pipelines commonly combine BM25 and dense vector retrieval using Reciprocal Rank Fusion (RRF).

<details>
<summary>中文核心要点与边界提醒</summary>

搜索引擎与稀疏混合检索（Hybrid Search）王者，融合词频饱和度与文档长度归一化。

- IDF 公式中加 1.0 保证值始终严格大于 0，避免出现负 IDF
- 在现代大模型 RAG 中，BM25 稀疏检索常与 Dense 语义向量通过 RRF（Reciprocal Rank Fusion）倒数排名融合形成混合检索

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/bm25-retrieval-scoring?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=bm25-retrieval-scoring)

---

## J7. Pre-Filtered Hybrid Search with RRF Fusion · Hybrid Search：权限预过滤与 RRF 倒数排名融合

- **Difficulty:** `Medium` · **Time:** `O(M_valid log M_valid) 候选集排序融合` · **Space:** `O(M_valid)`
- **Core Summary:** Apply metadata/ACL pre-filtering before computing Reciprocal Rank Fusion across dense and sparse retrievers to prevent recall collapse.

$$
\mathrm{RRF}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{w_m}{k + \mathrm{rank}_m(d)} \quad (d \in \mathcal{D}_{\text{ACL}})
$$

**Numerical Stability & Edge-Case Checklist:**
- Always filter via `allowed_mask` before Top-K selection under tight tenant ACL or freshness filters.
- Return empty results cleanly when zero records satisfy the pre-filter mask.

<details>
<summary>中文核心要点与边界提醒</summary>

在多租户 ACL 或元数据严格过滤下先做预过滤再计算 Dense 与 Sparse RRF 融合排序，避免后过滤造成 Top-K 召回坍缩。

- 企业多租户 RAG 必须保证先过 ACL `allowed_mask` 再进融合或向量图遍历，避免无权文档占用候选配额或泄露排序信号
- 允许集合为空时必须尽早返回 `[]`，不可在空切片上继续索引

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/hybrid-search-rrf-prefilter?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=hybrid-search-rrf-prefilter)

---
