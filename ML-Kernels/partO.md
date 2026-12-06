# 💻 Part O · BA-to-Python Data Science & Stats Kernels

> **6 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partO) · [← All 105 Kernels](../ML-KERNELS.md)

## O1. Vectorized Cumulative Cohort ARPU Matrix (SQL to NumPy) · 向量化 Cohort 累计 ARPU 三角阵（SQL GroupBy → NumPy）

- **Difficulty:** `Easy` · **Time:** `O(U + E + C*W)` · **Space:** `O(C*W)`
- **Core Summary:** Replace slow Python loops and SQL self-joins with np.bincount, np.add.at scatter-add, and np.cumsum for exact LTV triangle matrices.

$$
$$\text{ARPU}_{c,t} = \frac{\sum_{u \in c} R_{u,t}}{|\{u \in c : \text{active}_{u,0}\}|},\quad t \in [0, W]$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Always divide by initial cohort size rather than active daily survivors to prevent survivorship bias
- Use np.add.at instead of fancy-indexed += so duplicate (cohort, day) collisions sum accurately
- Filter negative offsets from clock skew and mask unobserved future days with NaN in production dashboards

<details>
<summary>中文核心要点与边界提醒</summary>

不用 Python 双重循环，用 np.bincount 与 np.add.at + np.cumsum 在毫秒级构建百万级留存 LTV / Cumulative ARPU 矩阵。

- 必须使用注册初始分母 cohort_sizes 做除法，切忌用当期活跃人数代替导致幸存者偏差
- 用 np.add.at 而非直接 rev_mat[c, t] += r，否则同一索引重复写入会丢失增量
- 过滤掉 event_offset < 0（脏数据时间戳回拨）或超过窗口期的异常事件

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/vectorized-cohort-arpu-matrix?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=vectorized-cohort-arpu-matrix)

---

## O2. Simpson's Paradox Detector & Kitagawa Funnel Decomposition · 辛普森悖论检测与 Kitagawa 漏斗拆因（Rate vs Mix Effect）

- **Difficulty:** `Medium` · **Time:** `O(K)` · **Space:** `O(K)`
- **Core Summary:** Decompose aggregate KPI shifts exactly into pure within-segment Rate Effect and traffic Mix-Shift Effect using symmetric Kitagawa-Blinder weights.

$$
$$\Delta R_{\text{total}} = \sum_k \bar{w}_k (p_{B,k} - p_{A,k}) + \sum_k \Delta w_k \left(\frac{p_{A,k}+p_{B,k}}{2}\right)$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Assert rate_effect + mix_effect equals total_diff within floating tolerance 1e-9
- Prefer symmetric Kitagawa midpoint weights over one-sided Oaxaca decomposition to stay order-invariant
- Flag Simpson's paradox whenever every subgroup moves opposite to the aggregate headline metric

<details>
<summary>中文核心要点与边界提醒</summary>

实现北极星指标大盘异动的对称 Kitagawa 分解，精确分离「各细分转化率变化」与「流量结构 Mix-Shift 漂移」并捕获辛普森悖论。

- 校验 rate_effect + mix_effect 与 total_diff 残差小于 1e-9 确保无拆因漏项
- 使用对称平均权重 0.5*(w_a+w_b) 避免经典 Oaxaca 分解的方向依赖残差
- 检测每个细分组同向变化与总盘趋势相反时的辛普森悖论标志

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/simpsons-paradox-funnel-attribution?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=simpsons-paradox-funnel-attribution)

---

## O3. CUPED A/B Variance Reduction with Pooled Covariate Control · CUPED 试验方差缩减与全局协方差最优系数估计

- **Difficulty:** `Medium` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Implement unbiased CUPED estimation for A/B experiments and see how reducing variance by rho^2 mirrors baseline subtraction in RL policy gradients.

$$
$$\tilde{Y}_i = Y_i - \theta(X_i - \bar{X}),\quad \theta^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)},\quad \frac{\text{Var}(\tilde{Y})}{\text{Var}(Y)} = 1 - \rho_{XY}^2$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Use strictly pre-exposure covariates X_pre to prevent post-treatment collider bias
- Estimate theta on pooled treatment+control samples rather than separately per arm
- Impute missing X_pre for brand-new users with global mean so sample selection remains unbiased

<details>
<summary>中文核心要点与边界提醒</summary>

手写实现可控实验 CUPED（Controlled-experiment Using Pre-Experiment Data），用全局最优 theta 使样本需求减少 50%+ 且保证无偏。

- 必须使用实验曝光前的历史协变量 X_pre，绝对不能用曝光后可能受干预污染的变量
- theta 应在 Treatment 与 Control 合并池（pooled）上估计以防止样本均值泄露偏差
- 新用户缺失历史 X_pre 时需赋全局均值或分组单独回归，避免空值丢行导致选择偏差

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cuped-ab-variance-reduction?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cuped-ab-variance-reduction)

---

## O4. Vectorized Out-of-Order Event Stream Sessionization (SQL LAG to NumPy) · 无 SQL 窗口函数手写乱序事件流 Session 切分算子

- **Difficulty:** `Easy` · **Time:** `O(N log N)` · **Space:** `O(N)`
- **Core Summary:** Reconstruct session IDs from unordered clickstream events using np.lexsort, lagged gap flags, cumsum, and inverse permutation scatter.

$$
$$\text{new\_session}_i = \mathbb{I}\left(u_i \neq u_{i-1} \lor (t_i - t_{i-1}) > \tau_{\text{gap}}\right)$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Remember np.lexsort prioritizes the last key in the tuple
- Scatter back via out[order] so downstream feature columns stay aligned with caller rows
- Handle zero-event empty inputs cleanly without indexing errors

<details>
<summary>中文核心要点与边界提醒</summary>

使用 np.lexsort 对多键（User + Timestamp）乱序日志排好序后一步差分 + cumsum 完成 Session ID 标注并按原顺序还原。

- 注意 np.lexsort((secondary, primary)) 参数中主键在最后，次键在前面
- 输出必须按 inverse permutation 还原到调用方原始行序，否则后续 join 会错位
- 处理同一时间戳连续并发事件的稳定排序边界

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/session-window-reconstruction-python?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=session-window-reconstruction-python)

---

## O5. K-Means++ D-Squared Initialization for RFM & Codebooks · K-Means++ D² 采样初始化（RFM 客群聚类与 Vector Quantization）

- **Difficulty:** `Medium` · **Time:** `O(K * N * D)` · **Space:** `O(N + K*D)`
- **Core Summary:** Implement K-Means++ seeding with distance-squared probability sampling and O(ND) incremental nearest-distance tracking.

$$
$$P(x_i) = \frac{D(x_i)^2}{\sum_j D(x_j)^2},\quad D(x_i) = \min_{c \in \mathcal{C}} \|x_i - c\|_2$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Standardize skewed RFM features (log1p + z-score) prior to Euclidean clustering
- Guard against zero total squared distance on deduplicated or identical-point datasets
- Maintain running min_sq_dist instead of recomputing full pairwise (N, k) distance matrices each step

<details>
<summary>中文核心要点与边界提醒</summary>

手写实现带 $D^2$ 距离平方概率分布的 K-Means++ 质心初始化，并用增量最小值维护加速距离更新，避免重复扫描已选质心。

- 必须先对 RFM 等量纲差异大的特征做 Z-Score 或 log1p 归一化后再跑欧氏距离
- 若样本存在大量完全重复点导致 total <= 1e-12，须做好除零兜底
- 维护增量 min_sq_dist 避免每轮重复计算 N×i 个点对距离矩阵

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/kmeans-plus-plus-seeding-rfm?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=kmeans-plus-plus-seeding-rfm)

---

## O6. Robust Data Contract Gate (NaN Rate + Median-MAD Z-Score) · 抗离群鲁棒数据契约门禁（NaN 率 + Median-MAD Z-Score）

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Build an outlier-resistant ingestion quality gate combining null-rate checks with a 50%-breakdown Median-MAD robust Z-score.

$$
$$\text{MAD} = \text{median}(|x - \tilde{x}|),\quad z_{\text{robust}} = \frac{0.6745(x - \tilde{x})}{\text{MAD}}$$
$$

**Numerical Stability & Edge-Case Checklist:**
- Compute null rates and slice ~np.isnan before calling np.median so NaNs do not poison aggregates
- Handle zero-MAD constant distributions explicitly to avoid division by zero
- Hold previous healthy snapshots and quarantine failing batches rather than overwriting serving tables

<details>
<summary>中文核心要点与边界提醒</summary>

使用中位数与绝对中位差（MAD）取代易被极值拉偏的均值方差，构建上线前数据批量契约门禁拦截上游脏表与 NaN 激增。

- 先统计 NaN 占比与剔除后再算 median/MAD，否则 np.median 会传播 NaN
- 当超过半数样本相同导致 MAD == 0 时需提供兜底退化判断，切勿除以零
- 注意区分空批次与空值超限的不同告警原因以便 Data On-Call 快速定位

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/data-contract-null-outlier-gate?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=data-contract-null-outlier-gate)

---
