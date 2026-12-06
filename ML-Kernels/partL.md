# 💻 Part L · Classical ML & Statistical Simulation

> **8 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partL) · [← All 105 Kernels](../ML-KERNELS.md)

## L1. K-Means Clustering from Scratch · K-Means 聚类算法（距离矩阵与质心迭代更新）

- **Difficulty:** `Medium` · **Time:** `O(iters * N * K * D)` · **Space:** `O(N * K + K * D)`
- **Core Summary:** Unsupervised K-Means clustering alternating nearest-centroid assignment and cluster-mean updates.

$$
r_{nk} = \begin{cases} 1 & k = \arg\min_j \|x_n - \mu_j\|^2 \\ 0 & \text{otherwise} \end{cases}, \quad \mu_k = \frac{\sum_{n} r_{nk} x_n}{\sum_n r_{nk}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Handle empty clusters cleanly (e.g., re-seed from a random data point) to avoid NaN centroids.
- Use K-Means++ initialization to spread starting centroids and improve convergence.

<details>
<summary>中文核心要点与边界提醒</summary>

无监督聚类经典，交替执行样本分配与质心均值重新计算，直到收敛。

- 若某个簇在迭代中分到 0 个样本（空簇），必须有兜底策略（如重新随机抽取一个数据点作为新质心）
- K-Means++ 初始化策略通过与已知质心距离的平方作为采样概率，显著提升收敛质量与稳定性

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/kmeans-clustering-scratch?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=kmeans-clustering-scratch)

---

## L2. Linear Regression: Closed-Form & Gradient Descent · 线性回归（正规方程闭式解与梯度下降）

- **Difficulty:** `Easy` · **Time:** `闭式解 O(N * D^2 + D^3)；梯度下降 O(iters * N * D)` · **Space:** `O(D^2)`
- **Core Summary:** Linear regression via closed-form normal equation `(X^T X)^-1 X^T y` and full-batch gradient descent.

$$
w^* = (X^\top X)^{-1} X^\top y, \quad \nabla_w \mathcal{L} = \frac{1}{N} X^\top (Xw - y)
$$

**Numerical Stability & Edge-Case Checklist:**
- Prefer `np.linalg.solve` (or `lstsq`) over explicit `np.linalg.inv(A) @ b` for speed and numerical conditioning.
- Standardize heterogeneous feature scales when optimizing with gradient descent.

<details>
<summary>中文核心要点与边界提醒</summary>

机器学习入门第一课，最小二乘正规方程解析解 (X^T X)^-1 X^T y 与全批量梯度下降。

- 使用 np.linalg.solve(A, b) 代替 np.linalg.inv(A) @ b，速度更快且数值精度更高
- 在计算 X^T X 前务必对特征做 Standard Scaling 标准化，否则不同量纲会导致椭圆损失曲面梯度震荡

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/linear-regression-closed-form?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=linear-regression-closed-form)

---

## L3. Logistic Regression with L2 Regularization · 逻辑回归（带 L2 正则化的二分类梯度下降）

- **Difficulty:** `Easy` · **Time:** `O(iters * N * D)` · **Space:** `O(D)`
- **Core Summary:** Binary Logistic Regression optimizing L2-regularized cross-entropy via convex gradient descent.

$$
P(y=1 \mid x) = \sigma(w^\top x + b), \quad \mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \left[y_i \ln p_i + (1 - y_i) \ln (1 - p_i)\right] + \frac{\lambda}{2} \|w\|_2^2
$$

**Numerical Stability & Edge-Case Checklist:**
- Clip logits safely before exp/sigmoid and compute log-loss stably to prevent underflow/overflow.
- Exclude the bias term `b` from L2 weight regularization so baseline class priors remain unbiased.

<details>
<summary>中文核心要点与边界提醒</summary>

广告点击与风控打分基石，对数几率 Sigmoid 映射与对数似然凸优化。

- Sigmoid 前必须对 logits 进行数值截断 np.clip(z, -88.0, 88.0)
- 偏置项 b 绝对不能施加 L2 正则化惩罚，否则会限制模型对整体正负样本先验比例的拟合

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/logistic-regression-l2?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=logistic-regression-l2)

---

## L4. Principal Component Analysis (PCA) · PCA 主成分分析（协方差特征值分解与 SVD）

- **Difficulty:** `Medium` · **Time:** `O(min(N D^2, N^2 D)) SVD 分解开销` · **Space:** `O(N * k)`
- **Core Summary:** Principal Component Analysis projecting centered features onto top-K SVD right singular vectors.

$$
\Sigma = \frac{1}{N} X^\top X = V \Lambda V^\top, \quad X_{\text{proj}} = X V_{:, :k}
$$

**Numerical Stability & Edge-Case Checklist:**
- Always mean-center data (`x - x.mean(axis=0)`) before computing SVD or covariance.
- Compute principal axes via SVD directly rather than squaring condition numbers in `X^T X`.

<details>
<summary>中文核心要点与边界提醒</summary>

无监督降维经典，最大化投影方差并最小化重构误差，SVD 奇异值分解稳健实现。

- PCA 必须先严格执行均值中心化（x - mean），否则第一主成分会被全局均值拉偏
- 使用 SVD 求解比显式计算协方差特征值分解 np.linalg.eigh(X^T X) 的数值条件数更优

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/pca-principal-component-analysis?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=pca-principal-component-analysis)

---

## L5. Bootstrap Resampling & 95% Confidence Interval · Bootstrap 重采样（均值估计与 95% 置信区间）

- **Difficulty:** `Easy` · **Time:** `O(B * N)` · **Space:** `O(B) 保存重采样统计量`
- **Core Summary:** Non-parametric Bootstrap resampling with replacement to construct empirical 95% confidence intervals.

$$
X^{*(b)} \sim \mathrm{Sample}(X, N, \text{replace}=\text{True}), \quad \mathrm{CI}_{95\%} = [\text{Percentile}_{2.5\%}, \text{Percentile}_{97.5\%}]
$$

**Numerical Stability & Edge-Case Checklist:**
- Keep each bootstrap resample size equal to original sample size N with replacement (`replace=True`).
- Effective for metrics lacking simple parametric variance formulas (e.g., medians, P99 latency, AUC).

<details>
<summary>中文核心要点与边界提醒</summary>

非参数统计核心，有放回重采样模拟经验经验分布，计算任意复杂指标（如 AUC、中位数）的置信区间。

- 有放回采样的容量必须与原样本长度完全一致（size=N, replace=True）
- 在 A/B 测试中，Bootstrap 是验证新算法对小众长尾指标（如尾部 99 分位延迟 P99）是否显著优于基线的最稳健手段

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/bootstrap-resampling-confidence-interval?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=bootstrap-resampling-confidence-interval)

---

## L6. Welford's Algorithm for Online Mean & Variance · Welford 在线单遍流式均值与方差算法

- **Difficulty:** `Medium` · **Time:** `O(1) 每次更新仅需常数次加减乘除` · **Space:** `O(1) 仅需维护 count, mean, M2 三个浮点数`
- **Core Summary:** Single-pass Welford online mean and variance updating centered differences to prevent catastrophic cancellation.

$$
\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2, k} = M_{2, k-1} + (x_k - \mu_{k-1})(x_k - \mu_k), \quad s^2 = \frac{M_{2, k}}{k - 1}
$$

**Numerical Stability & Edge-Case Checklist:**
- Multiply `delta = (x - old_mean)` by `(x - new_mean)` using the updated mean.
- Supports O(1) memory streaming and lossless parallel merging via Chan's formula.

<details>
<summary>中文核心要点与边界提醒</summary>

流式实时计算与数值防灾级算法，单遍流式更新均值与二阶差分平方和，彻底根除大数相消导致的灾难性精度截断。

- 注意第二个乘项 delta2 使用的是已经更新后的 new_mean，即 (x - mean_old) * (x - mean_new)
- 完全不需要在内存中保存历史数据点，单机实时监控与边缘计算神器

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/welford-streaming-mean-variance?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=welford-streaming-mean-variance)

---

## L7. Reservoir Sampling Algorithm · 蓄水池抽样（Reservoir Sampling：单遍等概率抽取 k 个样本）

- **Difficulty:** `Easy` · **Time:** `O(N) 单遍流式扫描` · **Space:** `O(k) 严格常驻内存`
- **Core Summary:** Fixed-memory streaming Reservoir Sampling keeping every item with exact uniform probability k/N.

$$
P(\text{Item } i \text{ in reservoir at step } N) = \frac{k}{i} \times \prod_{j=i+1}^N \left(1 - \frac{1}{j}\right) = \frac{k}{N}
$$

**Numerical Stability & Edge-Case Checklist:**
- Sample uniform integer j over inclusive `[0, i]` (`randint(0, i)` or `randrange(i + 1)`) for exact k/(i+1) odds.
- Memory footprint remains fixed at O(k) regardless of stream length N.

<details>
<summary>中文核心要点与边界提醒</summary>

大数据流式处理经典，在总数据量未知甚至无限流中，单遍遍历保证每个样本被选中的概率严格恒为 k/N。

- 生成随机整数的上限必须是 i + 1（即范围为 [0, i]），保证命中概率精确为 k / (i + 1)
- 内存占用极其恒定，永远只驻留 k 个元素

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/reservoir-sampling-stream?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=reservoir-sampling-stream)

---

## L8. Moving Average (Sliding Window & Exponential) · 滑动平均（Moving Average 窗口滑动计算）

- **Difficulty:** `Easy` · **Time:** `O(N) 线性单遍` · **Space:** `O(N)`
- **Core Summary:** Sliding-window Simple Moving Average optimized to O(1) per step via prefix sums.

$$
\mathrm{SMA}_t = \frac{1}{W} \sum_{i=t-W+1}^t x_i = \mathrm{SMA}_{t-1} + \frac{x_t - x_{t-W}}{W}
$$

**Numerical Stability & Edge-Case Checklist:**
- Prefix sums avoid incremental add/subtract floating-point drift on long series.
- Pair with rolling median or trimmed mean when outlier spikes can corrupt baseline signals.

<details>
<summary>中文核心要点与边界提醒</summary>

时间序列分析与实时监控基础，简单滑动窗口均值（SMA）与前缀和常数复杂度优化。

- 浮点数长期使用增量减法累加可能积累微小的浮点舍入漂移，前缀和法可规避长时间累积漂移
- 在实时指标监控中，指数加权移动平均（EWMA）无需保存历史队列，占用显存更低

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/moving-average-window?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=moving-average-window)

---
