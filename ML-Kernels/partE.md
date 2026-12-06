# 💻 Part E · Loss Functions Handbook

> **8 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partE) · [← All 105 Kernels](../ML-KERNELS.md)

## E1. Cross-Entropy Loss with Log-Softmax & ignore_index · Cross-Entropy 交叉熵（Log-Softmax 稳定 + ignore_index）

- **Difficulty:** `Easy` · **Time:** `O(N * C)` · **Space:** `O(N * C) 临时指数缓存`
- **Core Summary:** Evaluate cross-entropy safely in log-space via Log-Sum-Exp while masking padded `ignore_index` targets.

$$
\mathcal{L} = -\log \frac{e^{z_y}}{\sum_j e^{z_j}} = -z_y + \max(z) + \log \sum_j e^{z_j - \max(z)}
$$

**Numerical Stability & Edge-Case Checklist:**
- Never compute `-np.log(softmax(logits)[targets])`; tiny probabilities underflow to log(0) = -inf.
- Divide mean loss by valid token count (targets != ignore_index), never total sequence count N.
- Backward gradient is simply (softmax(logits) - one_hot(targets)) / N_valid.

<details>
<summary>中文核心要点与边界提醒</summary>

通过 Log-Sum-Exp 稳定化消除中间概率下溢，支持忽略填充标签 ignore_index 的数值稳定损失算子。

- 绝对不可写成 -np.log(softmax(logits)[range, targets])
- 使用 target != ignore_index 掩码时，mean 归一化分母必须除以有效 Token 数 N_valid，而非总长 N
- 反向传播梯度形式极其优雅：dlogits = (softmax(logits) - one_hot(targets)) / N_valid

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/cross-entropy-loss-stable?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=cross-entropy-loss-stable)

---

## E2. Binary Cross-Entropy with Logits · BCE with Logits Loss（二元交叉熵数值稳定）

- **Difficulty:** `Easy` · **Time:** `O(N) 逐元素计算` · **Space:** `O(N)`
- **Core Summary:** Fuse Sigmoid and BCE via max(x, 0) - x*y + log1p(exp(-|x|)) to prevent overflow and log(0) underflow.

$$
\mathcal{L} = \max(x, 0) - x \cdot y + \log(1 + e^{-|x|})
$$

**Numerical Stability & Edge-Case Checklist:**
- Use `np.log1p(np.exp(-np.abs(x)))` to maintain precision when exp(-|x|) is very small.
- Negate `abs(x)` so the exponent argument is always <= 0, keeping exp bounded in (0, 1].
- Gradient with respect to logits is simply `sigmoid(x) - y`.

<details>
<summary>中文核心要点与边界提醒</summary>

融合 Sigmoid 与 Log 损失，通过 max(x, 0) - x*y + log1p(exp(-|x|)) 消除上下溢溢出风险。

- 必须使用 np.log1p(np.exp(-np.abs(x)))，借助 log1p 保持对小数值的高精度保留
- 使用绝对值 -abs(x) 确保指数输入永不大于 0
- 反向传播梯度形式极简：dlogits = sigmoid(x) - y

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/bce-with-logits-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=bce-with-logits-loss)

---

## E3. Focal Loss for Dense Object Detection · Focal Loss（类别不平衡聚焦因子）

- **Difficulty:** `Medium` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Down-weight easy background examples with (1 - pt)^gamma to address severe class imbalance.

$$
\mathrm{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)
$$

**Numerical Stability & Edge-Case Checklist:**
- Clamp log(pt) inputs away from zero (e.g., eps=1e-12) to avoid -inf.
- Initialize classifier final bias to `-log((1 - pi) / pi)` (e.g., pi=0.01) to prevent early positive-gradient shock.

<details>
<summary>中文核心要点与边界提醒</summary>

何恺明团队解决单阶段检测器正负样本极度失衡的杰作，通过调制因子 (1-pt)^gamma 抑制海量简单负样本。

- 对 log(pt) 必须添加 1e-12 的截断保护，防止数值崩溃
- 在模型初始化时，应将最后一层分类器的 Bias 初始化为 $b = -\log((1 - \pi) / \pi)$（例如 $\pi=0.01$ 时 $b \approx -4.6$），使网络初始输出正类概率趋近于 0.01，防止训练首步被海量背景产生巨大震荡

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/focal-loss-hard-mining?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=focal-loss-hard-mining)

---

## E4. InfoNCE Contrastive Loss · InfoNCE 对比学习损失（Batch 内样本对与温度缩放）

- **Difficulty:** `Medium` · **Time:** `O(B^2 * D)` · **Space:** `O(B^2) 相似度矩阵显存`
- **Core Summary:** Contrastive mutual-information lower-bound loss maximizing cosine similarity along positive batch diagonals.

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{e^{\mathrm{sim}(q, k_+) / \tau}}{e^{\mathrm{sim}(q, k_+) / \tau} + \sum_i e^{\mathrm{sim}(q, k_i^-) / \tau}}
$$

**Numerical Stability & Edge-Case Checklist:**
- L2-normalize embeddings before computing similarities so dot products remain bounded in [-1, 1].
- Positive pairs sit on matrix diagonal [i, i]; off-diagonal entries act as in-batch negatives.
- Larger negative sets / batch sizes tighten the InfoNCE mutual information lower bound.

<details>
<summary>中文核心要点与边界提醒</summary>

SimCLR / MoCo / 对比表示学习核心，互信息下界优化，同行对角线为正样本，其余为负样本。

- 特征必须先做 L2 范数归一化，否则未约束的模长会导致指数溢出
- 矩阵对角线上的元素 $[i, i]$ 对应 $(q_i, k_i)$ 正样本对，其余非对角线元素全为负样本
- Batch Size 越大，InfoNCE 效果越好（负样本库越丰富，互信息下界估计越紧致）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/infonce-contrastive-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=infonce-contrastive-loss)

---

## E5. CLIP Symmetric Contrastive Loss · CLIP 对称对比损失（双向图文匹配）

- **Difficulty:** `Easy` · **Time:** `O(B^2 * D)` · **Space:** `O(B^2)`
- **Core Summary:** Symmetric image-to-text and text-to-image cross-entropy over an N x N similarity matrix.

$$
\mathcal{L} = \frac{1}{2} \left(\mathcal{L}_{\text{I} \to \text{T}} + \mathcal{L}_{\text{T} \to \text{I}}\right), \quad \text{Logits} = (I_{\text{emb}} T_{\text{emb}}^\top) \cdot e^{\ln \tau}
$$

**Numerical Stability & Edge-Case Checklist:**
- Clamp learnable logit_scale upper bound (e.g., ln(100) approx 4.605) to avoid Softmax collapse.
- In distributed setups, gather embeddings cleanly across devices while preserving local gradients.

<details>
<summary>中文核心要点与边界提醒</summary>

OpenAI CLIP 多模态对齐灵魂，图像搜文本与文本搜图像双向交叉熵求和平均。

- logit_scale 必须设 clip 上限（如 np.log(100.0) 约 4.605），防止温度过低导致 Softmax 溢出或梯度爆炸
- 在跨卡分布式训练中，通常只需回传本地卡特征的梯度，对 gathered 的全局矩阵做解耦反传优化

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/clip-symmetric-contrastive-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=clip-symmetric-contrastive-loss)

---

## E6. Triplet Margin Loss with Euclidean Distance · Triplet Margin Loss（三元组边际损失）

- **Difficulty:** `Easy` · **Time:** `O(B * D)` · **Space:** `O(B)`
- **Core Summary:** Metric-learning loss pulling Anchor-Positive closer than Anchor-Negative by at least a distance margin.

$$
\mathcal{L} = \max\left(0, \|a - p\|_2^2 - \|a - n\|_2^2 + \alpha\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Add tiny epsilon inside sqrt or clamp distances safely at zero to keep Euclidean norm gradients finite.
- Pair with semi-hard or hard negative mining so gradients do not vanish early.

<details>
<summary>中文核心要点与边界提醒</summary>

人脸识别与度量学习经典，拉近 Anchor 与 Positive 距离，推远 Negative 距离并保持 Margin。

- 计算范数开方时需注意当输入为 0 时的不可微拐点问题
- 三元组挖掘（Triplet Mining）：在实际训练中，随机负样本容易让损失全变为 0，必须采用 Hard Negative 或 Semi-Hard Negative 挖掘以保持持续梯度流动

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/triplet-margin-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=triplet-margin-loss)

---

## E7. Perplexity (PPL) Calculation · Perplexity (PPL) 困惑度计算

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(1)`
- **Core Summary:** Exponentiated mean negative log-likelihood evaluating autoregressive language-model uncertainty.

$$
\mathrm{PPL} = \exp\left(\frac{1}{N} \sum_{i=1}^N \mathcal{L}_i\right) = \exp(\mathrm{CrossEntropy})
$$

**Numerical Stability & Edge-Case Checklist:**
- Exclude padded/`ignore_index` positions before averaging cross-entropy losses.
- Cap mean_loss (e.g., <= 100) before `exp` during unstable runs to avoid float overflow.

<details>
<summary>中文核心要点与边界提醒</summary>

语言模型最核心的端到端评测指标，平均交叉熵损失的自然对数指数映射。

- 若包含 ignore_index（如 Padding），必须只对有效生成 Token 计算平均损失，不能将填充位计入均值
- 当模型发散损失超过 100 时，直接计算 exp 会报 Overflow，需做上限截断

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/perplexity-ppl-calculation?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=perplexity-ppl-calculation)

---

## E8. Huber Loss & Smooth L1 Loss · Huber Loss / Smooth L1（对异常点鲁棒的回归损失）

- **Difficulty:** `Easy` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Quadratic L2 behavior near zero and bounded linear L1 behavior for large errors to resist outliers.

$$
\mathcal{L}_\delta(a) = \begin{cases} \frac{1}{2} a^2 & |a| \le \delta \\ \delta (|a| - \frac{1}{2} \delta) & |a| > \delta \end{cases}, \quad a = y - \hat{y}
$$

**Numerical Stability & Edge-Case Checklist:**
- Bounding-box detectors (Fast/Faster R-CNN) commonly use Smooth L1 with delta=1.0.
- In PyTorch `SmoothL1Loss`, transition point `delta` is configured via the `beta` parameter.

<details>
<summary>中文核心要点与边界提醒</summary>

误差较小时采用 L2 平滑二次收敛，误差较大时切换为 L1 线性常数梯度，目标检测边界框回归标配。

- Fast R-CNN / Faster R-CNN 采用 Smooth L1 (delta=1.0)，在边框回归中极为稳定
- 在 PyTorch 中，torch.nn.SmoothL1Loss 默认 delta=1.0，可通过 beta 参数调节

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/huber-loss-smooth-l1?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=huber-loss-smooth-l1)

---
