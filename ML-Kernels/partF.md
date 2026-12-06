# 💻 Part F · Alignment & Reinforcement Learning

> **7 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partF) · [← All 105 Kernels](../ML-KERNELS.md)

## F1. Bradley-Terry Preference Reward Model Loss · Bradley-Terry 奖励模型损失（偏好对数似然）

- **Difficulty:** `Medium` · **Time:** `O(B)` · **Space:** `O(B)`
- **Core Summary:** Pairwise logistic preference loss training reward models to score chosen responses above rejected ones.

$$
\mathcal{L}_{\mathrm{RM}} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right)\right]
$$

**Numerical Stability & Edge-Case Checklist:**
- Compute `-log(sigmoid(r_w - r_l))` as `logaddexp(0, -(r_w - r_l))` to avoid underflow when r_w << r_l.
- Production RLHF often adds tiny score regularization (e.g., 1e-3 * (r_w^2 + r_l^2)) to prevent reward drift.

<details>
<summary>中文核心要点与边界提醒</summary>

InstructGPT / RLHF 奖励模型的核心训练目标，Chosen 胜过 Rejected 标量分差的 Sigmoid 交叉熵。

- 绝对不要写成 -np.log(sigmoid(r_w - r_l))，当 r_w << r_l 时容易下溢崩溃
- 在实际大模型训练中，为防止奖励打分整体无限飘移（Reward Drift），通常会在损失中加入一个小权重正则项（如 0.001 * (r_w^2 + r_l^2)）使其均值固定在 0 附近

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/bradley-terry-reward-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=bradley-terry-reward-loss)

---

## F2. Direct Preference Optimization (DPO) · DPO 直接偏好优化损失（免奖励模型对齐）

- **Difficulty:** `Hard` · **Time:** `O(B * S) 前向计算对数似然` · **Space:** `需在显存中保留 Reference 模型的权重（通常采用 LoRA 共享基底以节省显存）`
- **Core Summary:** Optimize policy alignment directly on preference pairs via implicit rewards, bypassing RL rollouts and reward models.

$$
\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

**Numerical Stability & Edge-Case Checklist:**
- Sum token log-probabilities strictly over completion tokens, masking out prompt tokens.
- Very small beta weakens preference separation; overly large beta pins policy too tightly to reference.
- Monitor chosen vs. rejected log-prob trajectories for absolute likelihood decline (addressed in SimPO/ORPO).

<details>
<summary>中文核心要点与边界提醒</summary>

斯坦福团队里程碑，彻底抛弃独立 Reward Model 与 PPO 采样，显式解析求解直接在策略网络上微调偏好。

- logps 必须是整条回复序列中每一个 Token 的 log_prob 的累加和，且必须忽略 Prompt 部分
- beta 过小（如 0.01）会导致偏好学习缓慢，beta 过大（如 0.5）会导致策略与 Reference 强行绑定失去灵活性
- 当 Chosen 样本的概率持续下降时可能发生退化，近期改进方案（如 SimPO、ORPO）在 DPO 基础上引入了长度归一化与无参考策略优化

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/dpo-direct-preference-optimization?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=dpo-direct-preference-optimization)

---

## F3. PPO Clipped Surrogate Objective Loss · PPO 裁剪代理目标损失（Clipped Surrogate Objective）

- **Difficulty:** `Hard` · **Time:** `O(N)` · **Space:** `O(N)`
- **Core Summary:** Constrained policy-gradient surrogate clipping importance-sampling probability ratios inside [1-eps, 1+eps].

$$
\mathcal{L}_{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}\left[\min\left(r_t(\theta) \hat{A}_t, \, \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]
$$

**Numerical Stability & Edge-Case Checklist:**
- Standardize advantages `(A - mean) / (std + 1e-8)` per batch/rollout to stabilize gradients.
- Detach behavior policy `log_probs_old` so gradients flow only through `log_probs_new`.
- Full PPO combines policy surrogate loss with critic value loss and entropy regularization.

<details>
<summary>中文核心要点与边界提醒</summary>

OpenAI 强化学习基石，通过重要性采样概率比与 [1-eps, 1+eps] 截断防止策略单步更新步子迈太大崩盘。

- 必须先做优势值归一化：advantages = (A - mean) / (std + 1e-8)，保证训练方差稳定
- log_probs_old 必须从计算图中 detach 彻底冻结，绝不传递梯度
- PPO 完整损失还应包含价值网络损失（Value Loss）与熵正则项（Entropy Bonus）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ppo-clipped-surrogate-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ppo-clipped-surrogate-loss)

---

## F4. Group Relative Policy Optimization (GRPO) · GRPO 组内相对优势归一化（DeepSeek 核心免 Critic 架构）

- **Difficulty:** `Medium` · **Time:** `O(B * G) 极轻量纯向量运算` · **Space:** `相比 PPO 节省整整一套 Critic 网络的百亿显存`
- **Core Summary:** Critic-free policy optimization normalizing rewards within a sampled response group per prompt.

$$
\hat{A}_{i, j} = \frac{r_{i, j} - \mathrm{mean}(\{r_{i, \cdot}\})}{\mathrm{std}(\{r_{i, \cdot}\}) + \epsilon}
$$

**Numerical Stability & Edge-Case Checklist:**
- Use adequate group size G (e.g., 8–64) so intra-group mean and std estimates are not too noisy.
- Add `eps` (1e-8) in denominator for degenerate groups where all responses receive identical rewards.
- DeepSeek GRPO pairs group advantages with a non-negative unbiased KL estimator against reference.

<details>
<summary>中文核心要点与边界提醒</summary>

DeepSeekMath / DeepSeek-R1 核心基石，彻底砍掉同等规模的 Critic 价值网络，组内自归一化节省 50% 显存。

- 组大小 G 不宜太小（通常 G >= 8，DeepSeek 采用 64），否则组内标准差估算噪声极大
- 当组内所有采样的奖励完全相同时（如全对或全错），std 为 0，必须加上 eps（1e-8）防止除零错误
- 结合 KL 散度惩罚时，DeepSeek 使用了非负无偏估计器：KL = exp(log_ref - log_pi) - (log_ref - log_pi) - 1

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/grpo-group-relative-policy-optimization?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=grpo-group-relative-policy-optimization)

---

## F5. Generalized Advantage Estimation (GAE) · GAE（广义优势估计）

- **Difficulty:** `Hard` · **Time:** `O(T) 线性逆向遍历` · **Space:** `O(T)`
- **Core Summary:** Balance TD bias and Monte Carlo variance via backward exponential discounting of TD residuals.

$$
\hat{A}_t^{\mathrm{GAE}} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V, \quad \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

**Numerical Stability & Edge-Case Checklist:**
- Iterate strictly backward from T-1 down to 0 so adv_{t+1} propagates correctly.
- Provide T+1 value estimates where terminal value V_T is zeroed on episode termination (`done`).

<details>
<summary>中文核心要点与边界提醒</summary>

通过指数加权移动平均在单步 TD 误差（低方差高偏差）与全蒙特卡洛回报（零偏差高方差）之间达成最优权衡。

- 必须从后往前（reversed range）逆序计算
- values 数组长度必须是 T + 1，最后一个为最终终止状态的价值估计（若为 Done 则为 0.0）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/gae-generalized-advantage-estimation?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=gae-generalized-advantage-estimation)

---

## F6. KL Divergence & Adaptive Penalty · KL 散度与自适应惩罚项（前向 vs 逆向 KL）

- **Difficulty:** `Medium` · **Time:** `O(C)` · **Space:** `O(1)`
- **Core Summary:** Measure asymmetric divergence between probability distributions to regularize RLHF policies near reference.

$$
D_{\mathrm{KL}}(P \parallel Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)} = \mathbb{E}_{x \sim P}[\log P(x) - \log Q(x)]
$$

**Numerical Stability & Edge-Case Checklist:**
- Clamp probability inputs away from zero before taking logs to avoid `log(0) = -inf`.
- Verify non-negativity (`KL >= 0`), hitting zero only when p equals q everywhere.

<details>
<summary>中文核心要点与边界提醒</summary>

测量两个概率分布的距离，大模型对齐防止策略跑偏的核心约束惩罚项。

- 概率输入必须先 clip 截断极小值，避免 log(0) 导致 -inf
- KL 散度永远非负，仅当两分布完全相同时取 0

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/kl-divergence-penalty?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=kl-divergence-penalty)

---

## F7. Multi-Armed Bandit: epsilon-Greedy & UCB1 · 多臂老虎机探索策略（epsilon-Greedy 与 UCB1）

- **Difficulty:** `Easy` · **Time:** `O(K) 决策单步` · **Space:** `O(K)`
- **Core Summary:** Balance exploration and exploitation via Hoeffding upper-confidence exploration bonuses.

$$
\mathrm{UCB1}(k) = \hat{\mu}_k + c \sqrt{\frac{2 \ln t}{N_k(t)}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Pull unvisited arms (`count == 0`) first before applying the confidence formula.
- For dynamic non-stationary click rates, Thompson Sampling provides a Bayesian posterior alternative.

<details>
<summary>中文核心要点与边界提醒</summary>

强化学习与推荐系统探索/利用（Exploration vs Exploitation）核心算法，置信区间上界打分。

- 未被探索过的臂（count=0）置信度无穷大，必须优先至少初始化拉动一次
- 在推荐系统动态场景中，可用汤普森采样（Thompson Sampling）作为贝叶斯平滑替代

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/multi-armed-bandit-ucb1?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=multi-armed-bandit-ucb1)

---
