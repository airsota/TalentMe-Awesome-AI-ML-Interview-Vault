# 💻 Part H · Optimizers & Distributed Systems

> **8 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partH) · [← All 105 Kernels](../ML-KERNELS.md)

## H1. Adam & AdamW Optimizer from Scratch · Adam 与 AdamW 优化器（解耦权重衰减）

- **Difficulty:** `Hard` · **Time:** `O(P) 每个参数常数次更新` · **Space:** `显存占用为参数量的 2 倍（需持久保存 m 和 v 状态）`
- **Core Summary:** Implement Adam first/second moment bias correction alongside decoupled AdamW weight decay.

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \quad \theta_t = \theta_{t-1} - \eta \lambda \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t
$$

**Numerical Stability & Edge-Case Checklist:**
- Add `eps` outside the square root (`sqrt(v_hat) + eps`) as in standard PyTorch AdamW.
- LLM pretraining commonly sets `beta2 = 0.95` instead of `0.999` to react faster to gradient spikes.
- Exclude LayerNorm gains/biases and linear biases from weight decay.

<details>
<summary>中文核心要点与边界提醒</summary>

现代深度学习优化器之王，一阶动量二阶方差偏差校正，AdamW 正确解耦 L2 权重衰减。

- eps 必须加在根号外 np.sqrt(v_hat) + eps，若写在根号内数值稳定性略差
- beta1 通常 0.9，beta2 通常 0.999（在大模型训练中推荐 beta2=0.95 防止二阶矩波动过大）
- LayerNorm 的 gamma/beta 以及偏置参数 Bias 通常不施加 weight_decay

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/adam-adamw-optimizer?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=adam-adamw-optimizer)

---

## H2. Learning Rate Scheduler: Linear Warmup & Cosine Decay · 学习率调度：Linear Warmup + Cosine Annealing

- **Difficulty:** `Easy` · **Time:** `O(1)` · **Space:** `O(1)`
- **Core Summary:** Linear warmup to protect early random weights followed by smooth cosine annealing toward minimum LR.

$$
\eta_t = \begin{cases} \frac{t}{T_{\text{warm}}} \eta_{\max} & t \le T_{\text{warm}} \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t - T_{\text{warm}}}{T_{\max} - T_{\text{warm}}} \pi\right)\right) & t > T_{\text{warm}} \end{cases}
$$

**Numerical Stability & Edge-Case Checklist:**
- Warmup typically spans ~1%–5% of total steps to let Adam second-moment statistics stabilize.
- Clamp step progress after `total_steps` at `lr_min` so the cosine curve never turns back upward.

<details>
<summary>中文核心要点与边界提醒</summary>

现代大模型训练标准范式，初始线性预热保护随机权重，后续余弦退火平滑收敛到极小值。

- warmup_steps 通常占总步数的 1% ~ 5%（大模型预训练通常约 2000 步）
- 超出 total_steps 后必须锁定为 lr_min，防止余弦周期翻转二次爬升

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/learning-rate-scheduler-cosine?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=learning-rate-scheduler-cosine)

---

## H3. Gradient Clipping by Global Norm · 梯度全局范数裁剪（clip_grad_norm_）

- **Difficulty:** `Easy` · **Time:** `O(P) 遍历所有参数梯度` · **Space:** `O(1) 原地修改`
- **Core Summary:** Compute joint global L2 norm across all parameter gradients and scale uniformly without altering gradient direction.

$$
\|G\|_{\text{total}} = \sqrt{\sum_{i} \|g_i\|_2^2}, \quad g_i \leftarrow g_i \cdot \min\left(1, \frac{\text{max\_norm}}{\|G\|_{\text{total}} + \epsilon}\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Compute one global norm across all parameters concatenated, not per-tensor clipping.
- Clip strictly after `backward()` (and after gradient unscaling in AMP) before `optimizer.step()`.
- In DDP, clip only after gradient synchronization (`All-Reduce`) completes.

<details>
<summary>中文核心要点与边界提醒</summary>

大模型对抗梯度爆炸的生命线，计算所有参数梯度的全局 L2 范数并按比例等比缩放。

- 必须将所有参数的梯度视为一个单一的超大平铺向量计算整体范数，不能单层分别算
- 在反向传播 backward() 之后、optimizer.step() 之前执行
- 在分布式 DDP 中，必须等梯度同步（All-Reduce）完成后再执行裁剪

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/gradient-clipping-global-norm?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=gradient-clipping-global-norm)

---

## H4. Exponential Moving Average (EMA) of Weights · EMA（模型权重指数移动平均）

- **Difficulty:** `Easy` · **Time:** `O(P)` · **Space:** `O(P) 需要额外常驻一份权重显存`
- **Core Summary:** Track exponential moving average shadow parameters for smoother loss basins and improved evaluation.

$$
\theta_{\text{EMA}} \leftarrow \beta \theta_{\text{EMA}} + (1 - \beta) \theta_{\text{train}}
$$

**Numerical Stability & Edge-Case Checklist:**
- Warm up `decay` gradually from smaller values (e.g. 0.9) toward 0.999–0.9999 early in training.
- Execute EMA updates inside `no_grad` so shadow weights never join the autograd graph.

<details>
<summary>中文核心要点与边界提醒</summary>

平滑权重震荡的泛化神器，生成模型（Diffusion）与自监督学习（BYOL/MoCo）标配。

- decay 系数通常随训练步数动态爬升（如前期使用 0.9，逐步增加到 0.9999）
- EMA 权重不参与梯度计算，绝不可构建计算图

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/exponential-moving-average-ema?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=exponential-moving-average-ema)

---

## H5. PyTorch Automatic Mixed Precision (AMP) Workflow · PyTorch 混合精度训练循环骨架（AMP GradScaler）

- **Difficulty:** `Medium` · **Time:** `显存吞吐翻倍，算力耗时减少 30%~50%` · **Space:** `激活显存减半`
- **Core Summary:** Standard PyTorch AMP loop illustrating `autocast`, dynamic `GradScaler`, unscale-before-clip, and conditional step.

$$
\mathcal{L}_{\text{scaled}} = \mathcal{L} \cdot S, \quad g_{\text{unscaled}} = \frac{\nabla \mathcal{L}_{\text{scaled}}}{S}, \quad S \leftarrow \begin{cases} S \cdot 2 & \text{若连续 } N \text{ 步无 NaN/Inf} \\ S / 2 & \text{若检测到溢出} \end{cases}
$$

**Numerical Stability & Edge-Case Checklist:**
- Use `optimizer.zero_grad(set_to_none=True)` to skip zero-filling tensor memory.
- Always call `scaler.unscale_(optimizer)` before `clip_grad_norm_` so norms match unscaled gradients.
- BF16 matches FP32 dynamic exponent range and generally does not require `GradScaler`.

<details>
<summary>中文核心要点与边界提醒</summary>

大厂面试手撕训练骨架标准答案，显式呈现 autocast 上下文、动态损失缩放与跳步更新。

- zero_grad(set_to_none=True) 相比清零 0 能够节省一次显存写入，显存带宽更优
- 在调用 clip_grad_norm_ 之前，必须显式调用 scaler.unscale_(optimizer)
- 使用 BF16（Bfloat16）具有与 FP32 相同的 8 位动态指数范围，在现代 Ampere/Hopper 架构上通常无需使用 GradScaler

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/mixed-precision-training-amp?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=mixed-precision-training-amp)

---

## H6. Ring All-Reduce Distributed Communication · Ring All-Reduce 环形集合通信算法

- **Difficulty:** `Hard` · **Time:** `通信传输延迟为 2 * (N-1)/N * S / Bandwidth` · **Space:** `零额外显存占用（原地覆盖通信）`
- **Core Summary:** Bandwidth-optimal Ring All-Reduce splitting data into N chunks across Scatter-Reduce and All-Gather rings.

$$
\text{Total Transferred} = 2 \cdot \frac{N - 1}{N} \cdot S \approx 2S \quad (\text{与 GPU 卡数无关})
$$

**Numerical Stability & Edge-Case Checklist:**
- Pad tensors evenly so buffer length divides cleanly across N participating ranks.
- Large clusters combine intra-node NVLink rings with inter-node IB hierarchies.

<details>
<summary>中文核心要点与边界提醒</summary>

百度与 NCCL 分布式训练通信基石，将 N 块 GPU 组织为逻辑环，Scatter-Reduce 与 All-Gather 达到通信带宽理论极限。

- 张量切分时必须补齐（Padding）对齐，使数据量能被 GPU 卡数 N 整除
- 在实际超算集群中，跨节点通信走 InfiniBand（IB），节点内走 NVLink，通常采用双层环形拓扑（Hierarchical Ring）

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ring-all-reduce-distributed?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ring-all-reduce-distributed)

---

## H7. Megatron Tensor Parallelism (Column & Row Linear) · Megatron 张量并行（Column/Row Parallel Linear）

- **Difficulty:** `Hard` · **Time:** `O(B * D * H / N) 计算每卡 + 1 次 All-Reduce` · **Space:** `O(D * H / N) 权重分片显存`
- **Core Summary:** Shard the first MLP linear layer column-wise (zero inter-layer comm) and the second row-wise, synchronizing via a single All-Reduce.

$$
Y = \mathrm{GeLU}(X [A_1, A_2]) \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = \sum_{r=1}^{N} \mathrm{GeLU}(X A_r) B_r
$$

**Numerical Stability & Edge-Case Checklist:**
- Keep first-layer split along columns (`axis=1`) and second-layer split along rows (`axis=0`), matching hidden divisibility by N.
- Do not place full-vector reductions such as LayerNorm between un-synchronized shards without Sequence Parallelism.
- Confine Tensor Parallelism inside high-bandwidth intra-node NVLink domains (TP=4 or 8) due to per-layer All-Reduce latency.

<details>
<summary>中文核心要点与边界提醒</summary>

第一层按列切分免通信、第二层按行切分合并一次 All-Reduce 的 Megatron-LM 经典两层 MLP 并行切分。

- 第一层按列切分 `axis=1`，第二层必须按行切分 `axis=0`，且维度 `H` 需能被 TP 度 $N$ 整除
- 非逐元素操作（如 LayerNorm/Dropout）不能直接夹在两个分片层之间而不同步；Sequence Parallelism 常在此基础上按序列维度切分 LN/Dropout 激活
- TP 因需要每层前反向高频 All-Reduce，通常严格限制在单机 NVLink 节点内（如 TP=4 或 TP=8），跨机改用 PP/DP

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/megatron-tensor-parallel-linear?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=megatron-tensor-parallel-linear)

---

## H8. ZeRO-1/2/3 Model-State Memory Calculator · ZeRO-1/2/3 显存切分与每卡模型状态定量计算

- **Difficulty:** `Medium` · **Time:** `O(1) 显存分析模型` · **Space:** `O(1)`
- **Core Summary:** Quantify per-GPU model-state memory across parameters (2B), gradients (2B), and FP32 Adam states (12B) under ZeRO stages 0–3.

$$
\mathrm{Mem}_{\mathrm{ZeRO}-1} = 2\Psi + 2\Psi + \frac{12\Psi}{N}, \quad \mathrm{Mem}_{\mathrm{ZeRO}-3} = \frac{16\Psi}{N}
$$

**Numerical Stability & Edge-Case Checklist:**
- Always budget activation memory and collective scratch buffers on top of steady-state model-state bytes.
- Prefer ZeRO-1/2 whenever parameters fit cleanly to avoid ZeRO-3's extra forward parameter All-Gather overhead.

<details>
<summary>中文核心要点与边界提醒</summary>

定量拆解混合精度 Adam 训练下的参数（2B）、梯度（2B）与优化器状态（12B）在不同 ZeRO 阶段切分后的每卡显存开销。

- 估算训练总显存时不要只算这 16B/param 模型状态，还必须额外预留 Activations（随 Batch Size、序列长与是否开 Checkpointing 变化）与通信临时缓冲区
- 在工程实践中，ZeRO-1/2 几乎不增加通信延迟，是单机或多机首选；仅当模型状态本身装不下时才开启 ZeRO-3 / FSDP

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/zero-memory-footprint-calculator?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=zero-memory-footprint-calculator)

---
