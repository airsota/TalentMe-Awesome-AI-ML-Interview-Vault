# 💻 Part K · Generative Models & Diffusion

> **4 runnable kernels** · [Interactive Runner & Assertions →](https://talentme.airsota.com/tools/science-coding?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=partK) · [← All 105 Kernels](../ML-KERNELS.md)

## K1. DDPM Forward Diffusion Process · DDPM 前向加噪扩散过程（重参数化与闭式解）

- **Difficulty:** `Medium` · **Time:** `O(B * C * H * W) 单步闭式计算` · **Space:** `O(T) 预计算调度缓存`
- **Core Summary:** Closed-form DDPM forward noising using cumulative alpha products to sample any timestep t in O(1).

$$
q(x_t \mid x_0) = \mathcal{N}\left(x_t; \, \sqrt{\bar{\alpha}_t} x_0, \, (1 - \bar{\alpha}_t) \mathbf{I}\right) \implies x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon
$$

**Numerical Stability & Edge-Case Checklist:**
- Precompute cumulative schedule products `cumprod` in float64 to prevent cumulative drift across 1000+ steps.
- Ensure discrete timesteps t stay within `[0, timesteps - 1]`.
- Verify `alpha_bar` approaches 0 at max t so `x_T` matches isotropic Gaussian noise.

<details>
<summary>中文核心要点与边界提醒</summary>

扩散模型核心基石，高斯马尔可夫链的累乘属性，使得任意时间步 t 的加噪图像可由原图一步闭式直达。

- 调度系数在初始化时必须以 float64 双精度预计算 cumprod，防止上千步累乘发生极小下溢
- 时间步 t 是从 0 到 timesteps-1 的离散整数
- 在 t=timesteps-1 时，alpha_bar 趋近于 0，图像几乎完全沦为纯各向同性高斯白噪声

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ddpm-forward-diffusion-process?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ddpm-forward-diffusion-process)

---

## K2. DDPM Reverse Denoising Sampling Step · DDPM 反向去噪步模拟（均值方差逆向采样）

- **Difficulty:** `Hard` · **Time:** `O(T * B * C * H * W) 推理需串行循环 T 次` · **Space:** `O(B * C * H * W)`
- **Core Summary:** DDPM reverse posterior denoising step estimating mu_theta from predicted noise eps_theta.

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right) + \sigma_t z, \quad z \sim \mathcal{N}(0, \mathbf{I})
$$

**Numerical Stability & Edge-Case Checklist:**
- Set stochastic noise `z = 0` strictly at the final step (`t == 0`) to avoid residual speckle.
- DDIM skips Markov noise (`sigma_t = 0`) to trace deterministic ODE steps in 20–50 iterations.

<details>
<summary>中文核心要点与边界提醒</summary>

从纯高斯白噪声中逐步逆向提炼清晰图像，利用预测噪声估计均值并注入退火扰动方差。

- t=0 时必须严格分支断开随机噪声注入（z=0），否则最后生成的最终图片会永远蒙上一层雪花噪点
- DDIM（去噪扩散隐式模型）通过将后验方差 $\sigma_t$ 设为 0，将随机采样变为确定性常微分方程（ODE），可从 1000 步加速至 20 步

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/ddpm-reverse-denoising-step?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=ddpm-reverse-denoising-step)

---

## K3. Classifier-Free Guidance (CFG) · CFG（Classifier-Free Guidance 无分类器引导）

- **Difficulty:** `Easy` · **Time:** `O(B * C * H * W) 前向计算量翻倍` · **Space:** `显存批次翻倍`
- **Core Summary:** Extrapolate conditional vs. unconditional noise predictions by guidance scale w to boost prompt alignment.

$$
\hat{\epsilon}_\theta(x_t, c) = \epsilon_\theta(x_t, \emptyset) + w \cdot \left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset)\right)
$$

**Numerical Stability & Edge-Case Checklist:**
- Excessive `guidance_scale` (> 15) causes color clipping/oversaturation; dynamic thresholding mitigates extremes.
- Batch `[uncond, cond]` together along dim 0 to execute both predictions in a single GPU forward pass.

<details>
<summary>中文核心要点与边界提醒</summary>

Midjourney / Stable Diffusion / Flux 画质跃升核心，条件与无条件预测按引导系数 w 线性外插。

- guidance_scale 过大（如 > 15）会导致图像过饱和（Oversaturation）与边缘色彩破损，工业上常用 Dynamic Thresholding 进行范数保护截断
- 在代码实现中，通常在 Batch 维度将 cond 与 uncond 拼接成 (2*B, ...) 仅执行单次网络前向，利用 GPU 并行能力

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/classifier-free-guidance-cfg?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=classifier-free-guidance-cfg)

---

## K4. Flow Matching Velocity Field Objective · Flow Matching 速度场流匹配损失

- **Difficulty:** `Hard` · **Time:** `O(B * C * H * W)` · **Space:** `O(B * C * H * W)`
- **Core Summary:** Regress constant velocity fields along straight optimal-transport paths between data and Gaussian noise.

$$
x_t = (1 - t) x_0 + t x_1, \quad u_t(x \mid x_1) = x_1 - x_0, \quad \mathcal{L}_{\mathrm{FM}} = \mathbb{E}\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right]
$$

**Numerical Stability & Edge-Case Checklist:**
- Sample continuous timesteps t in `[0, 1]` rather than discrete diffusion step indices.
- Modern models (Flux/SD3) bias t sampling with Logit-Normal distributions toward mid-trajectory steps.

<details>
<summary>中文核心要点与边界提醒</summary>

Stable Diffusion 3 与 Flux 核心范式，基于常微分连续速度场（CNF）线性最优传输直线路径加噪。

- 时间步 t 取连续浮点数 [0, 1] 均匀采样，而非离散整型索引
- 在 Flux / SD3 中，通常对时间步 t 使用 Logit-Normal 分布采样，在中间区域赋予更密集的训练权重

</details>

[Run interactive code, assertions & follow-up Q&A on TalentMe →](https://talentme.airsota.com/tools/science-coding/flow-matching-velocity-loss?utm_source=github&utm_medium=kernels&utm_campaign=vault&utm_content=flow-matching-velocity-loss)

---
