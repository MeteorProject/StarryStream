<div align="center">

# StarryStream

轻量、低延迟的实时因果流式人声分离模型（`StarryStream v1`）

[简体中文](README.md) · [English](README.en.md)

![Version: v1](https://img.shields.io/badge/Version-v1-purple)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Weights: Modified MIT](https://img.shields.io/badge/Weights-Modified%20MIT-orange.svg)](models/LICENSE)
![Params: 9.24M](https://img.shields.io/badge/Params-9.235M-brightgreen)
![Core ML: 9.9 MiB](https://img.shields.io/badge/Core%20ML%20W8-9.9%20MiB-black?logo=apple)
![Latency: 185.8 ms](https://img.shields.io/badge/Streaming%20Latency-185.8%20ms-orange)

</div>

**StarryStream v1** 是一款轻量、低延迟的实时因果流式人声分离模型，已被 [Starry Player](https://github.com/Mrs4s/StarryPlayer) 采用。代码与权重均可免费商用，**对外提供集成模型的产品或服务时须[署名](#许可证)**。

它以 **9.235M 参数**、**9.9 MiB Core ML Protected-W8 包体** 和 **185.8 ms 固定流式延迟**，在 MUSDB18-HQ Test 全量 50 首盲测上达到 **9.426 dB 人声 SDR**（超过官方非因果 `htdemucs` +0.747 dB、`hdemucs_mmi` +0.521 dB、`htdemucs_ft` +0.418 dB），在日语（JP8）与 VOCALOID / 合成歌声（VOCALOID8）盲测上分别领先 `htdemucs_ft` **+0.387 dB** 与 **+0.773 dB**，并在 Apple M4 神经网络引擎（ANE）上以 **8.0×–8.3× 实时倍速**（单块 P99 **5.75 ms**）稳定运行。

---

## 核心指标速览

| 规格项 | 数值 |
| --- | --- |
| 推理参数量 | `9,235,281`（9.235M） |
| 音频格式 | `44.1 kHz` 立体声，4096 点周期 Hann STFT，`hop = 1024`（75% 重叠） |
| 流式分块与前瞻 | `K = 2` 帧（`2048` 样本 = `46.44 ms`），`L_la = 3` 帧前瞻 |
| 算法 / 实时延迟 | 模型算法延迟 `6144` 样本（**`139.3 ms`**）；实时分块流式延迟 `8192` 样本（**`185.8 ms`**） |
| 流式状态占用 | `7.95 MiB`（9 个 32 字节对齐 FP16 `MLState` 缓冲，全零初始化） |
| 包体体积 | Core ML Protected-W8 **`9.90 MiB`**（`.tar.gz` 约 `8.5 MiB`）；CUDA Protected-W8 **`9.22 MiB`**；PyTorch FP32 `35.53 MiB` |
| 推理性能（46.44 ms/块） | M4 ANE `5.60 ms`（**`8.29×`** 实时，P99 `5.75 ms`）<br>M4 纯 CPU `17.73 ms`（`2.62×` 实时）<br>桌面级 CUDA GPU（W8 + `--compile` + CUDA Graph）**`1.03 ms`**（**`45.05×`** 实时） |

---

## 评测与对比

所有原始逐曲 JSON、校验哈希与可复现评测脚本均保存在 [`benchmarks/`](benchmarks/) 目录中。

### 1. 七模型 × 四数据集全曲盲测总览（74 首）

统一使用全曲无尺度投影人声 SDR、伴奏 SDR（`mix - est_vocals`）与 1 秒静音段泄漏指标，覆盖 **4 个评测集共 74 首 44.1 kHz 立体声完整曲目**：
- **MUSDB50（50 首）**：完整录音室分轨 **MUSDB18-HQ Test**。
- **CN8（8 首）**：华语商业原曲与官方伴奏配对盲测集。
- **JP8（8 首）**：日语 J-Pop / Anisong 无损同专辑原曲与官方 Off-Vocal 相位对齐配对盲测集（零训练泄漏校验）。
- **VOCALOID8（8 首）**：VOCALOID / CeVIO / UTAU（初音未来、镜音铃/连、洛天依、足立零、可不、GUMI、歌爱雪）无损原曲与官方 Off-Vocal 配对盲测集（零训练泄漏校验）。

详见完整七模型报告 [`benchmarks/multi-model-20261218/REPORT.md`](benchmarks/multi-model-20261218/REPORT.md) 与 Demucs v4 专项测速报告 [`benchmarks/vs-demucs-20261210/REPORT.md`](benchmarks/vs-demucs-20261210/REPORT.md)。

#### 人声 SDR（均值 / 中位，dB ↑）

| 模型 | 形态 / 算法延迟 | 参数量（权重体积） | MUSDB50 (50) | CN8 (8) | JP8 (8) | VOCALOID8 (8) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | 非因果 BiLSTM / 离线整曲 | 28.26M (108 MiB) | 7.386 (7.729) | 7.041 (7.540) | 6.138 (6.314) | 6.741 (6.196) |
| Demucs v3 (`hdemucs_mmi`) | 非因果 / 离线分段 | 83.65M (319 MiB) | 8.905 (9.100) | 8.757 (8.826) | 7.720 (7.472) | 8.229 (7.863) |
| Demucs v4 (`htdemucs`) | 非因果 / 7.8 s 分段 | 41.98M (160 MiB) | 8.678 (9.379) | 8.651 (8.606) | 7.646 (7.434) | 8.061 (7.656) |
| Demucs v4 FT (`htdemucs_ft`) | 非因果 / 7.8 s 分段 | 41.98M¹ (160 MiB¹) | 9.008 (9.692) | 8.893 (8.897) | 7.830 (7.552) | 8.632 (8.656) |
| **StarryStream v1 (W8)** | **因果流式 / 185.8 ms** | **9.24M (9.9 MiB)** | **9.426** (9.685) | 8.812 (8.903) | **8.217** (7.913) | **9.405** (**9.834**) |
| UVR MDX-Net (`Kim_Vocal_2`) | 非因果 / 5.9 s 离线分段 | ONNX (63.7 MiB) | 10.423 (10.577) | 9.027 (9.383) | 8.720 (8.585) | 9.712 (9.652) |
| BS-RoFormer (`ViperX 1297`) | 非因果 / 8.0 s 重叠离线 | 159.76M (610 MiB) | 12.361 (12.910) | 9.320 (10.070) | 9.900 (9.397) | 10.946 (11.111) |

#### 伴奏 SDR（均值，dB ↑）与 1s 静音泄漏（dB ↓）

| 模型 | MUSDB50 伴奏 / 静音泄漏 | CN8 伴奏 / 静音泄漏 | JP8 伴奏 / 静音泄漏 | VOCALOID8 伴奏 / 静音泄漏 |
| --- | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | 14.014 / -37.39 | 10.793 / -17.46 | 9.993 / -29.52 | 9.291 / -22.03 |
| Demucs v3 (`hdemucs_mmi`) | 15.533 / -38.11 | 12.510 / -28.89 | 11.576 / -53.26 | 10.780 / -34.47 |
| Demucs v4 (`htdemucs`) | 15.307 / -37.17 | 12.402 / -37.73 | 11.501 / -58.37 | 10.612 / -35.17 |
| Demucs v4 FT (`htdemucs_ft`) | 15.636 / -40.45 | 12.644 / -42.40 | 11.686 / -63.85 | 11.182 / -26.95 |
| **StarryStream v1 (W8)** | **16.054** / **-40.73** | 12.563 / -38.64 | **12.072** / -55.81 | **11.955** / **-52.23** |
| UVR MDX-Net (`Kim_Vocal_2`) | 17.051 / -37.04 | 12.780 / -28.20 | 12.575 / -31.96 | 12.262 / -26.92 |
| BS-RoFormer (`ViperX 1297`) | 18.990 / -40.52 | 13.073 / -66.16 | 13.757 / -66.08 | 13.496 / -44.03 |

> ¹ 官方 `htdemucs_ft` 四模型包完整包含 4 套参数（约 168M），其人声权重为 `[0, 0, 0, 1]`，此处仅运行人声所需的单个子模型（41.98M）。\
> ² 对比结论一目了然：**StarryStream v1** 是上表中唯一的低延迟因果流式轻量模型（9.24M / 9.9 MiB / 185.8 ms），在 **MUSDB50、JP8 与 VOCALOID8** 上全面超越 `Open-Unmix` 与全部 Demucs v3/v4 离线对照（`hdemucs_mmi`、`htdemucs`、`htdemucs_ft`），并在 **MUSDB50（-40.73 dB）与 VOCALOID8（-52.23 dB）** 上取得全部 7 个模型中最低的静音段残留；同时受限于因果流式与轻量体积，其绝对上限低于离线专精模型 `Kim_Vocal_2`（63.7 MiB）与 160M 重型离线模型 `BS-RoFormer 1297`（610 MiB）。在 VOCALOID8 上，StarryStream v1 的人声中位 SDR（`9.834 dB`）甚至小幅高于离线 `Kim_Vocal_2`（`9.652 dB`），静音泄漏低 `25.3 dB`。

#### 逐曲配对统计检验（StarryStream v1 − 对照模型）

置信区间由 20,000 次曲目级配对 Bootstrap 重采样得到；正数表示 StarryStream v1 更高。

| 数据集 | 对照模型 | 均值差 | 95% Bootstrap CI | 中位差 | 胜 / 负 | 超过 +0.2 dB / 低于 -0.2 dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MUSDB50** | vs `Open-Unmix (UMX-L)` | **+2.040 dB** | `[+1.762, +2.308] dB` | +2.091 dB | **48 / 2** | **48 / 2** |
| **MUSDB50** | vs `Demucs v3 (hdemucs_mmi)` | **+0.521 dB** | `[+0.273, +0.758] dB` | +0.575 dB | **40 / 10** | **35 / 5** |
| **MUSDB50** | vs `Demucs v4 (htdemucs)` | **+0.747 dB** | `[+0.449, +1.058] dB` | +0.700 dB | **40 / 10** | **38 / 3** |
| **MUSDB50** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.418 dB** | `[+0.124, +0.729] dB` | +0.421 dB | **34 / 16** | **32 / 8** |
| MUSDB50 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.997 dB | `[-1.290, -0.649] dB` | -1.162 dB | 5 / 45 | 4 / 43 |
| MUSDB50 | vs `BS-RoFormer (ViperX 1297)` | -2.936 dB | `[-3.354, -2.529] dB` | -2.797 dB | 2 / 48 | 2 / 48 |
| **CN8** | vs `Open-Unmix (UMX-L)` | **+1.771 dB** | `[+1.175, +2.470] dB` | +1.499 dB | **8 / 0** | **8 / 0** |
| CN8 | vs `Demucs v4 (htdemucs)` | +0.161 dB | `[-0.026, +0.367] dB` | +0.124 dB | 5 / 3 | 3 / 0 |
| CN8 | vs `Demucs v4 FT (htdemucs_ft)` | -0.081 dB | `[-0.293, +0.167] dB` | -0.202 dB | 3 / 5 | 2 / 4 |
| CN8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.215 dB | `[-0.435, -0.025] dB` | -0.135 dB | 3 / 5 | 0 / 4 |
| CN8 | vs `BS-RoFormer (ViperX 1297)` | -0.508 dB | `[-1.012, -0.045] dB` | -0.430 dB | 3 / 5 | 1 / 4 |
| **JP8** | vs `Open-Unmix (UMX-L)` | **+2.079 dB** | `[+1.606, +2.705] dB` | +1.937 dB | **8 / 0** | **8 / 0** |
| **JP8** | vs `Demucs v3 (hdemucs_mmi)` | **+0.496 dB** | `[+0.336, +0.694] dB` | +0.508 dB | **8 / 0** | **7 / 0** |
| **JP8** | vs `Demucs v4 (htdemucs)` | **+0.571 dB** | `[+0.346, +0.919] dB` | +0.405 dB | **8 / 0** | **8 / 0** |
| **JP8** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.387 dB** | `[+0.204, +0.654] dB` | +0.262 dB | **8 / 0** | **6 / 0** |
| JP8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.503 dB | `[-0.733, -0.275] dB` | -0.389 dB | 0 / 8 | 0 / 6 |
| JP8 | vs `BS-RoFormer (ViperX 1297)` | -1.684 dB | `[-2.234, -1.267] dB` | -1.494 dB | 0 / 8 | 0 / 8 |
| **VOCALOID8** | vs `Open-Unmix (UMX-L)` | **+2.664 dB** | `[+1.868, +3.574] dB` | +2.215 dB | **8 / 0** | **8 / 0** |
| **VOCALOID8** | vs `Demucs v3 (hdemucs_mmi)` | **+1.176 dB** | `[+0.493, +1.931] dB` | +1.002 dB | **7 / 1** | **6 / 0** |
| **VOCALOID8** | vs `Demucs v4 (htdemucs)` | **+1.344 dB** | `[+0.663, +2.126] dB` | +1.105 dB | **8 / 0** | **7 / 0** |
| **VOCALOID8** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.773 dB** | `[+0.320, +1.169] dB` | +0.935 dB | **7 / 1** | **6 / 1** |
| VOCALOID8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.307 dB | `[-0.672, +0.102] dB` | -0.405 dB | 2 / 6 | 1 / 5 |
| VOCALOID8 | vs `BS-RoFormer (ViperX 1297)` | -1.541 dB | `[-1.902, -1.207] dB` | -1.296 dB | 0 / 8 | 0 / 8 |

#### 独立 60 秒交错测速（Apple M4）

使用同一段 60 秒立体声音频，在所有音质评测进程退出并预热后，交错轮换模型顺序各运行 3 次：

| 模型 | 运行后端 | 延迟形态 | 每 60s 音频平均耗时 | 总体实时倍速 | 三次范围 |
| --- | --- | --- | ---: | ---: | ---: |
| **StarryStream v1 (Protected-W8)** | Core ML `CPU_AND_NE` (ANE) | **185.8 ms 实时流式** | **7.496 s** | **8.00×** | 7.97–8.02× |
| `htdemucs` | PyTorch FP32 MPS (GPU) | 7.8 s 非因果分段 | 7.524 s | 7.97× | 7.97–7.98× |
| `htdemucs_ft` (仅人声分支) | PyTorch FP32 MPS (GPU) | 7.8 s 非因果分段 | 7.529 s | 7.97× | 7.90–8.03× |

> 说明：Demucs 吞吐反映的是单人声分支在 GPU 上做 7.8 秒离线分段推理的吞吐（默认四声部 `htdemucs_ft` CLI 需串行跑全部 4 个子模型），且非因果 7.8 秒分段无法用于低延迟实时卡拉 OK / 流式伴奏播放；StarryStream v1 在 ANE 上以 185.8 ms 固定延迟、极低 GPU 占用的同时保持 8× 实时吞吐。

---

### 2. 精度与计算后端对比

StarryStream v1 每块处理 `46.44 ms` 音频（`K = 2`）。Apple M4 使用 Core ML，桌面级 CUDA GPU 的两组测速均使用 PyTorch `--compile` + CUDA Graph。

| 后端 | 精度 | 磁盘体积 | 单块均值 / P99 | 实时倍速 | MUSDB50 人声 | MUSDB50 伴奏 | CN8 人声 | CN16 人声 | 静音泄漏 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 ANE | FP16 | 18.8 MiB | 5.60 / 5.75 ms | 8.30× | 9.425 (9.689) | 16.054 | 8.817 (8.907) | 8.645 (8.940) | -40.8 / -39.0 |
| M4 ANE | **Protected-W8（默认）** | **9.90 MiB** | 5.60 / 5.75 ms | **8.29×** | 9.426 (9.685) | 16.054 | 8.812 (8.903) | 8.642 (8.939) | -40.7 / -38.6 |
| M4 纯 CPU | FP16 | 18.8 MiB | 17.73 / 18.08 ms | 2.62× | — | — | — | — | — |
| CUDA | FP32（原版） | 35.53 MiB | 1.87 / 1.97 ms | 24.87× | 9.429 (9.694) | 16.057 | 8.805 (8.889) | — | -41.1 / -39.5 |
| CUDA | **Protected-W8（量化版）** | **9.22 MiB** | **1.03 / 1.09 ms** | **45.05×** | 9.429 (9.693) | 16.057 | 8.796 (8.879) | — | -40.9 / -39.1 |

人声和伴奏列为平均 SDR（dB），括号内为人声 SDR 中位数。静音泄漏按 MUSDB50 / CN8 列出（1 秒窗口，dB）。`—` 表示未评测。

- **[M4 ANE](benchmarks/v1/)** 上，Protected-W8 将包体从 18.8 MiB 缩小到 9.90 MiB，单块 P99 仍为 5.75 ms，MUSDB50 平均人声 SDR 仅变化 +0.0002 dB。
- **[CUDA](benchmarks/v1/cuda_w8.json)** 上，Protected-W8（`W8A16`）的吞吐量是原版 FP32 的 **1.81 倍**，峰值显存从 130.3 MiB 降至 82.7 MiB。在 MUSDB50、CN8、JP8 和 VOCALOID8 共 74 首曲目上，各数据集的平均人声 SDR 差异均小于 0.009 dB。

---

### 3. 评测协议与局限性说明

- **SDR 定义**：$\mathrm{SDR} = 10 \log_{10}\left(\sum r^2 \big/ \sum (r - \hat{r})^2\right)$，逐曲全长计算后取算术平均；伴奏统一定义为 $\mathrm{mix} - \hat{v}$。
- **静音泄漏**：真实人声能量低于 `-65 dBFS` 且伴奏非静音的 1 秒区间内，预测人声能量相对伴奏能量的 dB 比值，越低越好。
- **客观边界**：
  - **商业配对集真值上限**：CN8、JP8 与 VOCALOID8 各为 8 首且真值由商业原曲与官方伴奏相位对齐相减得到（受母带处理差异与微弱器乐残差影响，各模型绝对分数普遍略低于录音室分轨 MUSDB50，且仅满足 `<-65 dBFS` 静音窗条件的曲目计入静音泄漏均值）；主要录音室分轨质量结论仍以 50 首 MUSDB18-HQ Test 为基准。
  - **CN8 表现**：在 CN8 上 StarryStream v1 与 `htdemucs_ft` 均值差为 `-0.081 dB`（95% CI 跨过零），`htdemucs_ft` 静音段泄漏略低（`-42.40` vs `-38.64 dB`）；在 JP8 与 VOCALOID8 上则分别显著领先 `htdemucs_ft` `+0.387 dB`（8/8 胜）与 `+0.773 dB`（7/1 胜）。
  - **因果轻量 vs 离线大模型边界**：受限于 185.8 ms 严格因果流式约束与 9.235M / 9.9 MiB 端侧规模，其离线分离上限仍低于离线人声专精模型 `Kim_Vocal_2`（63.7 MiB，MUSDB50 `10.423 dB`）与 160M 重型离线 SOTA `BS-RoFormer 1297`（610 MiB，MUSDB50 `12.361 dB`）。
  - **逐曲差异**：在个别强失真/硬核风格曲目（如 `Punkdisco - Oral Hygiene`、`Skelpolu - Resurrection`）上 Demucs 表现更好，而在多数人声清晰、动态复杂、日语及电子合成歌声曲目上 StarryStream v1 优势明显。

---

## 架构概览

`StarryStream v1`（`StarryStream-SCNet`）采用严格因果的 **稀疏子带编解码 + 混合双路径瓶颈** 设计，所有算子与状态张量均按 32 通道/维度对齐，无 `ConvTranspose2d`、无 SiLU 查表误差（使用 `LeakyReLU(0.1)` 避免 Apple ANE 上 `mil.silu` 的 FP16 LUT 精度损失）：

1. **因果 STFT / iSTFT 前端**：44.1 kHz 立体声，`n_fft = 4096`，`hop = 1024`，周期 Hann 窗满足精确 COLA 重叠相加（$\sum w^2 = 1.5$）。批量前向与流式逐块推理在 FP32 下最大绝对误差 `< 5e-8`。
2. **三阶段人声优化子带编码/解码（`freq_profile = "f96"`）**：
   - 频率压缩路径：`2048 → 768 → 352 → 96`，通道 `C = (32, 64, 192)`。
   - 底层 `96` 个频率 token 分配：`0–345 Hz`（32 tok @ 10.77 Hz，stride 1）、`345–1378 Hz`（24 tok）、`1.38–3.45 kHz`（24 tok）、`3.45–5.51 kHz`（8 tok）、`5.51–11.0 kHz`（4 tok）、`11.0–22.05 kHz`（4 tok）。
   - 解码器采用 1D PixelShuffle 子带还原 + 门控跳连融合，输出复数比率掩码（CRM）与复数残差，对齐到 `L_la = 3` 帧延迟后的混合频谱，并配合帧级因果人声活跃度门控（VAD Gate）。
3. **8 层混合双路径瓶颈（`D = 192, L = 8, H = 6, d_h = 32`）**：
   - **Cross-Band**：零延迟双向 Gated RoPE 自注意力 + LeakyReGLU FFN。
   - **Narrow-Band**：因果深度卷积（`k = 5`）+ 96 路并行单向 GRU + 第 `(2, 4, 6, 7)` 层引入 **因果滑动窗口局部 GQA**（`W = 64` 帧 = `1.49 s`，`H_kv = 2`，ALiBi 初始化可学习相对偏置，全零初始化 `state_la_valid` 掩码）。

---

## 模型发布清单

仓库 [`models/`](models/) 目录直接包含可直接部署与二次导出的核心发布产物（详见 [`models/provenance.json`](models/provenance.json)）：

| 文件 | 适用平台 / 后端 | 精度与状态模式 | 体积 | 关键 SHA-256 |
| --- | --- | --- | ---: | --- |
| [`models/StarryStream.mlpackage`](models/StarryStream.mlpackage) | **macOS 15+ / iOS 18+ Core ML（推荐默认）** | Protected-W8 + 原生零拷贝 `MLState` | 9.90 MiB | `weight.bin`: `8354efd9...658` |
| [`models/StarryStream-macOS14.mlpackage`](models/StarryStream-macOS14.mlpackage) | macOS 14+ / iOS 17+ Core ML（兼容版） | Protected-W8 + 显式 State I/O | 9.90 MiB | `weight.bin`: `be64f801...80a` |
| [`models/starry-stream-v1-w8-cuda.pt`](models/starry-stream-v1-w8-cuda.pt) | **NVIDIA CUDA（PyTorch 推荐默认）** | Protected-W8 (`W8A16` INT8+FP16) | **9.22 MiB** | `4186f5ec...041` |
| [`models/starry-stream-v1.pt`](models/starry-stream-v1.pt) | PyTorch（CPU / CUDA / MPS / 再导出） | FP32 推理权重 | 35.53 MiB | `c02853ad...47b` |

> 如需 FP16 Core ML 包（`~18.8 MiB`）或自定义 `weight_threshold`，可使用内置脚本从 `models/starry-stream-v1.pt` 一键导出。

---

## 快速上手

### 安装依赖

```bash
pip install -e .
# 如需在 macOS 上运行 Core ML 推理或导出：
pip install -e ".[coreml]"
```

### 命令行分离人声与伴奏

```bash
# macOS 上默认使用 models/StarryStream.mlpackage（ANE 实时流式引擎）
starry-stream input.flac -o out/

# NVIDIA CUDA 推荐使用 Protected-W8 + --compile（融合反量化 + CUDA Graphs）
starry-stream input.flac -o out/ --model models/starry-stream-v1-w8-cuda.pt --device cuda --compile

# 使用 PyTorch FP32 权重在 CPU / MPS / CUDA 上流式推理
starry-stream input.flac -o out/ --model models/starry-stream-v1.pt --device cpu
```

输出文件为 `out/<name>_vocals.wav` 与 `out/<name>_accompaniment.wav`（44.1 kHz 立体声 float32，已精确裁除 6144 样本模型延迟，与原曲 0 样本对齐）。

### Python API

```python
import soundfile as sf
from starry_stream import load_checkpoint
from starry_stream.cli import separate_coreml_streaming, separate_pytorch_streaming

audio, sr = sf.read("song.wav", dtype="float32", always_2d=True)
assert sr == 44100
mix = audio.T  # [2, N]

# 方式 A：Apple Silicon Core ML (MLState, ANE)
vocals, sec = separate_coreml_streaming("models/StarryStream.mlpackage", mix)

# 方式 B：NVIDIA CUDA Protected-W8（W8A16 + CUDA Graphs）
model_w8 = load_checkpoint("models/starry-stream-v1-w8-cuda.pt", map_location="cuda")
vocals_cuda, sec_cuda = separate_pytorch_streaming(model_w8, mix, device="cuda", compile_step=True)

# 方式 C：PyTorch FP32 流式推理（CPU / CUDA / MPS）
model = load_checkpoint("models/starry-stream-v1.pt", map_location="cpu")
vocals_pt, sec_pt = separate_pytorch_streaming(model, mix, device="cpu")

accompaniment = mix - vocals
```

### 从 PyTorch 权重重新导出 Core ML 与 CUDA Protected-W8

```bash
# 重新导出 Core ML（FP16 & Protected-W8）
python scripts/export_coreml.py \
  --checkpoint models/starry-stream-v1.pt \
  --out-dir exported \
  --variant all

# 重新导出 CUDA Protected-W8（W8A16，默认 float16 缩放，可选 --compute-dtype bfloat16）
python scripts/export_cuda_w8.py \
  --checkpoint models/starry-stream-v1.pt \
  --out models/starry-stream-v1-w8-cuda.pt
```

### macOS / Core ML 原生集成要点

- **输入张量**：`stft`，形状 `[1, 4, 2049, 2]`（`Float32`），通道顺序为 `[L_re, L_im, R_re, R_im]`，使用 `n_fft = 4096, hop = 1024` 周期 Hann 窗、`normalized=True`（正交归一化 `1 / sqrt(4096)`）因果 STFT。
- **输出张量**：`vocals_stft` `[1, 4, 2049, 2]`（`Float32`）与 `vocal_prob` `[1, 1, 2]`（帧级人声活跃概率）。
- **状态管理**：macOS 15+ 使用 `model.makeState()` 即可自动全零初始化 9 个内部 `MLState` 缓冲；切歌或 Seek 时重新创建 / 清零 state 即可。
- **延迟补偿**：
  - 离线整曲提取：在音频尾部补 `6144` 样本零（并向上对齐到 `2048` 样本块边界），推理后丢弃输出前 `6144` 样本，即可与原曲零样本对齐。
  - 实时伴奏 / 卡拉 OK 模式：干声延迟线设为 `8192` 样本（`6144` 模型延迟 + `2048` 分块延迟 = `185.76 ms`），校准残余参考参数为 `residualDecibels = -15.0 dB`、`residualCorrelation = 0.08`。

---

## 致谢

- 本模型已被 [Starry Player](https://github.com/Mrs4s/StarryPlayer) 采用。
- 评测对照使用了 **Open-Unmix (UMX-L)**、**Demucs v3 / v4**（`hdemucs_mmi` / `htdemucs` / `htdemucs_ft`）、**UVR MDX-Net (`Kim_Vocal_2`)**、**BS-RoFormer (`ViperX 1297`)** 与 **MUSDB18-HQ** 基准测试集。

## 许可证

模型架构实现、推理与导出代码及文档采用 [MIT License](LICENSE)。预训练权重（`.pt`）、Core ML 部署包（`.mlpackage`）及其转换、量化、剪枝或微调等衍生版本采用 [Modified MIT License](models/LICENSE)，允许商用和闭源集成。

向第三方提供集成模型的产品或服务时，须在用户界面、“关于”页、致谢或随附用户文档中任选一处清晰展示以下署名。

> Powered by StarryStream by Mrs4s

无论模型随产品分发、按需下载还是仅在服务器上运行，均须署名。API 服务可在接口文档中署名。分发模型副本或其实质部分时，还须附带含版权声明的[模型许可全文](models/LICENSE)。

个人自用和组织内部使用无需公开署名。仅分享分离后的人声或伴奏无需为模型署名。
