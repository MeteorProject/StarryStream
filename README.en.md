<div align="center">

# StarryStream

Lightweight, Low-Latency Causal Streaming Vocal Separation Model (`StarryStream v1`)

[简体中文](README.md) · [English](README.en.md)

![Version: v1](https://img.shields.io/badge/Version-v1-purple)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Weights: Modified MIT](https://img.shields.io/badge/Weights-Modified%20MIT-orange.svg)](models/LICENSE)
![Params: 9.24M](https://img.shields.io/badge/Params-9.235M-brightgreen)
![Core ML: 9.9 MiB](https://img.shields.io/badge/Core%20ML%20W8-9.9%20MiB-black?logo=apple)
![Latency: 185.8 ms](https://img.shields.io/badge/Streaming%20Latency-185.8%20ms-orange)

</div>

**StarryStream v1** is a lightweight, low-latency causal streaming vocal separation model used by [Starry Player](https://github.com/Mrs4s/StarryPlayer). Both code and weights are free for commercial use. **If you integrate the model into a product or service for others, you must [give credit](#license).**

With **9.235M inference parameters**, a **9.9 MiB Core ML Protected-W8 package**, and **185.8 ms fixed real-time streaming latency**, StarryStream v1 reaches **9.426 dB Vocal SDR** on the full 50-track MUSDB18-HQ Test set (+0.747 dB over official non-causal `htdemucs`, +0.521 dB over `hdemucs_mmi`, and +0.418 dB over `htdemucs_ft`), leads `htdemucs_ft` by **+0.387 dB** on Japanese (JP8) and **+0.773 dB** on Vocaloid / synthesized vocals (VOCALOID8), and runs at **8.0×–8.3× real-time** (**5.75 ms P99** per chunk) on Apple M4 Neural Engine (ANE).

---

## At a Glance

| Specification | Value |
| --- | --- |
| Inference Parameters | `9,235,281` (9.235M) |
| Audio Frontend | `44.1 kHz` stereo, 4096-point periodic Hann STFT, `hop = 1024` (75% overlap) |
| Streaming Chunk & Lookahead | `K = 2` frames (`2048` samples = `46.44 ms`), `L_la = 3` lookahead frames |
| Algorithmic / RT Latency | Model delay `6144` samples (**`139.3 ms`**); real-time chunked delay `8192` samples (**`185.8 ms`**) |
| Streaming State Footprint | `7.95 MiB` (9 packed 32-aligned FP16 `MLState` buffers, zero-initialized) |
| Package Size | Core ML Protected-W8 **`9.90 MiB`** (`~8.5 MiB` `.tar.gz`); CUDA Protected-W8 **`9.22 MiB`**; PyTorch FP32 `35.53 MiB` |
| Inference Speed (46.44 ms/chunk) | M4 ANE `5.60 ms` (**`8.29×`** RT, P99 `5.75 ms`)<br>M4 CPU `17.73 ms` (`2.62×` RT)<br>Desktop CUDA GPU (W8 + `--compile` + CUDA Graph) **`1.03 ms`** (**`45.05×`** RT) |

---

## Benchmarks & Comparisons

All raw per-track JSON records, SHA-256 audio manifests, and reproducible evaluation scripts are included in [`benchmarks/`](benchmarks/).

### 1. Seven-Model × Four-Dataset Full-Track Blind Benchmark (74 Tracks)

All seven models are scored end-to-end with the exact same unscaled full-track Vocal SDR, Accompaniment SDR (`mix - est_vocals`), and 1-second Silent Leak metric across **74 full-length 44.1 kHz stereo tracks**:
- **MUSDB50 (50 tracks)**: Full studio multi-track **MUSDB18-HQ Test** set.
- **CN8 (8 tracks)**: Commercial Chinese original + official instrumental paired blind set.
- **JP8 (8 tracks)**: Lossless Japanese (J-Pop / Anisong) same-album original + official off-vocal phase-aligned blind set (verified zero training overlap).
- **VOCALOID8 (8 tracks)**: Lossless Vocaloid / CeVIO / UTAU (Hatsune Miku, Kagamine Rin & Len, Luo Tianyi, Adachi Rei, KAFU, GUMI, Kaai Yuki) original + official off-vocal blind set (verified zero training overlap).

Full multi-model report: [`benchmarks/multi-model-20261218/REPORT.md`](benchmarks/multi-model-20261218/REPORT.md) · Apple M4 speed & Demucs v4 report: [`benchmarks/vs-demucs-20261210/REPORT.md`](benchmarks/vs-demucs-20261210/REPORT.md).

#### Vocal SDR (Mean / Median, dB ↑)

| Model | Mode / Latency | Params (Weight Size) | MUSDB50 (50) | CN8 (8) | JP8 (8) | VOCALOID8 (8) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | Non-causal BiLSTM / full-track | 28.26M (108 MiB) | 7.386 (7.729) | 7.041 (7.540) | 6.138 (6.314) | 6.741 (6.196) |
| Demucs v3 (`hdemucs_mmi`) | Non-causal / offline chunks | 83.65M (319 MiB) | 8.905 (9.100) | 8.757 (8.826) | 7.720 (7.472) | 8.229 (7.863) |
| Demucs v4 (`htdemucs`) | Non-causal / 7.8 s chunks | 41.98M (160 MiB) | 8.678 (9.379) | 8.651 (8.606) | 7.646 (7.434) | 8.061 (7.656) |
| Demucs v4 FT (`htdemucs_ft`) | Non-causal / 7.8 s chunks | 41.98M¹ (160 MiB¹) | 9.008 (9.692) | 8.893 (8.897) | 7.830 (7.552) | 8.632 (8.656) |
| **StarryStream v1 (W8)** | **Causal stream / 185.8 ms** | **9.24M (9.9 MiB)** | **9.426** (9.685) | 8.812 (8.903) | **8.217** (7.913) | **9.405** (**9.834**) |
| UVR MDX-Net (`Kim_Vocal_2`) | Non-causal / 5.9 s chunks | ONNX (63.7 MiB) | 10.423 (10.577) | 9.027 (9.383) | 8.720 (8.585) | 9.712 (9.652) |
| BS-RoFormer (`ViperX 1297`) | Non-causal / 8.0 s overlap-4 | 159.76M (610 MiB) | 12.361 (12.910) | 9.320 (10.070) | 9.900 (9.397) | 10.946 (11.111) |

#### Accompaniment SDR (Mean, dB ↑) & 1s Silent Leak (dB ↓)

| Model | MUSDB50 Accomp / Leak | CN8 Accomp / Leak | JP8 Accomp / Leak | VOCALOID8 Accomp / Leak |
| --- | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | 14.014 / -37.39 | 10.793 / -17.46 | 9.993 / -29.52 | 9.291 / -22.03 |
| Demucs v3 (`hdemucs_mmi`) | 15.533 / -38.11 | 12.510 / -28.89 | 11.576 / -53.26 | 10.780 / -34.47 |
| Demucs v4 (`htdemucs`) | 15.307 / -37.17 | 12.402 / -37.73 | 11.501 / -58.37 | 10.612 / -35.17 |
| Demucs v4 FT (`htdemucs_ft`) | 15.636 / -40.45 | 12.644 / -42.40 | 11.686 / -63.85 | 11.182 / -26.95 |
| **StarryStream v1 (W8)** | **16.054** / **-40.73** | 12.563 / -38.64 | **12.072** / -55.81 | **11.955** / **-52.23** |
| UVR MDX-Net (`Kim_Vocal_2`) | 17.051 / -37.04 | 12.780 / -28.20 | 12.575 / -31.96 | 12.262 / -26.92 |
| BS-RoFormer (`ViperX 1297`) | 18.990 / -40.52 | 13.073 / -66.16 | 13.757 / -66.08 | 13.496 / -44.03 |

> ¹ The full official `htdemucs_ft` 4-model bag totals ~168M parameters across 4 sub-models. Because its official vocal weights are `[0, 0, 0, 1]`, only the single nonzero vocal branch (41.98M) is evaluated here.\
> ² Key takeaway: **StarryStream v1** is the only low-latency causal streaming model in the table (9.24M / 9.9 MiB / 185.8 ms), outperforming `Open-Unmix` and all Demucs v3/v4 offline baselines (`hdemucs_mmi`, `htdemucs`, `htdemucs_ft`) across **MUSDB50, JP8, and VOCALOID8** while achieving the lowest 1-second silent leak among all seven models on both **MUSDB50 (`-40.73 dB`)** and **VOCALOID8 (`-52.23 dB`)**. On VOCALOID8, its median Vocal SDR (`9.834 dB`) even edges out offline vocal specialist `Kim_Vocal_2` (`9.652 dB`) with `25.3 dB` less silent leak. As expected for a 9.24M causal streaming model, it sits below dedicated offline vocal specialists (`Kim_Vocal_2`, 63.7 MiB) and heavyweight 160M offline SOTA (`BS-RoFormer 1297`, 610 MiB).

#### Paired Track-Level Comparison (`StarryStream v1 − Reference`)

95% confidence intervals are computed via 20,000-resample track-level paired bootstrap. Positive values favor StarryStream v1.

| Dataset | Reference | Mean Δ | 95% Bootstrap CI | Median Δ | Wins / Losses | > +0.2 dB / < -0.2 dB |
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

#### Independent 60-Second Interleaved Speed Benchmark (Apple M4)

Measured on the same 60-second stereo clip after warmup across 3 rotated-order rounds with no concurrent evaluation processes:

| Model | Runtime Backend | Latency Profile | Mean Time / 60s Audio | Overall RT Factor | 3-Run Range |
| --- | --- | --- | ---: | ---: | ---: |
| **StarryStream v1 (Protected-W8)** | Core ML `CPU_AND_NE` (ANE) | **185.8 ms real-time stream** | **7.496 s** | **8.00×** | 7.97–8.02× |
| `htdemucs` | PyTorch FP32 MPS (GPU) | 7.8 s non-causal segments | 7.524 s | 7.97× | 7.97–7.98× |
| `htdemucs_ft` (vocal branch only) | PyTorch FP32 MPS (GPU) | 7.8 s non-causal segments | 7.529 s | 7.97× | 7.90–8.03× |

> Note: Demucs throughput here reflects a single vocal sub-model on GPU using 7.8-second non-causal segments (not the default 4-stem `htdemucs_ft` CLI). High offline throughput on 7.8 s chunks does not provide low-latency streaming playback; StarryStream v1 runs on ANE with a fixed 185.8 ms streaming latency.

---

### 2. Precision & Runtime Backends

StarryStream v1 processes `46.44 ms` of audio per chunk (`K = 2`). Apple M4 runs use Core ML. Both CUDA latency measurements use the same desktop GPU with PyTorch `--compile` and CUDA Graphs.

| Backend | Precision | Size on Disk | Chunk Mean / P99 | RT Factor | MUSDB50 Vocal | MUSDB50 Accomp. | CN8 Vocal | CN16 Vocal | Silent Leak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 ANE | FP16 | 18.8 MiB | 5.60 / 5.75 ms | 8.30× | 9.425 (9.689) | 16.054 | 8.817 (8.907) | 8.645 (8.940) | -40.8 / -39.0 |
| M4 ANE | **Protected-W8 (Default)** | **9.90 MiB** | 5.60 / 5.75 ms | **8.29×** | 9.426 (9.685) | 16.054 | 8.812 (8.903) | 8.642 (8.939) | -40.7 / -38.6 |
| M4 CPU-only | FP16 | 18.8 MiB | 17.73 / 18.08 ms | 2.62× | — | — | — | — | — |
| CUDA | FP32 (Original) | 35.53 MiB | 1.87 / 1.97 ms | 24.87× | 9.429 (9.694) | 16.057 | 8.805 (8.889) | — | -41.1 / -39.5 |
| CUDA | **Protected-W8 (Quantized)** | **9.22 MiB** | **1.03 / 1.09 ms** | **45.05×** | 9.429 (9.693) | 16.057 | 8.796 (8.879) | — | -40.9 / -39.1 |

Vocal and accompaniment scores are mean SDR in dB, with median vocal SDR in parentheses. Silent leakage is measured in dB over 1-second windows on MUSDB50 / CN8. A dash (`—`) marks an unmeasured value.

- On **[M4 ANE](benchmarks/v1/)**, Protected-W8 reduces package size from 18.8 MiB to 9.90 MiB. P99 chunk latency stays at 5.75 ms and mean vocal SDR on MUSDB50 changes by just +0.0002 dB.
- On **[CUDA](benchmarks/v1/cuda_w8.json)**, Protected-W8 (`W8A16`) delivers **1.81×** the throughput of the original FP32 model and reduces peak VRAM from 130.3 MiB to 82.7 MiB. Across 74 tracks from MUSDB50, CN8, JP8, and VOCALOID8, mean vocal SDR differs by less than 0.009 dB on each dataset.

---

### 3. Evaluation Protocol & Caveats

- **SDR Metric**: $\mathrm{SDR} = 10 \log_{10}\left(\sum r^2 \big/ \sum (r - \hat{r})^2\right)$ computed per full track and averaged arithmetically across tracks; accompaniment is defined uniformly as $\mathrm{mix} - \hat{v}$.
- **Silent Leak**: On 1-second windows where reference vocals are below `-65 dBFS` and accompaniment is active, the ratio (in dB) of estimated vocal energy to accompaniment energy (lower is better).
- **Caveats**:
  - **Commercial mix/off-vocal reference ceiling**: CN8, JP8, and VOCALOID8 each contain 8 tracks whose vocal references come from phase-aligned subtraction of commercial mixes and official instrumentals. Slight mastering residuals lower absolute SDR compared to studio stems, and only tracks with qualifying `<-65 dBFS` 1-second silent windows contribute to the silent-leak mean; MUSDB50 remains the primary studio-stem benchmark.
  - **CN8 vs. JP8 / VOCALOID8**: On CN8, the mean difference vs. `htdemucs_ft` is `-0.081 dB` (95% CI spans zero), and `htdemucs_ft` has slightly lower silent-segment leakage (`-42.40` vs `-38.64 dB`). On JP8 and VOCALOID8, StarryStream v1 leads `htdemucs_ft` by `+0.387 dB` (8/8 wins) and `+0.773 dB` (7/1 wins), respectively.
  - **Causal streaming vs. offline specialists**: Under strict 185.8 ms causality and a 9.235M / 9.9 MiB on-device budget, StarryStream v1 remains below dedicated non-causal offline vocal models (`Kim_Vocal_2`: 63.7 MiB, `10.423 dB` on MUSDB50) and heavyweight offline SOTA (`BS-RoFormer 1297`: 159.76M / 610 MiB, `12.361 dB` on MUSDB50).

---

## Architecture Overview

`StarryStream v1` (`StarryStream-SCNet`) combines a strictly causal sparse subband encoder-decoder with a hybrid dual-path bottleneck engineered for Apple Silicon ANE and low-latency streaming:

1. **Causal STFT / iSTFT Frontend**: 44.1 kHz stereo, `n_fft = 4096`, `hop = 1024`, periodic Hann window with exact COLA overlap-add ($\sum w^2 = 1.5$). Full-sequence and `K = 2` chunked streaming parity is `< 5e-8` max abs diff in FP32.
2. **Vocal-Optimized 3-Stage Subband Encoder/Decoder (`freq_profile = "f96"`)**:
   - Frequency stages: `2048 → 768 → 352 → 96`, channels `C = (32, 64, 192)`, 100% 32-aligned and `ConvTranspose2d`-free (uses 1D PixelShuffle upsampling + gated skip fusion).
   - Uses `LeakyReLU(0.1)` rather than `SiLU` to avoid coarse FP16 LUT quantization errors observed for `mil.silu` on Apple M4 ANE.
   - Outputs a complex ratio mask (CRM) + complex residual aligned to the `L_la = 3` delayed mixture STFT, gated by a frame-level causal vocal activity head.
3. **8-Layer Hybrid Dual-Path Bottleneck (`D = 192, L = 8, H = 6, d_h = 32`)**:
   - **Cross-Band**: 0-ms latency bidirectional Gated RoPE self-attention + LeakyReGLU FFN.
   - **Narrow-Band**: Causal depthwise conv (`k = 5`) + 96-parallel unidirectional GRU + **Causal Sliding-Window Local GQA** on layers `(2, 4, 6, 7)` (`W = 64` frames = `1.49 s`, `H_kv = 2`, learnable ALiBi-initialized relative bias, zero-init `state_la_valid`).

---

## Released Artifacts

All release artifacts live in [`models/`](models/) with full checksums in [`models/provenance.json`](models/provenance.json):

| Artifact | Target Platform / Runtime | Precision & State Mode | Size | Key SHA-256 |
| --- | --- | --- | ---: | --- |
| [`models/StarryStream.mlpackage`](models/StarryStream.mlpackage) | **macOS 15+ / iOS 18+ Core ML (Default)** | Protected-W8 + native zero-copy `MLState` | 9.90 MiB | `weight.bin`: `8354efd9...658` |
| [`models/StarryStream-macOS14.mlpackage`](models/StarryStream-macOS14.mlpackage) | macOS 14+ / iOS 17+ Core ML (Fallback) | Protected-W8 + explicit State I/O | 9.90 MiB | `weight.bin`: `be64f801...80a` |
| [`models/starry-stream-v1-w8-cuda.pt`](models/starry-stream-v1-w8-cuda.pt) | **NVIDIA CUDA (PyTorch Default)** | Protected-W8 (`W8A16` INT8+FP16) | **9.22 MiB** | `4186f5ec...041` |
| [`models/starry-stream-v1.pt`](models/starry-stream-v1.pt) | PyTorch (CPU / CUDA / MPS / Re-export) | FP32 inference weights | 35.53 MiB | `c02853ad...47b` |

---

## Quick Start

### Install

```bash
pip install -e .
# For Core ML inference or export on macOS:
pip install -e ".[coreml]"
```

### CLI

```bash
# Default Core ML (ANE) streaming separation on macOS
starry-stream input.flac -o out/

# Recommended on NVIDIA CUDA: Protected-W8 + --compile (fused dequant + CUDA Graphs)
starry-stream input.flac -o out/ --model models/starry-stream-v1-w8-cuda.pt --device cuda --compile

# PyTorch FP32 streaming separation on CPU / MPS / CUDA
starry-stream input.flac -o out/ --model models/starry-stream-v1.pt --device cpu
```

Writes zero-lag aligned `out/<name>_vocals.wav` and `out/<name>_accompaniment.wav` (44.1 kHz stereo float32).

### Python API

```python
import soundfile as sf
from starry_stream import load_checkpoint
from starry_stream.cli import separate_coreml_streaming, separate_pytorch_streaming

audio, sr = sf.read("song.wav", dtype="float32", always_2d=True)
assert sr == 44100
mix = audio.T  # [2, N]

# Option A: Apple Silicon Core ML (MLState, ANE)
vocals, sec = separate_coreml_streaming("models/StarryStream.mlpackage", mix)

# Option B: NVIDIA CUDA Protected-W8 (W8A16 + CUDA Graphs)
model_w8 = load_checkpoint("models/starry-stream-v1-w8-cuda.pt", map_location="cuda")
vocals_cuda, sec_cuda = separate_pytorch_streaming(model_w8, mix, device="cuda", compile_step=True)

# Option C: PyTorch FP32 streaming (CPU / CUDA / MPS)
model = load_checkpoint("models/starry-stream-v1.pt", map_location="cpu")
vocals_pt, sec_pt = separate_pytorch_streaming(model, mix, device="cpu")

accompaniment = mix - vocals
```

### Re-exporting Core ML & CUDA Protected-W8 Packages

```bash
# Re-export Core ML (FP16 & Protected-W8)
python scripts/export_coreml.py \
  --checkpoint models/starry-stream-v1.pt \
  --out-dir exported \
  --variant all

# Re-export CUDA Protected-W8 (W8A16, default float16 scales; optional --compute-dtype bfloat16)
python scripts/export_cuda_w8.py \
  --checkpoint models/starry-stream-v1.pt \
  --out models/starry-stream-v1-w8-cuda.pt
```

### Native macOS / Core ML Integration Notes

- **Input**: `stft` with shape `[1, 4, 2049, 2]` (`Float32`), channels `[L_re, L_im, R_re, R_im]`, computed with `n_fft = 4096, hop = 1024`, periodic Hann window, and orthonormal FFT scaling (`1 / sqrt(4096)`).
- **Outputs**: `vocals_stft` `[1, 4, 2049, 2]` (`Float32`) and `vocal_prob` `[1, 1, 2]`.
- **State**: On macOS 15+, `model.makeState()` zero-initializes all 9 internal `MLState` buffers; recreate or zero the state on seek/track change.
- **Latency Alignment**:
  - Offline extraction: zero-pad the end by `6144` samples (rounded up to a multiple of `2048`) and discard the first `6144` output samples for exact 0-sample alignment.
  - Real-time karaoke / accompaniment playback: set the dry delay line to `8192` samples (`6144` model delay + `2048` chunking = `185.76 ms`). Calibrated vocal residual constants: `residualDecibels = -15.0 dB`, `residualCorrelation = 0.08`.

---

## Acknowledgements

- Adopted by [Starry Player](https://github.com/Mrs4s/StarryPlayer).
- Benchmarked against **Open-Unmix (UMX-L)**, **Demucs v3 / v4** (`hdemucs_mmi`, `htdemucs`, `htdemucs_ft`), **UVR MDX-Net (`Kim_Vocal_2`)**, and **BS-RoFormer (`ViperX 1297`)** on **MUSDB18-HQ** and cross-language test sets.

## License

The [MIT License](LICENSE) covers the architecture implementation, inference and export code, and documentation. The [Modified MIT License](models/LICENSE) covers pretrained weights (`.pt`), Core ML packages (`.mlpackage`), and derivatives such as converted, quantized, pruned, or fine-tuned versions. It permits commercial use and integration into closed-source products.

If you integrate the model into a product or service you offer to third parties, you must clearly display the following credit in its user interface, About page, credits, or accompanying user documentation.

> Powered by StarryStream by Mrs4s

The credit is required whether the model is bundled, downloaded on demand, or hosted remotely. API providers may place it in their API documentation. When distributing copies or substantial portions of the model, also include the [full model license](models/LICENSE) with its copyright notice.

Personal use and internal use within an organization require no public credit. Sharing separated vocals or accompaniment alone requires no model attribution.
