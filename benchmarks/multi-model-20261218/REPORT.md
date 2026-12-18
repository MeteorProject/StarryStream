# Multi-Model & Cross-Language Full-Track Benchmark (`2026-12-18`)

This report documents the unified full-track evaluation of **StarryStream v1** against six open-source vocal separation models across **74 full-length 44.1 kHz stereo tracks** spanning four benchmarks:

- **MUSDB50** (50 tracks): Complete studio multi-track **MUSDB18-HQ Test** set (`12,471.0 s`).
- **CN8** (8 tracks): Commercial Chinese vocal + official instrumental paired blind set (`1,803.1 s`).
- **JP8** (8 tracks): Commercial Japanese (J-Pop / Anisong) lossless original + official off-vocal paired blind set (`1,798.8 s`, quiet residual `-40.75` to `-18.21 dB`).
- **VOCALOID8** (8 tracks): Lossless Vocaloid / CeVIO / UTAU original + official off-vocal paired blind set (`1,652.3 s`, covering Hatsune Miku, Kagamine Rin & Len, Luo Tianyi, Adachi Rei, KAFU, GUMI, and Kaai Yuki; quiet residual `-31.65` to `-17.22 dB`).

All tracks in **JP8** and **VOCALOID8** were sourced from lossless same-album official original + instrumental pairs, sub-sample phase-aligned and gain-fitted (`vocals = mixture - gain * aligned_inst`), and verified excluded from training data.

---

## Evaluated Models

| Model | Mode / Algorithmic Latency | Parameters | Weight Size | Official Checkpoint / SHA-256 (prefix) |
| --- | --- | ---: | ---: | --- |
| Open-Unmix (`UMX-L`) | Non-causal BiLSTM / full-track | 28.26M | 108 MiB | `vocals-bccbd9aa.pth` (`bccbd9aa...fe6`, `niter=1, residual=True`) |
| Demucs v3 (`hdemucs_mmi`) | Non-causal / offline chunks | 83.65M | 319 MiB | `75fc33f5-1941ce65.th` (`75fc33f5`, `shifts=1, overlap=0.25`) |
| Demucs v4 (`htdemucs`) | Non-causal / 7.8 s chunks | 41.98M | 160 MiB | `955717e8-8726e21a.th` (`955717e8`, `shifts=1, overlap=0.25`) |
| Demucs v4 FT (`htdemucs_ft`) | Non-causal / 7.8 s chunks | 41.98M¹ | 160 MiB¹ | `04573f0d-f3cf25b2.th` (`04573f0d`, vocal branch only, `shifts=1, overlap=0.25`) |
| **StarryStream v1 (W8)** | **Causal stream / 185.8 ms** | **9.24M** | **9.9 MiB** | `models/StarryStream.mlpackage` (`weight.bin`: `8354efd9...658`, Apple M4 ANE) |
| UVR MDX-Net (`Kim_Vocal_2`) | Non-causal / 5.9 s chunks | ONNX | 63.7 MiB | `Kim_Vocal_2.onnx` (`ce74ef3b...c8b`, `n_fft=7680, dim_f=3072, dim_t=256, compensate=1.009`) |
| BS-RoFormer (`ViperX 1297`) | Non-causal / 8.0 s overlap-4 | 159.76M | 610 MiB | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (`5b84f37e...5aa`, `overlap=4`, official YAML FP16 AMP²) |

> ¹ Full `htdemucs_ft` 4-model bag totals ~168M parameters; its official vocal branch weights are `[0, 0, 0, 1]`, so only the vocal sub-model (41.98M) is evaluated.\
> ² Official YAML sets `use_amp: true` (`float16`); verified identical to FP32 on full-track MUSDB18-HQ SDR to 4 decimal places (`13.8301 dB` vs `13.8301 dB`).\
> ³ On `MUSDB50`, `Open-Unmix (UMX-L)` produced 16,384 non-finite Wiener samples (0.08% of track length) on `Punkdisco - Oral Hygiene`; those samples were replaced with `0.0` prior to scoring.

---

## 1. Vocal SDR (Mean / Median, dB ↑)

| Model | Mode / Latency | Params (Size) | MUSDB50 (50) | CN8 (8) | JP8 (8) | VOCALOID8 (8) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | Non-causal / offline | 28.26M (108 MiB) | 7.386 (7.729) | 7.041 (7.540) | 6.138 (6.314) | 6.741 (6.196) |
| Demucs v3 (`hdemucs_mmi`) | Non-causal / offline | 83.65M (319 MiB) | 8.905 (9.100) | 8.757 (8.826) | 7.720 (7.472) | 8.229 (7.863) |
| Demucs v4 (`htdemucs`) | Non-causal / 7.8 s | 41.98M (160 MiB) | 8.678 (9.379) | 8.651 (8.606) | 7.646 (7.434) | 8.061 (7.656) |
| Demucs v4 FT (`htdemucs_ft`) | Non-causal / 7.8 s | 41.98M¹ (160 MiB¹) | 9.008 (9.692) | 8.893 (8.897) | 7.830 (7.552) | 8.632 (8.656) |
| **StarryStream v1 (W8)** | **Causal stream / 185.8 ms** | **9.24M (9.9 MiB)** | **9.426** (9.685) | 8.812 (8.903) | **8.217** (7.913) | **9.405** (**9.834**) |
| UVR MDX-Net (`Kim_Vocal_2`) | Non-causal / 5.9 s | ONNX (63.7 MiB) | 10.423 (10.577) | 9.027 (9.383) | 8.720 (8.585) | 9.712 (9.652) |
| BS-RoFormer (`ViperX 1297`) | Non-causal / 8.0 s | 159.76M (610 MiB) | 12.361 (12.910) | 9.320 (10.070) | 9.900 (9.397) | 10.946 (11.111) |

## 2. Accompaniment SDR (Mean, dB ↑) & 1s Silent Leak (dB ↓)

Accompaniment is defined uniformly as `mix - est_vocals`. Silent leak measures the dB ratio of estimated vocal energy to accompaniment energy on 1-second windows where reference vocals are below `-65 dBFS` and accompaniment is active.

| Model | MUSDB50 Accomp / Leak | CN8 Accomp / Leak | JP8 Accomp / Leak | VOCALOID8 Accomp / Leak |
| --- | ---: | ---: | ---: | ---: |
| Open-Unmix (`UMX-L`) | 14.014 / -37.39 | 10.793 / -17.46 | 9.993 / -29.52 | 9.291 / -22.03 |
| Demucs v3 (`hdemucs_mmi`) | 15.533 / -38.11 | 12.510 / -28.89 | 11.576 / -53.26 | 10.780 / -34.47 |
| Demucs v4 (`htdemucs`) | 15.307 / -37.17 | 12.402 / -37.73 | 11.501 / -58.37 | 10.612 / -35.17 |
| Demucs v4 FT (`htdemucs_ft`) | 15.636 / -40.45 | 12.644 / -42.40 | 11.686 / -63.85 | 11.182 / -26.95 |
| **StarryStream v1 (W8)** | **16.054** / **-40.73** | 12.563 / -38.64 | **12.072** / -55.81 | **11.955** / **-52.23** |
| UVR MDX-Net (`Kim_Vocal_2`) | 17.051 / -37.04 | 12.780 / -28.20 | 12.575 / -31.96 | 12.262 / -26.92 |
| BS-RoFormer (`ViperX 1297`) | 18.990 / -40.52 | 13.073 / -66.16 | 13.757 / -66.08 | 13.496 / -44.03 |

> Note: On commercial mix/off-vocal paired sets, only tracks with qualifying `<-65 dBFS` 1-second vocal-silent windows contribute to the silent-leak average (50/50 on MUSDB50, 5/8 on CN8, 2/8 on JP8, 4/8 on VOCALOID8).

---

## 3. Paired Track-Level Bootstrap (`StarryStream v1 W8 − Reference`)

20,000-resample track-level paired bootstrap (`seed = 20261218`). Positive values favor StarryStream v1.

| Dataset | Reference | Mean Δ | 95% Bootstrap CI | Median Δ | Wins / Losses | > +0.2 / < -0.2 dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MUSDB50** | vs `Open-Unmix (UMX-L)` | **+2.040 dB** | `[+1.762, +2.308] dB` | +2.091 dB | **48 / 2** | 48 / 2 |
| **MUSDB50** | vs `Demucs v3 (hdemucs_mmi)` | **+0.521 dB** | `[+0.273, +0.758] dB` | +0.575 dB | **40 / 10** | 35 / 5 |
| **MUSDB50** | vs `Demucs v4 (htdemucs)` | **+0.747 dB** | `[+0.449, +1.058] dB` | +0.700 dB | **40 / 10** | 38 / 3 |
| **MUSDB50** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.418 dB** | `[+0.124, +0.729] dB` | +0.421 dB | **34 / 16** | 32 / 8 |
| MUSDB50 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.997 dB | `[-1.290, -0.649] dB` | -1.162 dB | 5 / 45 | 4 / 43 |
| MUSDB50 | vs `BS-RoFormer (ViperX 1297)` | -2.936 dB | `[-3.354, -2.529] dB` | -2.797 dB | 2 / 48 | 2 / 48 |
| **CN8** | vs `Open-Unmix (UMX-L)` | **+1.771 dB** | `[+1.175, +2.470] dB` | +1.499 dB | **8 / 0** | 8 / 0 |
| CN8 | vs `Demucs v3 (hdemucs_mmi)` | +0.055 dB | `[-0.149, +0.268] dB` | -0.000 dB | 4 / 4 | 3 / 2 |
| CN8 | vs `Demucs v4 (htdemucs)` | +0.161 dB | `[-0.026, +0.367] dB` | +0.124 dB | 5 / 3 | 3 / 0 |
| CN8 | vs `Demucs v4 FT (htdemucs_ft)` | -0.081 dB | `[-0.293, +0.167] dB` | -0.202 dB | 3 / 5 | 2 / 4 |
| CN8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.215 dB | `[-0.435, -0.025] dB` | -0.135 dB | 3 / 5 | 0 / 4 |
| CN8 | vs `BS-RoFormer (ViperX 1297)` | -0.508 dB | `[-1.012, -0.045] dB` | -0.430 dB | 3 / 5 | 1 / 4 |
| **JP8** | vs `Open-Unmix (UMX-L)` | **+2.079 dB** | `[+1.606, +2.705] dB` | +1.937 dB | **8 / 0** | 8 / 0 |
| **JP8** | vs `Demucs v3 (hdemucs_mmi)` | **+0.496 dB** | `[+0.336, +0.694] dB` | +0.508 dB | **8 / 0** | 7 / 0 |
| **JP8** | vs `Demucs v4 (htdemucs)` | **+0.571 dB** | `[+0.346, +0.919] dB` | +0.405 dB | **8 / 0** | 8 / 0 |
| **JP8** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.387 dB** | `[+0.204, +0.654] dB` | +0.262 dB | **8 / 0** | 6 / 0 |
| JP8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.503 dB | `[-0.733, -0.275] dB` | -0.389 dB | 0 / 8 | 0 / 6 |
| JP8 | vs `BS-RoFormer (ViperX 1297)` | -1.684 dB | `[-2.234, -1.267] dB` | -1.494 dB | 0 / 8 | 0 / 8 |
| **VOCALOID8** | vs `Open-Unmix (UMX-L)` | **+2.664 dB** | `[+1.868, +3.574] dB` | +2.215 dB | **8 / 0** | 8 / 0 |
| **VOCALOID8** | vs `Demucs v3 (hdemucs_mmi)` | **+1.176 dB** | `[+0.493, +1.931] dB` | +1.002 dB | **7 / 1** | 6 / 0 |
| **VOCALOID8** | vs `Demucs v4 (htdemucs)` | **+1.344 dB** | `[+0.663, +2.126] dB` | +1.105 dB | **8 / 0** | 7 / 0 |
| **VOCALOID8** | vs `Demucs v4 FT (htdemucs_ft)` | **+0.773 dB** | `[+0.320, +1.169] dB` | +0.935 dB | **7 / 1** | 6 / 1 |
| VOCALOID8 | vs `UVR MDX-Net (Kim_Vocal_2)` | -0.307 dB | `[-0.672, +0.102] dB` | -0.405 dB | 2 / 6 | 1 / 5 |
| VOCALOID8 | vs `BS-RoFormer (ViperX 1297)` | -1.541 dB | `[-1.902, -1.207] dB` | -1.296 dB | 0 / 8 | 0 / 8 |

---

## Artifacts in This Directory

- `comparison.json`: Complete summary metrics and 20,000-resample paired bootstrap intervals + per-track deltas.
- `jp8_vocaloid8_manifest.json`: SHA-256 audio hashes, lengths, and quiet-residual verification values for JP8 + VOCALOID8.
- `results/*.json`: Unified per-track records for all 7 models across MUSDB50, CN8, JP8, and VOCALOID8.
