# Benchmarks

This directory contains the reproducible evaluation scripts and raw measurement artifacts behind the numbers reported in the repository README.

## Contents

- `multi-model-20261218/`: Unified 7-model × 4-dataset full-track blind benchmark (74 tracks: MUSDB50, CN8, JP8, VOCALOID8) comparing StarryStream v1 (`models/StarryStream.mlpackage`, 9.24M / 9.9 MiB / 185.8 ms causal streaming) against `Open-Unmix (UMX-L)`, `Demucs v3 (hdemucs_mmi)`, `Demucs v4 (htdemucs)`, `Demucs v4 FT (htdemucs_ft)`, `UVR MDX-Net (Kim_Vocal_2)`, and `BS-RoFormer (ViperX 1297)`.
  - `REPORT.md`: Full 7-model cross-language benchmark report.
  - `comparison.json`: Summary metrics, 20,000-resample paired bootstrap 95% CIs, and per-track SDR deltas across all 4 datasets.
  - `jp8_vocaloid8_manifest.json`: Audio SHA-256 hashes and quiet-residual alignment verification for JP8 and VOCALOID8.
  - `results/`: Unified per-track JSON records for all 7 models across 74 tracks.
- `vs-demucs-20261210/`: Paired full-track blind evaluation comparing StarryStream v1 (`models/StarryStream.mlpackage`, Protected-W8 on Apple M4 ANE) against official Demucs v4 (`htdemucs` `955717e8` and `htdemucs_ft` `04573f0d` vocal branch on PyTorch MPS) on all 50 tracks of MUSDB18-HQ Test and 8 Chinese paired tracks (CN8), plus an independent 60-second interleaved speed benchmark and CPU/MPS backend parity verification.
  - `REPORT.md`: Full benchmark report.
  - `comparison.json`: Summary metrics, 20,000-resample paired bootstrap 95% CIs, and per-track SDR deltas.
  - `speed-benchmark.json`: Independent rotated-order 60-second throughput measurements.
  - `backend-parity.json`: Demucs CPU vs MPS waveform consistency verification.
  - `results/`: Per-track JSON records (`starry-stream.json`, `htdemucs.json`, `htdemucs_ft.json`) and audio SHA-256 `manifest.json`.
  - `evaluate.py`, `verify_backend.py`, `speed.py`, `compare.py`, `eval_metrics.py`, `requirements-lock.txt`: Reproducible evaluation harness.
- `v1/`: Precision and runtime benchmarks for StarryStream v1.
  - `eval58_cn16_w8.json` / `eval58_cn16_fp16.json`: Full per-track results on MUSDB50, CN8, and CN16 comparing Protected-W8 and FP16 on Apple M4 ANE.
  - `latency-m4.json`: Apple M4 ANE and CPU chunk latency distributions (mean / P50 / P95 / P99 and real-time factor).
  - `cuda_w8.json`: CUDA Protected-W8 (`W8A16`) vs. FP16 and FP32 chunk latency, VRAM, and full 74-track SDR parity on desktop and datacenter CUDA GPUs. The file size and SHA-256 identify the published W8 checkpoint. Its inference tensors match those used for the recorded measurements.

## Reproducing the Demucs v4 Comparison (macOS Apple Silicon)

Provide your local MUSDB18-HQ `test/` directory (containing 50 track folders with `mixture.wav` and `vocals.wav`):

```sh
uv venv --python python3.12 .venv-bench
uv pip install --python .venv-bench/bin/python -r benchmarks/vs-demucs-20261210/requirements-lock.txt

mkdir -p benchmarks/vs-demucs-20261210/weights
curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th \
  -o benchmarks/vs-demucs-20261210/weights/955717e8-8726e21a.th
curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th \
  -o benchmarks/vs-demucs-20261210/weights/04573f0d-f3cf25b2.th

.venv-bench/bin/python benchmarks/vs-demucs-20261210/evaluate.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/verify_backend.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/speed.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/compare.py
```
