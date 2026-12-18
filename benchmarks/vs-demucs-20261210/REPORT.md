# StarryStream 与官方 Demucs 的完整曲目对照评测

日期：2026-12-10。硬件：Apple M4（Mac16,10，32 GiB 内存）。完整 50 首 MUSDB18-HQ Test + 8 首华语配对歌曲。两个 Demucs 版本依次在 GPU 上运行；StarryStream 在 ANE 上并行完成音质评测。独立测速在所有音质进程退出后进行。

## 结论

StarryStream v1 的人声分离质量已达到 Demucs v4 FT 这一档。本轮 MUSDB50：对普通 htdemucs 平均高 0.747 dB（40/50 胜），对 htdemucs_ft 高 0.418 dB（34/50 胜，配对中位差 +0.421 dB，均值差 95% bootstrap CI 为 [+0.122,+0.730] dB）。

CN8：StarryStream 对 FT 平均低 0.081 dB，差值区间跨过零，可视为本组测试中接近；FT 的静音段泄漏更低。因此不应把 MUSDB 上的优势解释为所有歌曲和所有指标都更好。

StarryStream v1 以 9.235M 参数、9.90 MiB 包体和约 185.8 ms 固定流式延迟实现这一质量；Demucs 单模型为 41.984M 参数，采用 7.8 秒非因果分段。独立吞吐见后表。

## 协议

- 输入为同一份 44.1 kHz 立体声音频，逐文件 SHA-256 见 `results/manifest.json`。全曲评分，不挑选片段。
- SDR = 10 log10(Σ reference² / Σ(reference − estimate)²)，每首整曲计算，再对曲目取算术平均。未做尺度投影或额外延迟搜索。伴奏统一为 mix − estimated vocals。
- Demucs 4.0.1：官方默认整曲均值/标准差归一化，FP32、PyTorch MPS、7.8 秒分段、25% 重叠、shifts=1；逐曲固定随机种子。
- htdemucs：官方 `955717e8`。htdemucs_ft：官方 `04573f0d` 人声子模型；官方四模型包的人声权重为 [0,0,0,1]，因此无需运行另外三个人声权重为零的子模型。此处 FT 吞吐是这个人声分支的吞吐，不能当作默认四声部 CLI 的吞吐。
- StarryStream：Protected-W8（`models/StarryStream.mlpackage`），CPU_AND_NE、K=2、三帧前瞻、原生 MLState；补尾并裁掉 6144 样本模型延迟。
- 吞吐按各自整曲推理函数计时，不含文件读取、质量评分、首次加载与预热。StarryStream 计时循环含 STFT/ISTFT，全曲补零与 MLState 创建在计时之外；Demucs 含官方分段、重叠和归一化。运行后端不同，因此吞吐反映当前部署方式。
- 静音泄漏：真人声低于 −65 dBFS 且有伴奏的 1 秒区间，人声估计能量相对伴奏能量；数值越低越好。SDR 越高越好。

## 全量音质结果

下表吞吐来自共享负载下的完整音质评测，只作为运行记录；正式速度比较见独立测速。

| 数据集 | 模型 | 人声 SDR 均值 | 人声 SDR 中位 | 伴奏 SDR 均值 | 静音泄漏均值 | 吞吐 |
|---|---|---:|---:|---:|---:|---:|
| MUSDB50 | starry-stream | 9.426 | 9.685 | 16.054 | -40.727 | 7.62× |
| MUSDB50 | htdemucs | 8.678 | 9.379 | 15.307 | -37.171 | 5.90× |
| MUSDB50 | htdemucs_ft | 9.008 | 9.692 | 15.636 | -40.450 | 5.58× |
| CN8 | starry-stream | 8.812 | 8.903 | 12.563 | -38.645 | 7.65× |
| CN8 | htdemucs | 8.651 | 8.606 | 12.402 | -37.727 | 3.91× |
| CN8 | htdemucs_ft | 8.893 | 8.897 | 12.644 | -42.402 | 8.13× |

## 独立测速

相同 60 秒片段，预热后各运行三次，交错轮换模型顺序；此时没有其他音质评测进程运行。桌面环境仍为共享环境。

| 模型 | 每 60 秒音频平均耗时 | 总体实时倍速 | 三次倍速范围 |
|---|---:|---:|---:|
| starry-stream | 7.496 s | 8.00× | 7.97–8.02× |
| htdemucs | 7.524 s | 7.97× | 7.97–7.98× |
| htdemucs_ft | 7.529 s | 7.97× | 7.90–8.03× |

## 逐曲配对比较

差值为 StarryStream − 对照模型；正数表示 StarryStream 更好。置信区间为曲目级配对 bootstrap（20,000 次重采样），不等同于泛化到所有音乐的保证。

| 数据集 | 对照 | 均值差 dB | 95% bootstrap CI | 中位差 dB | 胜 / 负 | 高于 0.2 dB / 低于 −0.2 dB |
|---|---|---:|---:|---:|---:|---:|
| MUSDB50 | htdemucs | +0.747 | [+0.444, +1.060] | +0.700 | 40 / 10 | 38 / 3 |
| MUSDB50 | htdemucs_ft | +0.418 | [+0.122, +0.730] | +0.421 | 34 / 16 | 32 / 8 |
| CN8 | htdemucs | +0.161 | [-0.024, +0.367] | +0.124 | 5 / 3 | 3 / 0 |
| CN8 | htdemucs_ft | -0.081 | [-0.292, +0.163] | -0.202 | 3 / 5 | 2 / 4 |

## 最大差异曲目（MUSDB50）

### 对照 htdemucs

| 曲目 | StarryStream | 对照 | 差值 dB |
|---|---:|---:|---:|
| Punkdisco - Oral Hygiene | 7.244 | 9.974 | -2.730 |
| Skelpolu - Resurrection | 0.386 | 2.128 | -1.742 |
| PR - Oh No | 1.895 | 2.130 | -0.236 |
| We Fell From The Sky - Not You | 6.725 | 6.907 | -0.182 |
| Mu - Too Bright | 10.040 | 10.173 | -0.133 |
| Sambasevam Shanmugam - Kaathaadi | 15.656 | 13.743 | +1.913 |
| PR - Happy Daze | 3.775 | 1.205 | +2.570 |
| The Sunshine Garcia Band - For I Am The Moon | 13.277 | 10.300 | +2.977 |
| Little Chicago's Finest - My Own | 12.732 | 9.371 | +3.361 |
| Lyndsey Ollard - Catching Up | 15.918 | 11.259 | +4.659 |

### 对照 htdemucs_ft

| 曲目 | StarryStream | 对照 | 差值 dB |
|---|---:|---:|---:|
| Punkdisco - Oral Hygiene | 7.244 | 10.242 | -2.998 |
| Skelpolu - Resurrection | 0.386 | 2.188 | -1.803 |
| PR - Oh No | 1.895 | 3.314 | -1.420 |
| Mu - Too Bright | 10.040 | 10.584 | -0.543 |
| Motor Tapes - Shore | 9.286 | 9.642 | -0.356 |
| Enda Reilly - Cur An Long Ag Seol | 13.305 | 11.829 | +1.476 |
| Sambasevam Shanmugam - Kaathaadi | 15.656 | 14.066 | +1.590 |
| PR - Happy Daze | 3.775 | 1.117 | +2.658 |
| The Sunshine Garcia Band - For I Am The Moon | 13.277 | 10.584 | +2.693 |
| Lyndsey Ollard - Catching Up | 15.918 | 11.128 | +4.790 |

## 核验与复现

- StarryStream 58 首相对独立 W8 复测（`benchmarks/v1/eval58_cn16_w8.json`）的逐曲 SDR 最大绝对差：`0.000548392 dB`。
- 官方 Demucs 权重的完整 SHA-256 已核验，见各结果 JSON 的 metadata。
- CPU/MPS 7.8 秒短段数值核验：htdemucs 波形一致性 SNR 76.53 dB，htdemucs_ft 83.25 dB；这是后端输出一致性指标，不是分离 SDR。
- 参数量：StarryStream 9,235,281；两个 Demucs 单模型均为 41,984,456。完整 htdemucs_ft 四模型包有四套参数，本评测仅计算人声所需的一套。
- 当前 StarryStream 实时固定算法延迟为 8192/44100 = 185.76 ms；Demucs 使用非因果 7.8 秒分段，吞吐高于实时不代表支持同样低延迟的流式播放。
- CN8 只有 8 首，且真值来自商业原曲/伴奏配对，不等同于录音室独立人声真值；MUSDB50 作为主要质量结论依据。

```sh
uv venv --python python3.12 .venv-bench
uv pip install --python .venv-bench/bin/python -r benchmarks/vs-demucs-20261210/requirements-lock.txt
mkdir -p benchmarks/vs-demucs-20261210/weights
curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th -o benchmarks/vs-demucs-20261210/weights/955717e8-8726e21a.th
curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th -o benchmarks/vs-demucs-20261210/weights/04573f0d-f3cf25b2.th
.venv-bench/bin/python benchmarks/vs-demucs-20261210/evaluate.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/verify_backend.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/speed.py --musdb /path/to/musdb18hq/test
.venv-bench/bin/python benchmarks/vs-demucs-20261210/compare.py
```
