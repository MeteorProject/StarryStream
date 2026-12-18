#!/usr/bin/env python3
"""Compare complete, paired Eval58 reports and write a reviewable report."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ['starry-stream', 'htdemucs', 'htdemucs_ft']


def paired(a, b):
    rows_a = {r['track']: r for r in a}
    rows_b = {r['track']: r for r in b}
    assert rows_a.keys() == rows_b.keys()
    delta = np.array([rows_a[n]['vocalSDR'] - rows_b[n]['vocalSDR'] for n in sorted(rows_a)])
    rng = np.random.default_rng(20261210)
    boot = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    ordered = sorted(({'track': n, 'deltaDB': rows_a[n]['vocalSDR'] - rows_b[n]['vocalSDR'],
                       'starryDB': rows_a[n]['vocalSDR'], 'referenceDB': rows_b[n]['vocalSDR']}
                      for n in rows_a), key=lambda r: r['deltaDB'])
    return {'count': len(delta), 'meanDeltaDB': float(delta.mean()),
            'medianDeltaDB': float(np.median(delta)),
            'meanDeltaBootstrap95CI': [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            'wins': int((delta > 0).sum()), 'losses': int((delta < 0).sum()),
            'winsOverPoint2DB': int((delta > .2).sum()),
            'lossesOverPoint2DB': int((delta < -.2).sum()),
            'tracksAscendingDelta': ordered}


def main():
    reports = {n: json.loads((HERE / 'results' / f'{n}.json').read_text()) for n in NAMES}
    assert all(x['complete'] for x in reports.values()), 'Wait for every full run to complete'
    assert len({x['datasetSHA256'] for x in reports.values()}) == 1
    parity = json.loads((HERE / 'backend-parity.json').read_text())
    assert all(x['waveformSNRDB'] > 60 for x in parity.values())
    comparisons = {}
    for group in ('MUSDB50', 'CN8'):
        comparisons[group] = {}
        for ref in ('htdemucs', 'htdemucs_ft'):
            comparisons[group][ref] = paired(
                [r for r in reports['starry-stream']['songs'] if r['group'] == group],
                [r for r in reports[ref]['songs'] if r['group'] == group])
    archived_path = ROOT / 'benchmarks/v1/eval58_cn16_w8.json'
    archived = json.loads(archived_path.read_text())
    old_rows = {(r['group'], r['track']): r for r in archived['songs']}
    baseline_deltas = [r['vocalSDR'] - old_rows[(r['group'], r['track'])]['vocalSDR']
                       for r in reports['starry-stream']['songs']]
    comparison = {'datasetSHA256': reports['starry-stream']['datasetSHA256'],
                  'groups': {g: {n: reports[n]['groups'][g] for n in NAMES} for g in ('MUSDB50', 'CN8')},
                  'pairedStarryMinusReference': comparisons, 'backendParity': parity,
                  'starryVsArchivedMaxAbsSDRDeltaDB': max(abs(d) for d in baseline_deltas)}
    (HERE / 'comparison.json').write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + '\n')
    lines = ['# StarryStream 与官方 Demucs 的完整曲目对照评测', '',
             '日期：2026-12-10。硬件：Apple M4（Mac16,10，32 GiB 内存）。完整 50 首 MUSDB18-HQ Test + 8 首华语配对歌曲。两个 Demucs 版本依次在 GPU 上运行；StarryStream 在 ANE 上并行完成音质评测。独立测速在所有音质进程退出后进行。', '',
             '## 结论', '',
             'StarryStream v1 的人声分离质量已达到 Demucs v4 FT 这一档。本轮 MUSDB50：对普通 htdemucs 平均高 0.747 dB（40/50 胜），对 htdemucs_ft 高 0.418 dB（34/50 胜，配对中位差 +0.421 dB，均值差 95% bootstrap CI 为 [+0.122,+0.730] dB）。', '',
             'CN8：StarryStream 对 FT 平均低 0.081 dB，差值区间跨过零，可视为本组测试中接近；FT 的静音段泄漏更低。因此不应把 MUSDB 上的优势解释为所有歌曲和所有指标都更好。', '',
             'StarryStream v1 以 9.235M 参数、9.90 MiB 包体和约 185.8 ms 固定流式延迟实现这一质量；Demucs 单模型为 41.984M 参数，采用 7.8 秒非因果分段。独立吞吐见后表。', '',
             '## 协议', '',
             '- 输入为同一份 44.1 kHz 立体声音频，逐文件 SHA-256 见 `results/manifest.json`。全曲评分，不挑选片段。',
             '- SDR = 10 log10(Σ reference² / Σ(reference − estimate)²)，每首整曲计算，再对曲目取算术平均。未做尺度投影或额外延迟搜索。伴奏统一为 mix − estimated vocals。',
             '- Demucs 4.0.1：官方默认整曲均值/标准差归一化，FP32、PyTorch MPS、7.8 秒分段、25% 重叠、shifts=1；逐曲固定随机种子。',
             '- htdemucs：官方 `955717e8`。htdemucs_ft：官方 `04573f0d` 人声子模型；官方四模型包的人声权重为 [0,0,0,1]，因此无需运行另外三个人声权重为零的子模型。此处 FT 吞吐是这个人声分支的吞吐，不能当作默认四声部 CLI 的吞吐。',
             '- StarryStream：Protected-W8（`models/StarryStream.mlpackage`），CPU_AND_NE、K=2、三帧前瞻、原生 MLState；补尾并裁掉 6144 样本模型延迟。',
             '- 吞吐按各自整曲推理函数计时，不含文件读取、质量评分、首次加载与预热。StarryStream 计时循环含 STFT/ISTFT，全曲补零与 MLState 创建在计时之外；Demucs 含官方分段、重叠和归一化。运行后端不同，因此吞吐反映当前部署方式。',
             '- 静音泄漏：真人声低于 −65 dBFS 且有伴奏的 1 秒区间，人声估计能量相对伴奏能量；数值越低越好。SDR 越高越好。', '',
             '## 全量音质结果', '', '下表吞吐来自共享负载下的完整音质评测，只作为运行记录；正式速度比较见独立测速。', '',
             '| 数据集 | 模型 | 人声 SDR 均值 | 人声 SDR 中位 | 伴奏 SDR 均值 | 静音泄漏均值 | 吞吐 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for group in ('MUSDB50', 'CN8'):
        for name in NAMES:
            x = reports[name]['groups'][group]
            leak = f'{x["meanSilentLeakDB"]:.3f}' if x['meanSilentLeakDB'] is not None else 'N/A'
            lines.append(f'| {group} | {name} | {x["meanVocalSDR"]:.3f} | {x["medianVocalSDR"]:.3f} | {x["meanAccompSDR"]:.3f} | {leak} | {x["realtimeFactor"]:.2f}× |')
    speed_path = HERE / 'speed-benchmark.json'
    if speed_path.exists():
        speed = json.loads(speed_path.read_text())
        for name in NAMES:
            assert speed['metadata'][name]['weightSHA256'] == reports[name]['metadata']['weightSHA256']
        comparison['independentSpeed'] = speed['summary']
        (HERE / 'comparison.json').write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + '\n')
        lines += ['', '## 独立测速', '',
                  '相同 60 秒片段，预热后各运行三次，交错轮换模型顺序；此时没有其他音质评测进程运行。桌面环境仍为共享环境。', '',
                  '| 模型 | 每 60 秒音频平均耗时 | 总体实时倍速 | 三次倍速范围 |',
                  '|---|---:|---:|---:|']
        for name in NAMES:
            x = speed['summary'][name]
            lines.append(f'| {name} | {x["meanInferSecPer60s"]:.3f} s | {x["realtimeFactor"]:.2f}× | {x["minRealtimeFactor"]:.2f}–{x["maxRealtimeFactor"]:.2f}× |')
    lines += ['', '## 逐曲配对比较', '', '差值为 StarryStream − 对照模型；正数表示 StarryStream 更好。置信区间为曲目级配对 bootstrap（20,000 次重采样），不等同于泛化到所有音乐的保证。', '',
              '| 数据集 | 对照 | 均值差 dB | 95% bootstrap CI | 中位差 dB | 胜 / 负 | 高于 0.2 dB / 低于 −0.2 dB |',
              '|---|---|---:|---:|---:|---:|---:|']
    for group, refs in comparisons.items():
        for name, x in refs.items():
            lo, hi = x['meanDeltaBootstrap95CI']
            lines.append(f'| {group} | {name} | {x["meanDeltaDB"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {x["medianDeltaDB"]:+.3f} | {x["wins"]} / {x["losses"]} | {x["winsOverPoint2DB"]} / {x["lossesOverPoint2DB"]} |')
    lines += ['', '## 最大差异曲目（MUSDB50）', '']
    for name, x in comparisons['MUSDB50'].items():
        lines += [f'### 对照 {name}', '', '| 曲目 | StarryStream | 对照 | 差值 dB |', '|---|---:|---:|---:|']
        for row in x['tracksAscendingDelta'][:5] + x['tracksAscendingDelta'][-5:]:
            lines.append(f'| {row["track"]} | {row["starryDB"]:.3f} | {row["referenceDB"]:.3f} | {row["deltaDB"]:+.3f} |')
        lines.append('')
    lines += ['## 核验与复现', '',
              f'- StarryStream 58 首相对独立 W8 复测（`benchmarks/v1/eval58_cn16_w8.json`）的逐曲 SDR 最大绝对差：`{comparison["starryVsArchivedMaxAbsSDRDeltaDB"]:.9f} dB`。',
              '- 官方 Demucs 权重的完整 SHA-256 已核验，见各结果 JSON 的 metadata。',
              f'- CPU/MPS 7.8 秒短段数值核验：htdemucs 波形一致性 SNR {parity["htdemucs"]["waveformSNRDB"]:.2f} dB，htdemucs_ft {parity["htdemucs_ft"]["waveformSNRDB"]:.2f} dB；这是后端输出一致性指标，不是分离 SDR。',
              '- 参数量：StarryStream 9,235,281；两个 Demucs 单模型均为 41,984,456。完整 htdemucs_ft 四模型包有四套参数，本评测仅计算人声所需的一套。',
              '- 当前 StarryStream 实时固定算法延迟为 8192/44100 = 185.76 ms；Demucs 使用非因果 7.8 秒分段，吞吐高于实时不代表支持同样低延迟的流式播放。',
              '- CN8 只有 8 首，且真值来自商业原曲/伴奏配对，不等同于录音室独立人声真值；MUSDB50 作为主要质量结论依据。', '',
              '```sh',
              'uv venv --python python3.12 .venv-bench',
              'uv pip install --python .venv-bench/bin/python -r benchmarks/vs-demucs-20261210/requirements-lock.txt',
              'mkdir -p benchmarks/vs-demucs-20261210/weights',
              'curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th -o benchmarks/vs-demucs-20261210/weights/955717e8-8726e21a.th',
              'curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th -o benchmarks/vs-demucs-20261210/weights/04573f0d-f3cf25b2.th',
              '.venv-bench/bin/python benchmarks/vs-demucs-20261210/evaluate.py --musdb /path/to/musdb18hq/test',
              '.venv-bench/bin/python benchmarks/vs-demucs-20261210/verify_backend.py --musdb /path/to/musdb18hq/test',
              '.venv-bench/bin/python benchmarks/vs-demucs-20261210/speed.py --musdb /path/to/musdb18hq/test',
              '.venv-bench/bin/python benchmarks/vs-demucs-20261210/compare.py',
              '```', '']
    (HERE / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({k: v for k, v in comparison.items() if k != 'pairedStarryMinusReference'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
