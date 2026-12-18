#!/usr/bin/env python3
"""Reproducible full-track vocal comparison using the existing Eval58 metric.

Official Demucs FP32/MPS: default normalization, shifts=1, overlap=.25.
Only the nonzero vocal member of htdemucs_ft is needed (official bag YAML).
StarryStream: bundled Protected-W8, CPU_AND_NE, K=2, lookahead=3.
No audio is clipped, rescaled after inference, or saved to disk.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

# Official Demucs checkpoints serialize a model class; checksums are verified
# before the trusted official files are passed to its legacy loader.
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import coremltools as ct
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from eval_metrics import (CN8_TRACKS, score_track,
                          separate_song_coreml_streaming)

SIGNATURES = {'htdemucs': '955717e8', 'htdemucs_ft': '04573f0d'}
FILENAMES = {'htdemucs': '955717e8-8726e21a.th',
             'htdemucs_ft': '04573f0d-f3cf25b2.th'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    tmp = path.with_suffix('.part.json')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def summarize(rows):
    def avg(key):
        xs = [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]
        return float(np.mean(xs)) if xs else None
    total = sum(r['durationSec'] for r in rows)
    inference = sum(r['inferSec'] for r in rows)
    return {'count': len(rows), 'audioSec': total, 'inferSec': inference,
            'realtimeFactor': total / inference if inference else None,
            'meanVocalSDR': avg('vocalSDR'),
            'medianVocalSDR': float(np.median([r['vocalSDR'] for r in rows])) if rows else None,
            'meanAccompSDR': avg('accompSDR'),
            'meanSilentLeakDB': avg('silentLeakDB'),
            'medianLowestSliderDB': float(np.median([r['lowestSliderDB'] for r in rows])) if rows else None,
            'meanAccompDamageDB': avg('accompDamageDB')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', nargs='+', default=['htdemucs', 'htdemucs_ft', 'starry-stream'],
                    choices=['htdemucs', 'htdemucs_ft', 'starry-stream'])
    ap.add_argument('--musdb', type=Path, required=True, help='Path to MUSDB18-HQ test directory')
    ap.add_argument('--cn', type=Path, default=None, help='Optional path to CN8 paired test directory')
    ap.add_argument('--weights', type=Path, default=HERE / 'weights')
    ap.add_argument('--package', type=Path, default=REPO / 'models/StarryStream.mlpackage')
    ap.add_argument('--out', type=Path, default=HERE / 'results')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261210)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    tracks = [('MUSDB50', p.name, p) for p in sorted(args.musdb.iterdir())
              if p.is_dir() and (p / 'mixture.wav').exists()]
    if args.cn is not None and args.cn.exists():
        tracks += [('CN8', p.name, p) for p in sorted(args.cn.iterdir())
                   if p.name in CN8_TRACKS and (p / 'mixture.wav').exists()]
    if args.limit:
        tracks = tracks[:args.limit]
    else:
        assert sum(g == 'MUSDB50' for g, _, _ in tracks) == 50
        if args.cn is not None and args.cn.exists():
            assert sum(g == 'CN8' for g, _, _ in tracks) == 8
    manifest = []
    for group, name, directory in tracks:
        mi, vo = sf.info(directory / 'mixture.wav'), sf.info(directory / 'vocals.wav')
        assert mi.samplerate == vo.samplerate == 44100
        assert mi.channels == vo.channels == 2
        assert mi.frames == vo.frames
        manifest.append({'group': group, 'track': name, 'frames': mi.frames,
                         'mixtureSHA256': sha256(directory / 'mixture.wav'),
                         'vocalsSHA256': sha256(directory / 'vocals.wav')})
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    environment = {'platform': platform.platform(), 'python': sys.version,
                   'processor': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip(),
                   'mpsAvailable': torch.backends.mps.is_available(),
                   'threads': args.threads,
                   'packages': {n: importlib.metadata.version(n) for n in ('torch', 'torchaudio', 'demucs', 'coremltools', 'numpy', 'scipy', 'soundfile')}}
    write_json(args.out / 'manifest.json', {'sha256': manifest_hash, 'tracks': manifest,
                                          'environment': environment,
                                          'scorerSHA256': sha256(HERE / 'eval_metrics.py'),
                                          'stftSHA256': sha256(REPO / 'starry_stream/blocks.py')})
    print(json.dumps(environment, ensure_ascii=False), flush=True)

    for model_name in args.models:
        path = args.out / f'{model_name}.json'
        previous = json.loads(path.read_text()) if path.exists() else None
        if previous:
            assert previous['datasetSHA256'] == manifest_hash
            assert previous['seed'] == args.seed
        done = {(r['group'], r['track']): r for r in previous['songs']} if previous else {}
        if len(done) == len(tracks):
            print(f'{model_name}: all {len(done)} tracks already complete', flush=True)
            continue
        t_load = time.perf_counter()
        if model_name == 'starry-stream':
            network = ct.models.MLModel(str(args.package), compute_units=ct.ComputeUnit.CPU_AND_NE)
            metadata = {'package': str(args.package), 'computeUnits': 'cpuAndNeuralEngine',
                        'weightSHA256': sha256(args.package / 'Data/com.apple.CoreML/weights/weight.bin'),
                        'chunkFrames': 2, 'lookaheadFrames': 3, 'parameters': 9235281}
            # Warm-up is excluded from steady-state throughput, as for Demucs.
            x = np.zeros((1, 4, 2049, 2), np.float32)
            state = network.make_state()
            for _ in range(15):
                network.predict({'stft': x}, state=state)
        else:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            weight = args.weights / FILENAMES[model_name]
            digest = sha256(weight)
            assert digest.startswith(weight.stem.split('-')[1]), 'Official weight checksum mismatch'
            assert torch.backends.mps.is_available(), 'Run outside sandbox for MPS access'
            network = get_model(SIGNATURES[model_name], repo=args.weights).eval().to('mps')
            metadata = {'signature': SIGNATURES[model_name], 'weightSHA256': digest,
                        'device': 'mps', 'precision': 'float32', 'shifts': 1, 'overlap': .25,
                        'segmentSec': float(network.segment),
                        'parameters': sum(p.numel() for p in network.parameters()),
                        'ftVocalMemberOnly': model_name == 'htdemucs_ft'}
            with torch.inference_mode():
                apply_model(network, torch.zeros(1, 2, 44100 * 8), device='mps',
                            shifts=0, split=True, overlap=.25)
            torch.mps.synchronize()
        print(f'Loaded {model_name} in {time.perf_counter() - t_load:.2f}s: {metadata}', flush=True)

        for idx, (group, name, directory) in enumerate(tracks, 1):
            if (group, name) in done:
                continue
            print(f'START {model_name} [{idx}/{len(tracks)}] {group} {name}', flush=True)
            mix, _ = sf.read(directory / 'mixture.wav', dtype='float32', always_2d=True)
            voc, _ = sf.read(directory / 'vocals.wav', dtype='float32', always_2d=True)
            mix, voc = mix.T.copy(), voc.T.copy()
            seed = args.seed + int(hashlib.sha256(f'{group}/{name}'.encode()).hexdigest()[:8], 16)
            random.seed(seed)
            torch.manual_seed(seed)
            if model_name == 'starry-stream':
                est, seconds = separate_song_coreml_streaming(network, mix, K=2, lookahead=3)
            else:
                started = time.perf_counter()
                x = torch.from_numpy(mix)
                mono = x.mean(0)
                mean, std = mono.mean(), mono.std()
                assert std.item() > 0
                with torch.inference_mode():
                    y = apply_model(network, ((x - mean) / std)[None], device='mps',
                                    shifts=1, split=True, overlap=.25, progress=False)[0]
                    est = (y[network.sources.index('vocals')] * std + mean).cpu().numpy().astype(np.float64)
                torch.mps.synchronize()
                seconds = time.perf_counter() - started
                del y, x, mono
            assert est.shape == voc.shape and np.isfinite(est).all()
            record = {'group': group, 'track': name, 'durationSec': mix.shape[-1] / 44100,
                      'inferSec': seconds, 'seed': seed, **score_track(mix, voc, est)}
            done[(group, name)] = record
            rows = [done[(g, n)] for g, n, _ in tracks if (g, n) in done]
            report = {'model': model_name, 'seed': args.seed, 'datasetSHA256': manifest_hash,
                      'metadata': metadata, 'environment': environment,
                      'complete': len(rows) == len(tracks),
                      'groups': {g: summarize([r for r in rows if r['group'] == g]) for g in ('MUSDB50', 'CN8')},
                      'songs': rows}
            write_json(path, report)
            print(f'DONE {model_name} [{idx}/{len(tracks)}] vocal={record["vocalSDR"]:.4f} dB '
                  f'accomp={record["accompSDR"]:.4f} dB speed={record["durationSec"] / seconds:.2f}x '
                  f'infer={seconds:.2f}s', flush=True)
            del mix, voc, est
        del network
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    print('ALL REQUESTED EVALUATIONS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
