#!/usr/bin/env python3
"""Independent, interleaved, warm 60-second throughput measurements.

Run only after both full-quality evaluation processes have exited.
"""
import argparse
import hashlib
import json
import pathlib
import random
import time

from evaluate import (HERE, REPO, FILENAMES, SIGNATURES, ct, np, sf, sha256,
                      torch, separate_song_coreml_streaming, write_json)
from demucs.pretrained import get_model
from demucs.apply import apply_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--musdb', type=pathlib.Path, required=True, help='Path to MUSDB18-HQ test directory')
    ap.add_argument('--weights', type=pathlib.Path, default=HERE / 'weights')
    ap.add_argument('--package', type=pathlib.Path, default=REPO / 'models/StarryStream.mlpackage')
    args = ap.parse_args()
    for name in ('starry-stream', 'htdemucs', 'htdemucs_ft'):
        report = json.loads((HERE / 'results' / f'{name}.json').read_text())
        assert report['complete'], 'Finish full quality runs first'
    torch.set_num_threads(4)
    clip_path = args.musdb / 'AM Contra - Heart Peripheral/mixture.wav'
    audio, sr = sf.read(clip_path, start=25 * 44100, frames=60 * 44100,
                        dtype='float32', always_2d=True)
    assert sr == 44100 and audio.shape == (60 * 44100, 2)
    mix = audio.T.copy()
    nets = {}
    weights = args.weights
    metadata = {}
    for name in ('htdemucs', 'htdemucs_ft'):
        path = weights / FILENAMES[name]
        digest = sha256(path)
        assert digest.startswith(path.stem.split('-')[1])
        nets[name] = get_model(SIGNATURES[name], repo=weights).eval().to('mps')
        metadata[name] = {'weightSHA256': digest, 'device': 'mps', 'precision': 'float32',
                          'shifts': 1, 'overlap': .25, 'vocalMemberOnly': name == 'htdemucs_ft'}
    package = args.package
    nets['starry-stream'] = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
    metadata['starry-stream'] = {'weightSHA256': sha256(package / 'Data/com.apple.CoreML/weights/weight.bin'),
                                'computeUnits': 'cpuAndNeuralEngine', 'chunkFrames': 2, 'lookaheadFrames': 3}

    def run(name, wav, seed):
        random.seed(seed)
        torch.manual_seed(seed)
        net = nets[name]
        if name == 'starry-stream':
            output, seconds = separate_song_coreml_streaming(net, wav, K=2, lookahead=3)
        else:
            started = time.perf_counter()
            x = torch.from_numpy(wav)
            mono = x.mean(0)
            mean, std = mono.mean(), mono.std()
            with torch.inference_mode():
                y = apply_model(net, ((x - mean) / std)[None], device='mps', shifts=1,
                                split=True, overlap=.25, progress=False)[0]
                output = (y[net.sources.index('vocals')] * std + mean).cpu().numpy()
            torch.mps.synchronize()
            seconds = time.perf_counter() - started
        assert np.isfinite(output).all() and output.shape == wav.shape
        return seconds

    for name in nets:
        run(name, mix[:, :8 * 44100], 20261210)
    measurements = []
    orders = [('starry-stream', 'htdemucs', 'htdemucs_ft'),
              ('htdemucs_ft', 'starry-stream', 'htdemucs'),
              ('htdemucs', 'htdemucs_ft', 'starry-stream')]
    for round_idx, order in enumerate(orders):
        for name in order:
            seconds = run(name, mix, 20261210 + round_idx)
            row = {'model': name, 'round': round_idx + 1, 'audioSec': 60.0,
                   'inferSec': seconds, 'realtimeFactor': 60.0 / seconds}
            measurements.append(row)
            print(json.dumps(row), flush=True)
    summary = {}
    for name in nets:
        rows = [r for r in measurements if r['model'] == name]
        times = [r['inferSec'] for r in rows]
        summary[name] = {'repeats': len(rows), 'audioSec': 180.0,
                         'meanInferSecPer60s': float(np.mean(times)),
                         'medianInferSecPer60s': float(np.median(times)),
                         'realtimeFactor': 180.0 / sum(times),
                         'minRealtimeFactor': min(r['realtimeFactor'] for r in rows),
                         'maxRealtimeFactor': max(r['realtimeFactor'] for r in rows)}
    write_json(HERE / 'speed-benchmark.json', {
        'protocol': '60s same clip, 3 warm repeats, rotated order, no concurrent evaluation process',
        'clip': {'track': clip_path.parent.name, 'startSec': 25, 'durationSec': 60,
                 'sourceSHA256': sha256(clip_path),
                 'pcmFloat32SHA256': hashlib.sha256(audio.tobytes()).hexdigest()},
        'metadata': metadata, 'measurements': measurements, 'summary': summary})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
