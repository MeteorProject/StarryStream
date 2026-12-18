#!/usr/bin/env python3
"""Verify the evaluated Demucs vocal outputs agree between CPU and MPS."""
import argparse
import math
import pathlib
from evaluate import (HERE, REPO, FILENAMES, SIGNATURES, np, sf, sha256,
                      torch, write_json)
from demucs.pretrained import get_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--musdb', type=pathlib.Path, required=True, help='Path to MUSDB18-HQ test directory')
    ap.add_argument('--weights', type=pathlib.Path, default=HERE / 'weights')
    args = ap.parse_args()
    torch.set_num_threads(4)
    source = args.musdb / 'AM Contra - Heart Peripheral/mixture.wav'
    results = {}
    weights = args.weights
    for name in ('htdemucs', 'htdemucs_ft'):
        path = weights / FILENAMES[name]
        assert sha256(path).startswith(path.stem.split('-')[1])
        net = get_model(SIGNATURES[name], repo=weights).eval()
        frames = int(float(net.segment) * net.samplerate)
        audio, sr = sf.read(source, start=25 * 44100, frames=frames,
                            dtype='float32', always_2d=True)
        assert sr == net.samplerate
        x = torch.from_numpy(audio.T.copy())
        mono = x.mean(0)
        normalized = ((x - mono.mean()) / mono.std())[None]
        vi = net.sources.index('vocals')
        with torch.inference_mode():
            torch.manual_seed(20261210)
            cpu = net(normalized)[0, vi].numpy().copy()
            net.to('mps')
            torch.manual_seed(20261210)
            mps = net(normalized.to('mps'))[0, vi].cpu().numpy()
        error = mps.astype(np.float64) - cpu.astype(np.float64)
        snr = 10 * math.log10(float(np.square(cpu.astype(np.float64)).sum()) /
                              max(float(np.square(error).sum()), 1e-30))
        results[name] = {'durationSec': frames / sr,
                         'maxAbsDifference': float(np.max(np.abs(error))),
                         'waveformSNRDB': snr}
        print(name, results[name], flush=True)
        assert snr > 60, 'Investigate backend disagreement before comparing quality'
        del net, cpu, mps, normalized
        torch.mps.empty_cache()
    write_json(HERE / 'backend-parity.json', results)


if __name__ == '__main__':
    main()
