#!/usr/bin/env python3
"""Blind Eval58 (+ CN16) + VocalResidual (lambda, rho) evaluation for StarryStream Core ML models.

Evaluates a Core ML MLState .mlpackage chunk-by-chunk (K=2 frames = 2048 samples = 46.44 ms) on Apple Silicon
ANE (`.cpuAndNeuralEngine`), measuring:
  - MUSDB50 (50 tracks) mean/median Vocal SDR, Accomp SDR, 1s Silent-Frame Leak (dB), real-time speed
  - CN8 (8 Chinese paired tracks) + CN16 (16 tracks) Vocal/Accomp SDR & Silent Leak
  - Calibrated vocal residual parameters (lambda, rho) and lowest-slider (g=0.05) residual level.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import coremltools as ct
import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft as scipy_stft

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from starry_stream.blocks import HOP, NFFT, SR, StreamingSTFTProcessor

MUSDB_TEST_DIR = pathlib.Path("data/musdb18hq/test")
CN_TEST_DIR = pathlib.Path("data/cn-karaoke-pairs-test")
CN8_TRACKS = {
    "XMASwu(吴骜) - 我想一个人呆一呆",
    "h3R3 - 忘不掉的你",
    "呆呆破 - 恶作剧",
    "汪川 - 找",
    "葱香科学家（王悠然） - 舍得",
    "赵栖兑 - 夏天的风",
    "郑润泽 - 如果呢",
    "颜人中 - 嗜好",
}
def separate_song_coreml_streaming(
    ml: ct.models.MLModel,
    mix: np.ndarray,
    K: int = 2,
    lookahead: int = 2,
    tta_lr_flip: bool = False,
) -> tuple[np.ndarray, float]:
    """Run stateful chunk-by-chunk Core ML MLState inference over a full stereo song [2, N]."""
    total_delay_samples = (NFFT - HOP) + lookahead * HOP

    def run_once(wav: np.ndarray) -> tuple[np.ndarray, float]:
        n = wav.shape[1]
        chunk_samples = K * HOP
        need = n + total_delay_samples
        pad_rem = (chunk_samples - (need % chunk_samples)) % chunk_samples
        mix_ext = np.pad(wav, ((0, 0), (0, total_delay_samples + pad_rem)), mode="constant").astype(np.float32)

        proc = StreamingSTFTProcessor(device="cpu")
        state = ml.make_state()
        out_chunks = []

        t0 = time.perf_counter()
        for pos in range(0, mix_ext.shape[1], chunk_samples):
            wav_ch = torch.from_numpy(mix_ext[:, pos : pos + chunk_samples][None, :, :])
            stft_in = proc.analysis(wav_ch).numpy().astype(np.float32)
            res = ml.predict({"stft": stft_in}, state=state)
            voc_stft = torch.from_numpy(res["vocals_stft"].astype(np.float32))
            voc_wav = proc.synthesis(voc_stft)[0].numpy()
            out_chunks.append(voc_wav)
        infer_sec = time.perf_counter() - t0

        full_delayed = np.concatenate(out_chunks, axis=-1)
        est = full_delayed[:, total_delay_samples : total_delay_samples + n].astype(np.float64)
        return est, infer_sec

    est, infer_sec = run_once(mix)
    if tta_lr_flip:
        est_flip, infer_sec2 = run_once(mix[::-1].copy())
        est = 0.5 * (est + est_flip[::-1])
        infer_sec += infer_sec2
    return est, infer_sec


def score_track(mix: np.ndarray, voc: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """Compute Vocal SDR, Accomp SDR, 1s Silent Leak dB, and vocal residual (lambda, rho)
    via 1s STFT per-bin complex least-squares projection."""
    v64 = voc.astype(np.float64)
    a64 = mix.astype(np.float64) - v64
    e64 = est.astype(np.float64)
    err = v64 - e64  # e = est_a - a = (mix - est_v) - (mix - v) = v - est_v

    v_pow = max(float((v64 ** 2).sum()), 1e-30)
    a_pow = max(float((a64 ** 2).sum()), 1e-30)
    err_pow = max(float((err ** 2).sum()), 1e-30)
    voc_sdr = 10.0 * math.log10(v_pow / err_pow)
    acc_sdr = 10.0 * math.log10(a_pow / err_pow)

    # 1s frame energies (active >= -45 dBFS, silent < -65 dBFS & < -70 dBFS)
    n = v64.shape[1]
    nf = n // SR
    sil_leak_db = float("nan")
    sil_leak70_db = float("nan")
    active = np.ones(max(1, nf), dtype=bool)
    if nf > 0:
        vm = (v64[:, : nf * SR] ** 2).reshape(2, nf, SR).sum(axis=(0, 2))
        am = (a64[:, : nf * SR] ** 2).reshape(2, nf, SR).sum(axis=(0, 2))
        em_est = (e64[:, : nf * SR] ** 2).reshape(2, nf, SR).sum(axis=(0, 2))
        em_err = (err[:, : nf * SR] ** 2).reshape(2, nf, SR).sum(axis=(0, 2))
        vdb = 10.0 * np.log10(vm / (2 * SR) + 1e-20)
        active = vdb >= -45.0
        sil65 = (vdb < -65.0) & (am > 1e-4 * np.mean(am))
        if sil65.any():
            sil_leak_db = 10.0 * math.log10(max(float(em_est[sil65].sum()), 1e-30) / max(float(am[sil65].sum()), 1e-30))
        sil70 = vdb < -70.0
        if sil70.any() and float(am[sil70].sum()) > 0:
            sil_leak70_db = 10.0 * math.log10(max(float(em_err[sil70].sum()), 1e-30) / max(float(am[sil70].sum()), 1e-30))

    # Exact canonical §2.1 per-bin complex least-squares projection over ~1s (43-frame) STFT blocks
    nfft, hop, blk = 4096, 1024, 43
    tot_vv = 0.0
    tot_lam_num = 0.0
    tot_rho_num = 0.0
    tot_aa = 0.0
    tot_dmg = 0.0
    tot_art = 0.0
    if active.any():
        for c in range(2):
            S = [
                scipy_stft(x[c], SR, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)[2]
                for x in (v64, a64, err)
            ]
            nb = S[0].shape[1] // blk
            if nb == 0:
                continue
            V, A, E = (s[:, : nb * blk].reshape(s.shape[0], nb, blk) for s in S)
            keep = np.array([active[min(len(active) - 1, (b * blk * hop + blk * hop // 2) // SR)] for b in range(nb)])
            if not keep.any():
                continue
            V, A, E = V[:, keep], A[:, keep], E[:, keep]
            vv = (np.abs(V) ** 2).sum(-1)
            aa = (np.abs(A) ** 2).sum(-1)
            va = (np.conj(V) * A).sum(-1)
            ve = (np.conj(V) * E).sum(-1)
            ae = (np.conj(A) * E).sum(-1)
            det = vv * aa - np.abs(va) ** 2
            det = np.where(det > 1e-12 * (vv * aa + 1e-30), det, np.inf)
            alpha = (aa * ve - va * ae) / det
            beta = (vv * ae - np.conj(va) * ve) / det
            R = E - alpha[..., None] * V - beta[..., None] * A
            tot_vv += float(vv.sum())
            tot_lam_num += float(((np.abs(alpha) ** 2) * vv).sum())
            tot_rho_num += float((np.real(alpha) * vv).sum())
            tot_aa += float(aa.sum())
            tot_dmg += float(((np.abs(beta) ** 2) * aa).sum())
            tot_art += float((np.abs(R) ** 2).sum())

    lam = tot_lam_num / max(tot_vv, 1e-30)
    rho = tot_rho_num / max(tot_vv, 1e-30)
    g_min = 0.05
    lowest_pow = g_min * g_min + 2.0 * rho * g_min * (1.0 - g_min) + lam * (1.0 - g_min) ** 2
    lowest_db = 10.0 * math.log10(max(lowest_pow, 1e-12))
    dmg_db = 10.0 * math.log10(max(tot_dmg, 1e-30) / max(tot_aa, 1e-30))
    art_db = 10.0 * math.log10(max(tot_art, 1e-30) / max(tot_vv + tot_aa, 1e-30))

    return {
        "vocalSDR": voc_sdr,
        "accompSDR": acc_sdr,
        "silentLeakDB": sil_leak_db,
        "silentChange70DB": sil_leak70_db,
        "lambda": lam,
        "lambdaDB": 10.0 * math.log10(max(lam, 1e-12)),
        "rho": rho,
        "lowestSliderDB": lowest_db,
        "accompDamageDB": dmg_db,
        "unexplainedArtDB": art_db,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate StarryStream-SCNet Tier B Core ML model on Eval58 (MUSDB50 + CN8).")
    parser.add_argument("mlpackage", type=pathlib.Path, help="Path to StarryStream-SCNet-TierB-MLState-*.mlpackage")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON path")
    parser.add_argument("--compute-units", choices=["ane", "gpu", "cpu"], default="ane")
    parser.add_argument("--include-cn16", action="store_true", help="Also score remaining 8 CN16 tracks")
    parser.add_argument("--lookahead", type=int, default=3, help="Lookahead frames (default: 3 for StarryStream v1)")
    parser.add_argument("--tta-lr-flip", action="store_true", help="2-pass L/R channel-flip TTA for offline evaluation")
    args = parser.parse_args()

    cu_map = {"ane": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY}
    t0 = time.perf_counter()
    ml = ct.models.MLModel(str(args.mlpackage), compute_units=cu_map[args.compute_units])
    compile_sec = time.perf_counter() - t0
    print(f"[eval58] Loaded {args.mlpackage.name} ({args.compute_units}) in {compile_sec:.2f}s", flush=True)

    tracks = []
    for d in sorted(MUSDB_TEST_DIR.iterdir()):
        if d.is_dir() and (d / "mixture.wav").exists() and (d / "vocals.wav").exists():
            tracks.append(("MUSDB50", d.name, d))
    for d in sorted(CN_TEST_DIR.iterdir()):
        if d.is_dir() and (d / "mixture.wav").exists() and (d / "vocals.wav").exists():
            grp = "CN8" if d.name in CN8_TRACKS else "CN16_EXTRA"
            if grp == "CN8" or args.include_cn16:
                tracks.append((grp, d.name, d))

    songs = []
    for idx, (grp, name, d) in enumerate(tracks, 1):
        mix, sr_m = sf.read(d / "mixture.wav", dtype="float32", always_2d=True)
        voc, sr_v = sf.read(d / "vocals.wav", dtype="float32", always_2d=True)
        assert sr_m == SR and sr_v == SR, f"Unexpected SR in {name}: {sr_m}, {sr_v}"
        n = min(len(mix), len(voc))
        mix_t = mix[:n, :2].T
        voc_t = voc[:n, :2].T
        est, infer_sec = separate_song_coreml_streaming(
            ml, mix_t, K=2, lookahead=args.lookahead, tta_lr_flip=args.tta_lr_flip
        )
        m = score_track(mix_t, voc_t, est)
        dur = n / SR
        rec = {"group": grp, "track": name, "durationSec": dur, "inferSec": infer_sec, **m}
        songs.append(rec)
        print(
            f"[{idx:2d}/{len(tracks)}] {grp:7s} | {name[:36]:36s} | voc={m['vocalSDR']:6.2f} dB | "
            f"acc={m['accompSDR']:6.2f} dB | leak={m['silentLeakDB']:6.1f} dB | {dur/infer_sec:4.1f}x RT",
            flush=True,
        )

    def summarize(xs: list[dict]) -> dict:
        leaks = [s["silentLeakDB"] for s in xs if not math.isnan(s["silentLeakDB"])]
        leaks70 = [s["silentChange70DB"] for s in xs if not math.isnan(s["silentChange70DB"])]
        tot_dur = sum(s["durationSec"] for s in xs)
        tot_inf = sum(s["inferSec"] for s in xs)
        return {
            "count": len(xs),
            "meanVocalSDR": float(np.mean([s["vocalSDR"] for s in xs])),
            "medianVocalSDR": float(np.median([s["vocalSDR"] for s in xs])),
            "meanAccompSDR": float(np.mean([s["accompSDR"] for s in xs])),
            "meanSilentLeakDB": float(np.mean(leaks)) if leaks else float("nan"),
            "meanSilentChange70DB": float(np.mean(leaks70)) if leaks70 else float("nan"),
            "medianLambdaDB": float(np.median([s["lambdaDB"] for s in xs])),
            "medianRho": float(np.median([s["rho"] for s in xs])),
            "medianLowestSliderDB": float(np.median([s["lowestSliderDB"] for s in xs])),
            "medianAccompDamageDB": float(np.median([s["accompDamageDB"] for s in xs])),
            "realtimeFactor": tot_dur / max(tot_inf, 1e-6),
        }

    s_musdb = summarize([s for s in songs if s["group"] == "MUSDB50"])
    s_cn8 = summarize([s for s in songs if s["group"] == "CN8"])
    groups_dict = {"MUSDB50": s_musdb, "CN8": s_cn8}
    cn16_rows = [s for s in songs if s["group"] in ("CN8", "CN16_EXTRA")]
    if len(cn16_rows) > len([s for s in songs if s["group"] == "CN8"]):
        groups_dict["CN16"] = summarize(cn16_rows)
    cal_lam_db = 0.5 * (s_musdb["medianLambdaDB"] + s_cn8["medianLambdaDB"])
    cal_rho = 0.5 * (s_musdb["medianRho"] + s_cn8["medianRho"])
    cal_lowest_db = 0.5 * (s_musdb["medianLowestSliderDB"] + s_cn8["medianLowestSliderDB"])

    summary = {
        "model": args.mlpackage.name,
        "computeUnits": args.compute_units,
        "lookahead": args.lookahead,
        "ttaLrFlip": args.tta_lr_flip,
        "compileSec": compile_sec,
        "musdbMeanVocalSDR": s_musdb["meanVocalSDR"],
        "musdbMedianVocalSDR": s_musdb["medianVocalSDR"],
        "musdbMeanAccompSDR": s_musdb["meanAccompSDR"],
        "musdbMeanSilentLeakDB": s_musdb["meanSilentLeakDB"],
        "cn8MeanVocalSDR": s_cn8["meanVocalSDR"],
        "cn8MedianVocalSDR": s_cn8["medianVocalSDR"],
        "cn8MeanAccompSDR": s_cn8["meanAccompSDR"],
        "cn8MeanSilentLeakDB": s_cn8["meanSilentLeakDB"],
        "calibratedResidualDecibels": cal_lam_db,
        "calibratedResidualCorrelation": cal_rho,
        "calibratedLowestSliderDB": cal_lowest_db,
        "groups": groups_dict,
        "songs": songs,
    }
    print("\n=== EVAL58 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "songs"}, indent=2, ensure_ascii=False), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"[eval58] Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
