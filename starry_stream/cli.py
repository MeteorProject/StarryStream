#!/usr/bin/env python3
"""Command-line and Python inference helpers for StarryStream vocal separation.

Supports both PyTorch (.pt, full-sequence or chunked streaming on CPU/CUDA/MPS)
and Core ML (.mlpackage, macOS 15+ MLState or macOS 14+ explicit state on Apple Silicon ANE).
"""
from __future__ import annotations

import argparse
import pathlib
import time
from typing import Literal

import numpy as np
import soundfile as sf
import torch

from starry_stream.blocks import HOP, NFFT, SR, StreamingSTFTProcessor
from starry_stream.model import STATE_NAMES, StarryStreamSCNet, load_checkpoint

DEFAULT_MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "models"


def _ensure_stereo_44k1(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert [N] or [N, C] audio into contiguous float32 [2, N] at 44.1 kHz."""
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        raise ValueError(f"Expected mono or stereo audio, got {audio.shape[1]} channels")

    wav = audio.T.astype(np.float32, copy=True)  # [2, N]
    if sample_rate != SR:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(SR, sample_rate)
        wav = resample_poly(wav, SR // g, sample_rate // g, axis=-1).astype(np.float32)
    return wav


@torch.no_grad()
def separate_pytorch_streaming(
    model: StarryStreamSCNet,
    mix: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    compile_step: bool = False,
    unroll_gru: bool | None = None,
) -> tuple[np.ndarray, float]:
    """Run exact chunk-by-chunk (K=2) causal streaming separation with PyTorch.

    Supports both FP32 checkpoints and CUDA Protected-W8 (`W8A16`) checkpoints.
    Set `compile_step=True` on CUDA to fuse INT8->FP16 dequantization and enable CUDA Graphs.

    Args:
        model: Loaded `StarryStreamSCNet` in eval mode.
        mix: Stereo float32 array `[2, N]` at 44.1 kHz.
        device: Target PyTorch device (`cpu`, `cuda`, `mps`).
        compile_step: Enable `torch.compile(mode="reduce-overhead")` on the streaming step (CUDA).
        unroll_gru: Override GRU execution mode (defaults to `True` when `compile_step=True`, else `False`).
    Returns:
        `(vocals, infer_sec)` where `vocals` is `[2, N]` float32 aligned to `mix` (0-sample lag).
    """
    from starry_stream.quant import _cast_remaining_float_tensors, is_protected_w8

    dev = torch.device(device)
    model = model.to(dev).eval()
    w8 = is_protected_w8(model)
    if w8 and dev.type == "cuda":
        compute_dtype = getattr(model, "_w8_compute_dtype", torch.float16)
    else:
        compute_dtype = torch.float32
        if w8:
            _cast_remaining_float_tensors(model, torch.float32)

    use_unroll = (compile_step or (w8 and dev.type == "cuda")) if unroll_gru is None else unroll_gru
    K = model.cfg.chunk_frames
    lookahead = model.cfg.lookahead_frames
    model_delay = (NFFT - HOP) + lookahead * HOP  # 6144 samples for L_la=3
    chunk_samples = K * HOP  # 2048 samples

    n = mix.shape[1]
    need = n + model_delay
    pad_rem = (chunk_samples - (need % chunk_samples)) % chunk_samples
    mix_ext = np.pad(mix, ((0, 0), (0, model_delay + pad_rem)), mode="constant").astype(np.float32)

    proc = StreamingSTFTProcessor(device=str(dev))
    st = model.init_streaming_state(batch_size=1, device=dev, dtype=compute_dtype)

    def _step(
        stft_in: torch.Tensor,
        s_in_delay: torch.Tensor,
        s_s1: torch.Tensor,
        s_s2: torch.Tensor,
        s_s3: torch.Tensor,
        s_bn_conv: torch.Tensor,
        s_bn_gru: torch.Tensor,
        s_la_k: torch.Tensor,
        s_la_v: torch.Tensor,
        s_la_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return model.forward_streaming_step(
            stft_in,
            s_in_delay,
            s_s1,
            s_s2,
            s_s3,
            s_bn_conv,
            s_bn_gru,
            s_la_k,
            s_la_v,
            s_la_valid,
            unroll_gru=use_unroll,
        )

    out_chunks: list[np.ndarray] = []

    if compile_step and dev.type == "cuda":
        compiled_step = torch.compile(_step, mode="default")
        static_in = torch.zeros(1, 4, 2049, K, device=dev, dtype=compute_dtype)
        static_states = [st[name].clone() for name in STATE_NAMES]

        # Warmup compilation on a side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                out = compiled_step(static_in, *static_states)
                for dst, src in zip(static_states, out[2:]):
                    dst.copy_(src)
        torch.cuda.current_stream(dev).wait_stream(s)

        # Reset states to zero and capture single-launch CUDA Graph
        for dst in static_states:
            dst.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = compiled_step(static_in, *static_states)
            for dst, src in zip(static_states, static_out[2:]):
                dst.copy_(src)
        static_voc = static_out[0]
        # Zero states after capture side-effects so stream starts from exact zeros
        for dst in static_states:
            dst.zero_()
        torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for pos in range(0, mix_ext.shape[1], chunk_samples):
            wav_ch = torch.from_numpy(mix_ext[:, pos : pos + chunk_samples][None, :, :]).to(dev)
            static_in.copy_(proc.analysis(wav_ch).to(compute_dtype))
            graph.replay()
            voc_wav = proc.synthesis(static_voc.float())[0].cpu().numpy()
            out_chunks.append(voc_wav)
        torch.cuda.synchronize(dev)
        infer_sec = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        for pos in range(0, mix_ext.shape[1], chunk_samples):
            wav_ch = torch.from_numpy(mix_ext[:, pos : pos + chunk_samples][None, :, :]).to(dev)
            stft_in = proc.analysis(wav_ch).to(compute_dtype)
            out = _step(
                stft_in,
                st["in_delay"],
                st["s1"],
                st["s2"],
                st["s3"],
                st["bn_conv"],
                st["bn_gru"],
                st["la_k"],
                st["la_v"],
                st["la_valid"],
            )
            voc_stft = out[0].float()
            for idx, name in enumerate(STATE_NAMES):
                st[name] = out[idx + 2]
            voc_wav = proc.synthesis(voc_stft)[0].cpu().numpy()
            out_chunks.append(voc_wav)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        infer_sec = time.perf_counter() - t0

    full_delayed = np.concatenate(out_chunks, axis=-1)
    vocals = full_delayed[:, model_delay : model_delay + n].astype(np.float32)
    return vocals, infer_sec


def separate_coreml_streaming(
    package_path: str | pathlib.Path,
    mix: np.ndarray,
    *,
    compute_units: Literal["cpuAndNeuralEngine", "all", "cpuOnly", "cpuAndGPU"] = "cpuAndNeuralEngine",
    chunk_frames: int = 2,
    lookahead_frames: int = 3,
) -> tuple[np.ndarray, float]:
    """Run stateful chunk-by-chunk Core ML streaming inference (.mlpackage on macOS).

    Automatically detects macOS 15+ native `MLState` vs macOS 14+ explicit-state packages.
    """
    import coremltools as ct

    cu_map = {
        "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE,
        "all": ct.ComputeUnit.ALL,
        "cpuOnly": ct.ComputeUnit.CPU_ONLY,
        "cpuAndGPU": ct.ComputeUnit.CPU_AND_GPU,
    }
    ml = ct.models.MLModel(str(package_path), compute_units=cu_map[compute_units])
    spec = ml.get_spec()
    uses_mlstate = len(spec.description.state) > 0

    model_delay = (NFFT - HOP) + lookahead_frames * HOP  # 6144 samples
    chunk_samples = chunk_frames * HOP  # 2048 samples
    n = mix.shape[1]
    need = n + model_delay
    pad_rem = (chunk_samples - (need % chunk_samples)) % chunk_samples
    mix_ext = np.pad(mix, ((0, 0), (0, model_delay + pad_rem)), mode="constant").astype(np.float32)

    proc = StreamingSTFTProcessor(device="cpu")
    out_chunks: list[np.ndarray] = []

    if uses_mlstate:
        state = ml.make_state()
        t0 = time.perf_counter()
        for pos in range(0, mix_ext.shape[1], chunk_samples):
            wav_ch = torch.from_numpy(mix_ext[:, pos : pos + chunk_samples][None, :, :])
            stft_in = proc.analysis(wav_ch).numpy().astype(np.float32)
            res = ml.predict({"stft": stft_in}, state=state)
            voc_stft = torch.from_numpy(res["vocals_stft"].astype(np.float32))
            out_chunks.append(proc.synthesis(voc_stft)[0].numpy())
        infer_sec = time.perf_counter() - t0
    else:
        explicit_state: dict[str, np.ndarray] = {}
        for inp in spec.description.input:
            if inp.name.startswith("state_"):
                shape = tuple(inp.type.multiArrayType.shape)
                explicit_state[inp.name] = np.zeros(shape, dtype=np.float16)
        t0 = time.perf_counter()
        for pos in range(0, mix_ext.shape[1], chunk_samples):
            wav_ch = torch.from_numpy(mix_ext[:, pos : pos + chunk_samples][None, :, :])
            stft_in = proc.analysis(wav_ch).numpy().astype(np.float32)
            feed = {"stft": stft_in, **explicit_state}
            res = ml.predict(feed)
            for name in STATE_NAMES:
                explicit_state[f"state_{name}"] = res[f"out_{name}"].astype(np.float16)
            voc_stft = torch.from_numpy(res["vocals_stft"].astype(np.float32))
            out_chunks.append(proc.synthesis(voc_stft)[0].numpy())
        infer_sec = time.perf_counter() - t0

    full_delayed = np.concatenate(out_chunks, axis=-1)
    vocals = full_delayed[:, model_delay : model_delay + n].astype(np.float32)
    return vocals, infer_sec


def main() -> None:
    ap = argparse.ArgumentParser(description="Separate vocals and accompaniment with StarryStream.")
    ap.add_argument("input", type=pathlib.Path, help="Input audio file (WAV/FLAC/AIFF/OGG).")
    ap.add_argument("-o", "--output-dir", type=pathlib.Path, default=pathlib.Path("."), help="Directory for vocals.wav and accompaniment.wav.")
    ap.add_argument(
        "--model",
        type=pathlib.Path,
        default=None,
        help="Path to .mlpackage (Core ML) or .pt (PyTorch checkpoint). Defaults to models/StarryStream.mlpackage on macOS or models/starry-stream-v1.pt.",
    )
    ap.add_argument("--device", default="cpu", help="PyTorch device (cpu, cuda, mps) when using a .pt checkpoint.")
    ap.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(mode='reduce-overhead') CUDA Graphs when running on CUDA.",
    )
    ap.add_argument(
        "--compute-units",
        default="cpuAndNeuralEngine",
        choices=("cpuAndNeuralEngine", "all", "cpuOnly", "cpuAndGPU"),
        help="Core ML compute units when using a .mlpackage.",
    )
    args = ap.parse_args()

    model_path = args.model
    if model_path is None:
        coreml_default = DEFAULT_MODEL_DIR / "StarryStream.mlpackage"
        pt_default = DEFAULT_MODEL_DIR / "starry-stream-v1.pt"
        model_path = coreml_default if coreml_default.exists() else pt_default

    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    mix = _ensure_stereo_44k1(audio, sr)
    duration_sec = mix.shape[1] / SR

    if model_path.suffix == ".mlpackage":
        vocals, infer_sec = separate_coreml_streaming(model_path, mix, compute_units=args.compute_units)
    else:
        model = load_checkpoint(model_path, map_location=args.device)
        vocals, infer_sec = separate_pytorch_streaming(model, mix, device=args.device, compile_step=args.compile)

    accompaniment = mix - vocals
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    voc_path = args.output_dir / f"{stem}_vocals.wav"
    acc_path = args.output_dir / f"{stem}_accompaniment.wav"
    sf.write(voc_path, vocals.T, SR, subtype="FLOAT")
    sf.write(acc_path, accompaniment.T, SR, subtype="FLOAT")

    rtf = duration_sec / max(infer_sec, 1e-9)
    print(f"Separated {duration_sec:.2f}s in {infer_sec:.2f}s ({rtf:.2f}x real-time)")
    print(f"  vocals:        {voc_path}")
    print(f"  accompaniment: {acc_path}")


if __name__ == "__main__":
    main()
