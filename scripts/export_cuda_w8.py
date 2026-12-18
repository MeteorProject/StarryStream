#!/usr/bin/env python3
"""Export a CUDA-ready Protected-W8 (W8A16) PyTorch checkpoint for StarryStream v1."""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from starry_stream.model import load_checkpoint
from starry_stream.quant import DEFAULT_WEIGHT_THRESHOLD, save_protected_w8_checkpoint


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=ROOT / "models/starry-stream-v1.pt",
        help="Path to source FP32 StarryStream v1 PyTorch checkpoint.",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "models/starry-stream-v1-w8-cuda.pt",
        help="Output path for the Protected-W8 CUDA checkpoint.",
    )
    ap.add_argument(
        "--w8-weight-threshold",
        type=int,
        default=DEFAULT_WEIGHT_THRESHOLD,
        help="Minimum element count for INT8 quantization (smaller weights remain FP16).",
    )
    ap.add_argument(
        "--compute-dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="Scale / protected-layer compute dtype (default: float16).",
    )
    args = ap.parse_args()

    dtype = torch.float16 if args.compute_dtype == "float16" else torch.bfloat16
    model = load_checkpoint(args.checkpoint, map_location="cpu")
    meta = save_protected_w8_checkpoint(
        model,
        args.out,
        weight_threshold=args.w8_weight_threshold,
        compute_dtype=dtype,
    )
    size_bytes = args.out.stat().st_size
    digest = _sha256(args.out)
    print(f"Exported CUDA Protected-W8 checkpoint -> {args.out}")
    print(f"  Quantized layers : {meta['quantized_layers']} ({meta['quantized_params']:,} / {meta['total_params']:,} params in INT8)")
    print(f"  Protected FP16   : {meta['protected_fp16_params']:,} params")
    print(f"  File size        : {size_bytes:,} bytes ({size_bytes / 1048576:.2f} MiB)")
    print(f"  SHA-256          : {digest}")


if __name__ == "__main__":
    main()
