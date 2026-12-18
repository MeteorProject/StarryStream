#!/usr/bin/env python3
"""Export StarryStream v1 Core ML packages (MLState & macOS 14 Explicit, FP16 & Protected-W8)."""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from starry_stream.model import (
    count_parameters,
    export_coreml_explicit,
    export_coreml_stateful,
    load_checkpoint,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=ROOT / "models/starry-stream-v1.pt",
        help="Path to the StarryStream v1 PyTorch FP32 checkpoint.",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ROOT / "exported",
        help="Output directory for generated .mlpackage bundles.",
    )
    ap.add_argument(
        "--variant",
        choices=("all", "mlstate", "explicit"),
        default="all",
        help="Which Core ML state mode to export.",
    )
    ap.add_argument(
        "--w8-weight-threshold",
        type=int,
        default=4096,
        help="Protected-W8 element threshold (weights below this threshold stay FP16).",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(args.checkpoint, map_location="cpu")
    params = count_parameters(model)
    print(f"Loaded {args.checkpoint} ({params['inference_total']:,} inference parameters)")

    if args.variant in ("all", "mlstate"):
        fp16_pkg = args.out_dir / "StarryStream-MLState-FP16.mlpackage"
        w8_pkg = args.out_dir / "StarryStream-MLState-W8.mlpackage"
        print(f"Exporting macOS 15+ MLState packages -> {fp16_pkg.name}, {w8_pkg.name}")
        export_coreml_stateful(
            model,
            fp16_pkg,
            w8_pkg=w8_pkg,
            w8_weight_threshold=args.w8_weight_threshold,
        )

    if args.variant in ("all", "explicit"):
        fp16_pkg = args.out_dir / "StarryStream-Explicit-macOS14-FP16.mlpackage"
        w8_pkg = args.out_dir / "StarryStream-Explicit-macOS14-W8.mlpackage"
        print(f"Exporting macOS 14+ Explicit packages -> {fp16_pkg.name}, {w8_pkg.name}")
        export_coreml_explicit(
            model,
            fp16_pkg,
            w8_pkg=w8_pkg,
            w8_weight_threshold=args.w8_weight_threshold,
        )

    print("Done.")


if __name__ == "__main__":
    main()
