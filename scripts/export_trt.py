"""Export the SafeLand SegFormer backbone to ONNX / TensorRT.

The paper runs the segmenter at 12 FPS via a TensorRT FP16 engine
(Section III-B).  This script is the HOVAWART version of that export path.
It currently supports two steps:

1. ``--stage onnx`` — load ``SegFormerSafeLandSegmenter`` and dump an ONNX
   graph via ``torch.onnx.export``.  Falls back with a clear error when
   weights are missing.
2. ``--stage trt`` — shell out to ``trtexec`` to build an FP16 engine.

The script is deliberately defensive: it never trains, never touches GPU
memory unless torch finds a CUDA device, and prints every planned action
before executing so it can be driven from CI.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from anima_hovawart.config import load_config
from anima_hovawart.segmentation import SegFormerSafeLandSegmenter
from anima_hovawart.types import PAPER_CLASS_ORDER


def _export_onnx(weights: Path, out_path: Path, image_size: int) -> int:
    try:
        import torch
    except ImportError:
        print("[export_trt] torch not installed — install with cu128 wheels.", file=sys.stderr)
        return 1

    if not weights.exists():
        print(f"[export_trt] BLOCKED: {weights} does not exist", file=sys.stderr)
        return 2

    seg = SegFormerSafeLandSegmenter(
        class_names=list(PAPER_CLASS_ORDER),
        weights_path=weights,
        device="cpu",
    )
    seg.load()
    if not seg.is_loaded:
        print("[export_trt] BLOCKED: SegFormer failed to load weights", file=sys.stderr)
        return 3

    dummy = torch.zeros(1, 3, image_size, image_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[export_trt] exporting ONNX -> {out_path}")
    torch.onnx.export(
        seg._model,
        {"pixel_values": dummy},
        out_path.as_posix(),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"[export_trt] ONNX size: {out_path.stat().st_size / 1e6:.2f} MB")
    return 0


def _export_trt(onnx_path: Path, engine_path: Path, fp16: bool) -> int:
    if not onnx_path.exists():
        print(f"[export_trt] BLOCKED: {onnx_path} does not exist", file=sys.stderr)
        return 2

    trtexec = shutil.which("trtexec")
    if trtexec is None:
        print(
            "[export_trt] BLOCKED: trtexec not found on PATH. "
            "Install TensorRT or run inside the CUDA training container.",
            file=sys.stderr,
        )
        return 4

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        trtexec,
        f"--onnx={onnx_path.as_posix()}",
        f"--saveEngine={engine_path.as_posix()}",
        "--workspace=4096",
    ]
    if fp16:
        cmd.append("--fp16")
    print(f"[export_trt] running: {' '.join(cmd)}")
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export SafeLand backbone.")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument(
        "--weights",
        default="/mnt/forge-data/models/safeland/segformer_mit_b3_fp32.pth",
    )
    parser.add_argument(
        "--stage",
        choices=("onnx", "trt", "all"),
        default="all",
    )
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--onnx-out",
        default="/mnt/artifacts-datai/exports/project_hovawart/safeland_mit_b3.onnx",
    )
    parser.add_argument(
        "--engine-out",
        default="/mnt/artifacts-datai/exports/project_hovawart/safeland_mit_b3_fp16.engine",
    )
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args(argv)

    # Loading the config here gives us an early failure when paths are broken.
    load_config(args.config)

    rc = 0
    if args.stage in ("onnx", "all"):
        rc = _export_onnx(Path(args.weights), Path(args.onnx_out), args.image_size)
        if rc != 0 and args.stage == "all":
            print("[export_trt] ONNX stage failed — skipping TensorRT", file=sys.stderr)
            return rc
    if args.stage in ("trt", "all"):
        rc = _export_trt(Path(args.onnx_out), Path(args.engine_out), fp16=not args.no_fp16)
    return rc


if __name__ == "__main__":  # pragma: no cover - CLI passthrough
    raise SystemExit(main())
