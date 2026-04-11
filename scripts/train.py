"""Training entry point for HOVAWART.

This file is intentionally a *scaffold*.  GPUs on the ANIMA server are
currently reserved for the NIGHTHAWK mega-dataset build, so this script does
not launch training — it only validates the environment, prints the resolved
config, and tells the caller exactly what is missing.

Once weights and data are unblocked, replace the ``_train_stub`` body with the
real SegFormer finetune loop.  The CLI surface is already aligned with the
paper's published recipe (optimizer, LR, epochs) so downstream ANIMA tooling
does not need to change.

Usage::

    python scripts/train.py --config configs/default.toml --dry-run
    python scripts/train.py --config configs/default.toml --gpu 0 --epochs 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from anima_hovawart.config import load_config
from anima_hovawart.device import get_backend


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HOVAWART training stub.")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--weights", default=None, help="Initial weights path.")
    parser.add_argument(
        "--output-dir",
        default="/mnt/artifacts-datai/checkpoints/project_hovawart",
        help="Where checkpoints will be written when training is unblocked.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate environment and exit without launching training.",
    )
    return parser


def _train_stub(args: argparse.Namespace) -> int:
    print(
        "[HOVAWART] Training is currently BLOCKED:\n"
        "  1. GPUs are reserved for NIGHTHAWK mega-dataset generation\n"
        "  2. SafeLand segmentation weights are not yet public\n"
        "  3. Full paper dataset bundle is not yet staged\n"
        "This script will be switched to a real SegFormer MiT-B3 finetune loop\n"
        "once those gates clear. See PRD-04 / PRD-07 and NEXT_STEPS.md.",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = load_config(args.config)

    epochs = args.epochs or config.training.epochs
    batch_size = args.batch_size or (
        config.compute.batch_size_cuda if get_backend() == "cuda" else config.compute.batch_size_mlx
    )

    resolved = {
        "backend": get_backend(),
        "gpu": args.gpu,
        "epochs": epochs,
        "lr": config.training.lr,
        "optimizer": config.training.optimizer,
        "batch_size": batch_size,
        "weights": args.weights,
        "output_dir": args.output_dir,
        "dry_run": args.dry_run,
    }
    json.dump(resolved, sys.stdout, indent=2)
    sys.stdout.write("\n")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        return 0
    return _train_stub(args)


if __name__ == "__main__":  # pragma: no cover - CLI passthrough
    raise SystemExit(main())
