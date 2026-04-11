"""CLI entry point for a synthetic SafeLand smoke run.

Usage::

    python -m anima_hovawart
    python -m anima_hovawart --backend cuda --altitude 12.0
    python -m anima_hovawart --weights /mnt/forge-data/models/safeland/segformer_mit_b3_fp32.pth

The CLI is deliberately small: it exists so CI, Docker health checks and
developer smoke tests can exercise the whole pipeline without any real
segmentation weights or dataset.  Production entry points are the FastAPI
service (``api.py``) and the ROS2 node (``ros2_node.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .config import load_config
from .device import get_backend
from .pipeline import SafeLandPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anima_hovawart",
        description="SafeLand SafeLand synthetic smoke runner (HOVAWART).",
    )
    parser.add_argument(
        "--config",
        default="configs/default.toml",
        help="Path to the TOML configuration file.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "mlx", "cuda", "cpu"),
        default=None,
        help="Override the compute backend. Sets ANIMA_BACKEND.",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=25.0,
        help="Altitude in meters for the synthetic frame.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional SafeLand segmentation weights path.",
    )
    parser.add_argument(
        "--dynamic-obstacle",
        action="store_true",
        help="Force a dynamic-obstacle HOLD for policy inspection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.backend is not None:
        os.environ["ANIMA_BACKEND"] = args.backend

    config = load_config(args.config)
    pipeline = SafeLandPipeline(config, weights_path=args.weights)
    frame = np.zeros((config.mapping.grid_height, config.mapping.grid_width, 3), dtype=np.uint8)
    result = pipeline.step(
        frame=frame,
        altitude_m=args.altitude,
        dynamic_obstacle=args.dynamic_obstacle,
    )
    payload = {
        "backend": result.backend,
        "resolved_backend": get_backend(),
        "candidate": result.candidate,
        "decision": result.decision,
        "person_probability_max": result.person_probability_max,
    }
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI passthrough
    raise SystemExit(main())
