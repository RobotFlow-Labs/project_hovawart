"""HOVAWART runtime readiness check.

Verifies the shape of the deployment environment: config loads, pipeline
constructs, expected assets are visible, and the process has write access
to ``/mnt/artifacts-datai``.  Exits non-zero on any failure so it can be
wired into CI or Kubernetes readiness gates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from anima_hovawart.config import load_config
from anima_hovawart.device import get_backend
from anima_hovawart.pipeline import SafeLandPipeline


def _check_config(path: str) -> tuple[bool, str]:
    try:
        cfg = load_config(path)
    except Exception as exc:  # pragma: no cover - surfaced to caller
        return False, f"config load failed: {exc}"
    return True, f"config ok ({cfg.paper.arxiv_id})"


def _check_pipeline(path: str) -> tuple[bool, str]:
    try:
        cfg = load_config(path)
        pipeline = SafeLandPipeline(cfg)
        frame = np.zeros(
            (cfg.mapping.grid_height, cfg.mapping.grid_width, 3),
            dtype=np.uint8,
        )
        result = pipeline.step(frame=frame, altitude_m=10.0)
    except Exception as exc:
        return False, f"pipeline smoke failed: {exc}"
    return True, f"pipeline smoke ok (decision={result.decision['state']})"


def _check_weights(weights_env_var: str = "HOVAWART_WEIGHTS") -> tuple[bool, str]:
    path = os.environ.get(weights_env_var)
    if not path:
        return False, "HOVAWART_WEIGHTS not set — running in degraded mode"
    p = Path(path)
    if not p.exists():
        return False, f"{p} does not exist"
    return True, f"weights present ({p.stat().st_size / 1e6:.1f} MB)"


def _check_artifacts_dir(base: Path) -> tuple[bool, str]:
    try:
        base.mkdir(parents=True, exist_ok=True)
        probe = base / ".hovawart_write_probe"
        probe.write_text("ok")
        probe.unlink()
    except Exception as exc:
        return False, f"artifacts dir not writable: {exc}"
    return True, f"artifacts writable ({base})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HOVAWART runtime check.")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument(
        "--artifacts-dir",
        default="/mnt/artifacts-datai/checkpoints/project_hovawart",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the report as JSON on stdout (stderr stays human).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any optional check (weights) is missing.",
    )
    args = parser.parse_args(argv)

    checks = {
        "backend": (True, get_backend()),
        "config": _check_config(args.config),
        "pipeline": _check_pipeline(args.config),
        "weights": _check_weights(),
        "artifacts": _check_artifacts_dir(Path(args.artifacts_dir)),
    }

    report = {name: {"ok": ok, "detail": detail} for name, (ok, detail) in checks.items()}

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        for name, entry in report.items():
            status = "OK" if entry["ok"] else "WARN"
            print(f"[{status}] {name}: {entry['detail']}")

    critical = [name for name in ("config", "pipeline", "artifacts") if not report[name]["ok"]]
    if critical:
        print(f"FAIL: {', '.join(critical)}", file=sys.stderr)
        return 1
    if args.strict and not report["weights"]["ok"]:
        print("FAIL (strict): weights unavailable", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI passthrough
    raise SystemExit(main())
