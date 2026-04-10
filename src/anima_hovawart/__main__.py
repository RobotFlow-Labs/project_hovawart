"""Entry point for a synthetic SafeLand smoke run."""

from __future__ import annotations

import json

import numpy as np

from .config import load_config
from .pipeline import SafeLandPipeline


def main() -> None:
    config = load_config()
    pipeline = SafeLandPipeline(config)
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    result = pipeline.step(frame=frame, altitude_m=25.0, dynamic_obstacle=False)
    print(json.dumps({"backend": result.backend, "candidate": result.candidate, "decision": result.decision}, indent=2))


if __name__ == "__main__":
    main()
