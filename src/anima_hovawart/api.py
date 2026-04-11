"""FastAPI serving layer for HOVAWART.

Exposes three endpoints:

- ``GET /health`` — liveness probe, never touches the pipeline.
- ``GET /ready``  — readiness probe that reports whether weights and the
  pipeline are initialised.  Returns 503 when the pipeline cannot serve.
- ``POST /predict`` — single-frame inference.  Accepts base64-encoded RGB
  bytes and returns the landing decision as structured JSON.

This module keeps its FastAPI imports lazy so unit tests that import
``anima_hovawart`` do not require FastAPI at all.  The service binary is
``uvicorn anima_hovawart.api:build_app --factory``.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import HovawartConfig, load_config
from .pipeline import SafeLandPipeline

logger = logging.getLogger("anima_hovawart.api")


@dataclass
class ServiceState:
    config: HovawartConfig
    pipeline: SafeLandPipeline
    weights_path: Path | None
    weights_loaded: bool


def _decode_frame(frame_b64: str, height: int, width: int) -> np.ndarray:
    """Decode a base64 RGB byte buffer into an ``(H, W, 3) uint8`` array."""
    try:
        raw = base64.b64decode(frame_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"frame is not valid base64: {exc}") from exc

    expected = height * width * 3
    if len(raw) != expected:
        raise ValueError(
            f"decoded frame has {len(raw)} bytes, expected {expected} "
            f"for {height}x{width}x3 RGB"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))


def _build_state(config_path: str, weights_env_var: str = "HOVAWART_WEIGHTS") -> ServiceState:
    config = load_config(config_path)
    weights_env = os.environ.get(weights_env_var)
    weights_path = Path(weights_env) if weights_env else None
    weights_loaded = bool(weights_path and weights_path.exists())
    pipeline = SafeLandPipeline(config, weights_path=weights_path)
    return ServiceState(
        config=config,
        pipeline=pipeline,
        weights_path=weights_path,
        weights_loaded=weights_loaded,
    )


def build_app(config_path: str = "configs/default.toml") -> Any:
    """Factory used by ``uvicorn --factory anima_hovawart.api:build_app``."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - only hit when fastapi missing
        raise RuntimeError(
            "FastAPI is not installed. Install the 'serve' extras: "
            "`uv pip install 'anima-hovawart[serve]'`"
        ) from exc

    state = _build_state(config_path)
    app = FastAPI(
        title="HOVAWART SafeLand Service",
        version="0.2.0",
        description="Safe autonomous landing inference for ANIMA Wave-10.",
    )

    class PredictRequest(BaseModel):
        frame_b64: str = Field(..., description="Base64 encoded RGB bytes.")
        height: int
        width: int
        altitude_m: float = 25.0
        dynamic_obstacle: bool = False
        human_boxes_xyxy: list[tuple[int, int, int, int]] | None = None

    class PredictResponse(BaseModel):
        backend: str
        candidate: dict | None
        decision: dict
        person_probability_max: float

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": app.version}

    @app.get("/ready")
    def ready() -> dict:
        if state.pipeline is None:  # pragma: no cover - defensive
            raise HTTPException(status_code=503, detail="pipeline not initialised")
        return {
            "status": "ready" if state.weights_loaded else "degraded",
            "weights_loaded": state.weights_loaded,
            "weights_path": str(state.weights_path) if state.weights_path else None,
            "backend": state.pipeline.segmenter.__class__.__name__,
            "paper": state.config.paper.title,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        try:
            frame = _decode_frame(req.frame_b64, req.height, req.width)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = state.pipeline.step(
                frame=frame,
                altitude_m=req.altitude_m,
                dynamic_obstacle=req.dynamic_obstacle,
                human_boxes_xyxy=req.human_boxes_xyxy,
            )
        except Exception as exc:  # pragma: no cover - surfaced to caller
            logger.exception("pipeline.step failed")
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc

        return PredictResponse(
            backend=result.backend,
            candidate=result.candidate,
            decision=result.decision,
            person_probability_max=result.person_probability_max,
        )

    return app
