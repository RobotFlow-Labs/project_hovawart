"""Dual compute device abstraction for MLX, CUDA, and CPU."""

from __future__ import annotations

import os


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def detect_backend() -> str:
    backend = os.environ.get("ANIMA_BACKEND", "auto").lower()
    if backend != "auto":
        return backend
    if _mlx_available():
        return "mlx"
    if _cuda_available():
        return "cuda"
    return "cpu"


BACKEND = detect_backend()


def get_backend() -> str:
    return BACKEND


def get_device():
    if BACKEND == "mlx":
        return "mlx"
    try:
        import torch
    except ImportError:
        return "cpu"
    if BACKEND == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")
