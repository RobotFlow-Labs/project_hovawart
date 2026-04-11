"""Segmentation adapters for the SafeLand scaffold.

Provides three segmenters that share the same probability-map interface:

1. ``SyntheticSafeLandSegmenter`` — deterministic stub for tests and smoke runs.
2. ``SegFormerSafeLandSegmenter`` — torch-based SegFormer MiT-B3 wrapper that
   matches the published SafeLand backbone.  Weights are optional; if they are
   missing the segmenter falls back to the synthetic path so the pipeline can
   still be exercised end to end.
3. ``Yolo26HumanPrior`` — ANIMA adaptation that injects YOLO26 human boxes as a
   conservative person veto layer on top of any semantic probability map.

Every segmenter returns a ``(H, W, C)`` float32 array of class probabilities
in the canonical ``PAPER_CLASS_ORDER`` order so downstream mapping code does
not need to know which segmenter produced the observation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .types import PAPER_CLASS_ORDER


class SyntheticSafeLandSegmenter:
    """Produces a deterministic semantic prior for local smoke tests."""

    def __init__(
        self,
        class_names: Sequence[str],
        safe_class: str = "Grass",
        person_class: str = "Person",
    ) -> None:
        self.class_names = list(class_names)
        self.safe_index = self.class_names.index(safe_class)
        self.person_index = self.class_names.index(person_class)
        self.background_index = self.class_names.index("Background")

    def infer(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        num_classes = len(self.class_names)
        probabilities = np.zeros((height, width, num_classes), dtype=np.float32)
        probabilities[..., self.background_index] = 0.05
        probabilities[..., self.safe_index] = 0.95

        # Inject a human veto region to exercise the conservative update rule.
        y0 = height // 3
        y1 = y0 + max(1, height // 8)
        x0 = width // 3
        x1 = x0 + max(1, width // 8)
        probabilities[y0:y1, x0:x1, self.person_index] = 1.0
        probabilities[y0:y1, x0:x1, self.safe_index] = 0.0
        return probabilities


class SegFormerSafeLandSegmenter:
    """SegFormer MiT-B3 wrapper matching the published SafeLand backbone.

    The paper (Section III-B) uses SegFormer MiT-B3 with 47.3M parameters and
    reports 70.22 mIoU on the paper's seven-dataset aerial bundle.  This class
    wraps the HuggingFace ``transformers`` implementation because SafeLand
    weights are not public yet.  When weights are missing, it falls back to
    ``SyntheticSafeLandSegmenter`` so the rest of the pipeline stays runnable.

    The adapter is deliberately lazy: torch and transformers are only imported
    when ``load()`` is called, so unit tests that stub segmentation do not pay
    the import cost.
    """

    def __init__(
        self,
        class_names: Sequence[str],
        weights_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.class_names = list(class_names)
        self.weights_path = Path(weights_path) if weights_path else None
        self.device = device
        self._model = None
        self._fallback = SyntheticSafeLandSegmenter(class_names)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if self.weights_path is None or not self.weights_path.exists():
            # No weights available — keep the fallback path active.
            return
        try:
            import torch
            from transformers import SegformerForSemanticSegmentation
        except ImportError:
            # torch/transformers unavailable — stay on fallback.
            return

        model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b3",
            num_labels=len(self.class_names),
            ignore_mismatched_sizes=True,
        )
        state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        model.eval()
        model.to(self.device)
        self._model = model

    def infer(self, frame: np.ndarray) -> np.ndarray:
        self.load()
        if self._model is None:
            return self._fallback.infer(frame)

        import torch
        import torch.nn.functional as F

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {frame.shape}")

        height, width = frame.shape[:2]
        # Normalize to 0..1 float32 and move channels first.
        tensor = torch.from_numpy(frame.astype(np.float32) / 255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self._model(pixel_values=tensor)
            logits = outputs.logits  # (1, C, h, w) at a lower resolution
            upsampled = F.interpolate(
                logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            probabilities = F.softmax(upsampled, dim=1)[0]

        # Move to (H, W, C) float32 on host.
        return probabilities.permute(1, 2, 0).cpu().numpy().astype(np.float32)


class Yolo26HumanPrior:
    """Optional detector fusion path for ANIMA adaptation.

    The SafeLand paper does not use a separate detector — it relies on the
    semantic segmenter alone.  For UAV defense demos we want an independent
    person-veto source, so the ANIMA adaptation allows an optional YOLO26
    human prior to be fused into the probability map before the Bayesian
    update.  This layer must be conservative: any detected person box
    overrides the underlying semantic probabilities with a hard 1.0 person
    probability so the mapper treats those cells as no-go.
    """

    def __init__(self, model_name: str, person_class: str = "Person") -> None:
        self.model_name = model_name
        self.person_class = person_class
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            return
        self._model = YOLO(self.model_name)

    def apply_boxes(
        self,
        semantic_probabilities: np.ndarray,
        class_names: Sequence[str],
        boxes_xyxy: Sequence[tuple[int, int, int, int]],
    ) -> np.ndarray:
        if self.person_class not in class_names:
            return semantic_probabilities

        person_index = class_names.index(self.person_class)
        fused = semantic_probabilities.copy()
        h, w = fused.shape[:2]
        for x0, y0, x1, y1 in boxes_xyxy:
            # Clamp to valid frame bounds to survive noisy detector outputs.
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(w, int(x1)), min(h, int(y1))
            if x1 <= x0 or y1 <= y0:
                continue
            fused[y0:y1, x0:x1, :] = 0.0
            fused[y0:y1, x0:x1, person_index] = 1.0
        return fused


def build_default_segmenter(
    weights_path: str | Path | None = None,
    device: str = "cpu",
) -> SegFormerSafeLandSegmenter:
    """Factory that returns a SegFormer adapter using the paper's class order."""
    return SegFormerSafeLandSegmenter(
        class_names=list(PAPER_CLASS_ORDER),
        weights_path=weights_path,
        device=device,
    )
