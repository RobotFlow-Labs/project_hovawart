"""Segmentation adapters for the SafeLand scaffold."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class SyntheticSafeLandSegmenter:
    """Produces a deterministic semantic prior for local smoke tests."""

    def __init__(self, class_names: Sequence[str], safe_class: str = "Grass", person_class: str = "Person"):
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


class Yolo26HumanPrior:
    """Optional detector fusion path for ANIMA adaptation."""

    def __init__(self, model_name: str, person_class: str = "Person"):
        self.model_name = model_name
        self.person_class = person_class
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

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
        for x0, y0, x1, y1 in boxes_xyxy:
            fused[y0:y1, x0:x1, :] = 0.0
            fused[y0:y1, x0:x1, person_index] = 1.0
        return fused
