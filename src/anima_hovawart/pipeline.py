"""Initial SafeLand pipeline scaffold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .behavior import LandingBehaviorController
from .config import HovawartConfig
from .device import get_backend
from .landing import select_landing_candidate
from .mapping import BayesianSemanticMapper, register_observation
from .segmentation import SyntheticSafeLandSegmenter
from .types import PAPER_CLASS_ORDER


@dataclass
class SafeLandStepResult:
    backend: str
    candidate: dict | None
    decision: dict


class SafeLandPipeline:
    """SafeLand core stack adapted to the HOVAWART project."""

    def __init__(self, config: HovawartConfig):
        self.config = config
        self.class_names = list(PAPER_CLASS_ORDER)
        self.segmenter = SyntheticSafeLandSegmenter(self.class_names)
        self.mapper = BayesianSemanticMapper(
            class_names=self.class_names,
            grid_shape=(config.mapping.grid_height, config.mapping.grid_width),
            alpha=config.mapping.bayes_decay_alpha,
            person_class=config.mapping.person_class,
        )
        self.controller = LandingBehaviorController(config.landing)

    def step(
        self,
        frame: np.ndarray,
        altitude_m: float = 25.0,
        homography: np.ndarray | None = None,
        dynamic_obstacle: bool = False,
    ) -> SafeLandStepResult:
        probabilities = self.segmenter.infer(frame)
        probabilities = register_observation(
            observation=probabilities,
            homography=homography,
            target_shape=(self.config.mapping.grid_height, self.config.mapping.grid_width),
        )
        self.mapper.update(probabilities)
        filtered = self.mapper.filtered_indices()
        candidate = select_landing_candidate(
            filtered_indices=filtered,
            class_names=self.class_names,
            safe_classes=self.config.mapping.safe_classes,
            resolution_m_per_cell=self.config.mapping.resolution_m_per_cell,
            safety_radius_m=self.config.landing.safety_radius_m,
        )
        decision = self.controller.step(
            altitude_m=altitude_m,
            candidate=candidate,
            dynamic_obstacle=dynamic_obstacle,
        )
        return SafeLandStepResult(
            backend=get_backend(),
            candidate=candidate.model_dump() if candidate else None,
            decision=decision.model_dump(),
        )
