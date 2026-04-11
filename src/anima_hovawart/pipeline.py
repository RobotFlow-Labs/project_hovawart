"""End-to-end SafeLand pipeline for HOVAWART.

Composes the segmenter, registration warp, Bayesian mapper, landing-spot
selector and behavior controller into a single ``step()`` entry point that the
ROS2 node, FastAPI service and CLI smoke runner all share.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .behavior import LandingBehaviorController
from .config import HovawartConfig
from .device import get_backend
from .landing import select_landing_candidate
from .mapping import BayesianSemanticMapper, register_observation
from .segmentation import (
    SegFormerSafeLandSegmenter,
    SyntheticSafeLandSegmenter,
    Yolo26HumanPrior,
)
from .types import PAPER_CLASS_ORDER, LandingCandidate


class Segmenter(Protocol):
    def infer(self, frame: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...


@dataclass
class SafeLandStepResult:
    """Structured output of one ``SafeLandPipeline.step()`` call."""

    backend: str
    candidate: dict | None
    decision: dict
    person_probability_max: float


class SafeLandPipeline:
    """SafeLand core stack adapted to the HOVAWART project."""

    def __init__(
        self,
        config: HovawartConfig,
        segmenter: Segmenter | None = None,
        human_prior: Yolo26HumanPrior | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.class_names = list(PAPER_CLASS_ORDER)

        # Segmenter selection: caller-provided > SegFormer (with fallback) >
        # synthetic.  The SegFormer wrapper already falls back internally when
        # weights are missing, so in practice we land on synthetic only if the
        # caller wires it explicitly.
        if segmenter is not None:
            self.segmenter = segmenter
        elif weights_path is not None:
            self.segmenter = SegFormerSafeLandSegmenter(
                class_names=self.class_names,
                weights_path=weights_path,
            )
        else:
            self.segmenter = SyntheticSafeLandSegmenter(class_names=self.class_names)

        self.human_prior = human_prior
        self.mapper = BayesianSemanticMapper(
            class_names=self.class_names,
            grid_shape=(config.mapping.grid_height, config.mapping.grid_width),
            alpha=config.mapping.bayes_decay_alpha,
            person_class=config.mapping.person_class,
        )
        self.controller = LandingBehaviorController(config.landing)
        self.person_index = self.class_names.index(config.mapping.person_class)

    def reset(self) -> None:
        self.mapper.reset()

    def step(
        self,
        frame: np.ndarray,
        altitude_m: float = 25.0,
        homography: np.ndarray | None = None,
        dynamic_obstacle: bool = False,
        human_boxes_xyxy: list[tuple[int, int, int, int]] | None = None,
    ) -> SafeLandStepResult:
        probabilities = self.segmenter.infer(frame)

        # Optional YOLO26 human-prior veto before registration.  We refuse to
        # silently drop human boxes: the whole point of the veto path is the
        # zero-false-negative safety rule, so a missing prior is an error.
        if human_boxes_xyxy:
            if self.human_prior is None:
                raise RuntimeError(
                    "human_boxes_xyxy provided but pipeline has no human_prior; "
                    "construct SafeLandPipeline(config, human_prior=Yolo26HumanPrior(...))"
                )
            probabilities = self.human_prior.apply_boxes(
                semantic_probabilities=probabilities,
                class_names=self.class_names,
                boxes_xyxy=human_boxes_xyxy,
            )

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
            forbidden_indices=[self.person_index],
        )
        decision = self.controller.step(
            altitude_m=altitude_m,
            candidate=candidate,
            dynamic_obstacle=dynamic_obstacle,
        )
        return SafeLandStepResult(
            backend=get_backend(),
            candidate=_candidate_to_dict(candidate),
            decision=decision.model_dump(),
            person_probability_max=float(self.mapper.person_probability().max()),
        )


def _candidate_to_dict(candidate: LandingCandidate | None) -> dict | None:
    if candidate is None:
        return None
    return candidate.model_dump()
