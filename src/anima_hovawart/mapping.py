"""Bayesian semantic mapping utilities based on the SafeLand paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float32)
    probs = np.clip(probs, 1e-6, None)
    denom = probs.sum(axis=-1, keepdims=True)
    return probs / denom


def register_observation(
    observation: np.ndarray,
    homography: np.ndarray | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Warp class probabilities into the current metric map frame."""
    if homography is None:
        if observation.shape[:2] == target_shape:
            return observation
        resized = [
            cv2.resize(observation[..., idx], target_shape[::-1], interpolation=cv2.INTER_LINEAR)
            for idx in range(observation.shape[-1])
        ]
        return np.stack(resized, axis=-1)

    warped = [
        cv2.warpPerspective(
            observation[..., idx],
            homography,
            target_shape[::-1],
            flags=cv2.INTER_LINEAR,
        )
        for idx in range(observation.shape[-1])
    ]
    return np.stack(warped, axis=-1)


@dataclass
class BayesianSemanticMapper:
    class_names: Sequence[str]
    grid_shape: tuple[int, int]
    alpha: float = 0.1
    person_class: str = "Person"

    def __post_init__(self) -> None:
        num_classes = len(self.class_names)
        self.state = np.full((*self.grid_shape, num_classes), 1.0 / num_classes, dtype=np.float32)
        self.person_index = self.class_names.index(self.person_class) if self.person_class in self.class_names else None

    def update(self, observation: np.ndarray) -> np.ndarray:
        obs = normalize_probabilities(observation)

        if self.person_index is not None:
            person_mask = np.argmax(obs, axis=-1) == self.person_index
            obs[person_mask, self.person_index] = 1.0
            obs[person_mask] = normalize_probabilities(obs[person_mask])

        posterior = normalize_probabilities(obs * self.state)
        refined = self.alpha * self.state + (1.0 - self.alpha) * posterior

        if self.person_index is not None:
            person_observed = np.argmax(obs, axis=-1) == self.person_index
            refined[..., self.person_index] = np.where(
                person_observed,
                np.maximum(refined[..., self.person_index], posterior[..., self.person_index]),
                refined[..., self.person_index],
            )

        self.state = normalize_probabilities(refined)
        return self.state

    def filtered_indices(self) -> np.ndarray:
        return np.argmax(self.state, axis=-1)
