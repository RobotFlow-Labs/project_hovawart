"""Bayesian semantic mapping utilities based on the SafeLand paper.

Implements the equation flow from Section III-C / III-D of SafeLand:

- ``register_observation`` — warp per-pixel class probabilities into the
  metric ground frame via an optional homography (Eq. 1-3).
- ``BayesianSemanticMapper.update`` — Bayesian posterior with temporal decay
  ``alpha = 0.1`` (Eq. 4-6) and a conservative person-safe bias (Section III-D
  and the zero-false-negative rule from Section IV).
- ``filtered_indices`` — argmax readout used to feed the distance-transform
  landing selector in ``landing.py``.

The module stays pure-numpy so it runs unchanged on both MLX and CUDA hosts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


_EPS = 1e-6


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Clip to positive and renormalize along the class axis."""
    probs = np.asarray(probabilities, dtype=np.float32)
    probs = np.clip(probs, _EPS, None)
    denom = probs.sum(axis=-1, keepdims=True)
    return probs / denom


def register_observation(
    observation: np.ndarray,
    homography: np.ndarray | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Warp class probabilities into the current metric map frame.

    Args:
        observation: ``(H, W, C)`` probability map from the segmenter.
        homography: optional 3x3 perspective transform.  ``None`` means the
            observation is assumed to already be axis-aligned with the map.
        target_shape: ``(map_height, map_width)``.
    """
    if observation.ndim != 3:
        raise ValueError(f"observation must be HxWxC, got shape {observation.shape}")

    if homography is None:
        if observation.shape[:2] == target_shape:
            return observation
        resized = [
            cv2.resize(
                observation[..., idx],
                target_shape[::-1],
                interpolation=cv2.INTER_LINEAR,
            )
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
    """Temporally smoothed Bayesian semantic map.

    The published SafeLand update blends the current posterior with the prior
    using a fixed decay ``alpha``.  We add an explicit person-safe override:
    once any cell is observed as ``Person``, that cell's person probability
    never decreases, so the landing selector cannot pick a previously
    person-flagged cell even if later frames miss the detection.
    """

    class_names: Sequence[str]
    grid_shape: tuple[int, int]
    alpha: float = 0.1
    person_class: str = "Person"
    _warmed_up: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        num_classes = len(self.class_names)
        if num_classes == 0:
            raise ValueError("class_names must not be empty")
        self.state = np.full(
            (*self.grid_shape, num_classes),
            1.0 / num_classes,
            dtype=np.float32,
        )
        self.person_index = (
            self.class_names.index(self.person_class)
            if self.person_class in self.class_names
            else None
        )

    def reset(self) -> None:
        """Re-initialize the map to a uniform prior."""
        self.state.fill(1.0 / len(self.class_names))
        self._warmed_up = False

    def update(self, observation: np.ndarray) -> np.ndarray:
        """Fuse a new observation into the running semantic map."""
        if observation.shape != self.state.shape:
            raise ValueError(
                f"observation shape {observation.shape} does not match "
                f"map state {self.state.shape}"
            )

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
                np.maximum(
                    refined[..., self.person_index],
                    posterior[..., self.person_index],
                ),
                refined[..., self.person_index],
            )

        self.state = normalize_probabilities(refined)
        self._warmed_up = True
        return self.state

    def filtered_indices(self) -> np.ndarray:
        return np.argmax(self.state, axis=-1)

    def person_probability(self) -> np.ndarray:
        """Return a ``(H, W)`` map of the current person probability."""
        if self.person_index is None:
            return np.zeros(self.grid_shape, dtype=np.float32)
        return self.state[..., self.person_index]

    @property
    def warmed_up(self) -> bool:
        """True after the mapper has ingested at least one observation."""
        return self._warmed_up
