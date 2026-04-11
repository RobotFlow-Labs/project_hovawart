"""Landing candidate selection via safe-class distance transform.

Implements the SafeLand landing-spot selector from Section III-E:

1. Build a binary mask of safe classes from the filtered semantic map.
2. For each connected component, compute a Euclidean distance transform.
3. Accept the component only if its inscribed radius is at least ``rsafe``.
4. Return the candidate with the largest clearance.

The selector is deliberately strict: any cell observed as ``Person`` is
filtered out of the safe mask via the ``forbidden_indices`` parameter so that
the behavior controller never considers a cell with a lingering human prior.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

from .types import LandingCandidate


def _as_index_set(names: Iterable[str], class_names: Sequence[str]) -> set[int]:
    return {class_names.index(name) for name in names if name in class_names}


def select_landing_candidate(
    filtered_indices: np.ndarray,
    class_names: Sequence[str],
    safe_classes: Sequence[str],
    resolution_m_per_cell: float,
    safety_radius_m: float,
    forbidden_indices: Iterable[int] | None = None,
) -> LandingCandidate | None:
    """Return the best landing candidate or ``None`` if no safe spot exists.

    Args:
        filtered_indices: argmax class map of shape ``(H, W)``.
        class_names: canonical class list used to interpret ``filtered_indices``.
        safe_classes: subset of ``class_names`` considered landable.
        resolution_m_per_cell: metric resolution of the underlying grid map.
        safety_radius_m: minimum clearance around the landing spot in meters.
        forbidden_indices: optional indices (e.g. ``Person``) that must be
            excluded from every safe component, even if an earlier frame
            labeled them as safe.
    """
    if resolution_m_per_cell <= 0:
        raise ValueError("resolution_m_per_cell must be positive")
    if safety_radius_m <= 0:
        raise ValueError("safety_radius_m must be positive")

    safe_class_indices = _as_index_set(safe_classes, class_names)
    if not safe_class_indices:
        return None

    forbidden = set(forbidden_indices or [])
    radius_cells = safety_radius_m / resolution_m_per_cell
    best_candidate: LandingCandidate | None = None

    for class_index in safe_class_indices:
        if class_index in forbidden:
            continue

        class_mask = (filtered_indices == class_index).astype(np.uint8)
        for forbidden_idx in forbidden:
            class_mask[filtered_indices == forbidden_idx] = 0
        if class_mask.sum() == 0:
            continue

        component_count, component_map = cv2.connectedComponents(class_mask, connectivity=8)
        for component_id in range(1, component_count):
            component_mask = (component_map == component_id).astype(np.uint8)
            distance = cv2.distanceTransform(component_mask * 255, cv2.DIST_L2, 5)
            max_distance = float(distance.max())
            if max_distance < radius_cells:
                continue

            center_y, center_x = np.unravel_index(int(distance.argmax()), distance.shape)
            candidate = LandingCandidate(
                class_name=class_names[class_index],
                center_x=int(center_x),
                center_y=int(center_y),
                clearance_m=max_distance * resolution_m_per_cell,
                score=max_distance,
            )
            if best_candidate is None or candidate.score > best_candidate.score:
                best_candidate = candidate

    return best_candidate
