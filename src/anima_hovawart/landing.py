"""Landing candidate selection via safe-class distance transform."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .types import LandingCandidate


def select_landing_candidate(
    filtered_indices: np.ndarray,
    class_names: Sequence[str],
    safe_classes: Sequence[str],
    resolution_m_per_cell: float,
    safety_radius_m: float,
) -> LandingCandidate | None:
    safe_class_indices = {class_names.index(name) for name in safe_classes if name in class_names}
    if not safe_class_indices:
        return None

    best_candidate: LandingCandidate | None = None
    radius_cells = safety_radius_m / resolution_m_per_cell

    for class_index in safe_class_indices:
        class_mask = (filtered_indices == class_index).astype(np.uint8)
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
