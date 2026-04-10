import numpy as np

from anima_hovawart.landing import select_landing_candidate


def test_select_landing_candidate_returns_center():
    class_names = ["Grass", "Person", "Background"]
    filtered = np.zeros((16, 16), dtype=np.int32)
    filtered[:, :] = 2
    filtered[2:14, 2:14] = 0
    candidate = select_landing_candidate(
        filtered_indices=filtered,
        class_names=class_names,
        safe_classes=["Grass"],
        resolution_m_per_cell=0.5,
        safety_radius_m=1.0,
    )
    assert candidate is not None
    assert candidate.class_name == "Grass"
