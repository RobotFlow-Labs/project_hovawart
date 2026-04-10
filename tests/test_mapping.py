import numpy as np

from anima_hovawart.mapping import BayesianSemanticMapper


def test_person_probability_is_conservative():
    mapper = BayesianSemanticMapper(
        class_names=["Grass", "Person", "Background"],
        grid_shape=(4, 4),
        alpha=0.1,
        person_class="Person",
    )
    observation = np.zeros((4, 4, 3), dtype=np.float32)
    observation[..., 0] = 0.9
    observation[..., 2] = 0.1
    observation[1:3, 1:3, :] = 0.0
    observation[1:3, 1:3, 1] = 1.0
    updated = mapper.update(observation)
    assert np.all(updated[1:3, 1:3, 1] >= updated[1:3, 1:3, 0])
