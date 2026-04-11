"""End-to-end smoke test for the SafeLand pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from anima_hovawart.config import load_config
from anima_hovawart.pipeline import SafeLandPipeline
from anima_hovawart.segmentation import Yolo26HumanPrior
from anima_hovawart.types import BehaviorState


def _synthetic_frame(config) -> np.ndarray:
    return np.zeros(
        (config.mapping.grid_height, config.mapping.grid_width, 3),
        dtype=np.uint8,
    )


def test_pipeline_runs_end_to_end_and_returns_structured_decision():
    config = load_config("configs/default.toml")
    pipeline = SafeLandPipeline(config)
    frame = _synthetic_frame(config)

    result = pipeline.step(frame=frame, altitude_m=10.0)
    assert result.decision["state"] in {s.value for s in BehaviorState}
    assert 0.0 <= result.person_probability_max <= 1.0
    assert isinstance(result.backend, str)


def test_pipeline_honours_dynamic_obstacle_hold():
    config = load_config("configs/default.toml")
    pipeline = SafeLandPipeline(config)
    frame = _synthetic_frame(config)

    result = pipeline.step(frame=frame, altitude_m=3.0, dynamic_obstacle=True)
    assert result.decision["state"] == BehaviorState.HOLD.value


def test_pipeline_accepts_yolo26_human_boxes():
    config = load_config("configs/default.toml")
    human_prior = Yolo26HumanPrior(model_name="yolo26m.pt")
    pipeline = SafeLandPipeline(config, human_prior=human_prior)
    frame = _synthetic_frame(config)

    box = (4, 4, 32, 32)
    result = pipeline.step(
        frame=frame,
        altitude_m=10.0,
        human_boxes_xyxy=[box],
    )
    # Person probability anywhere in the map must be > 0 because the box
    # forced a hard 1.0 person prior before the Bayesian update.
    assert result.person_probability_max > 0.0


def test_pipeline_rejects_human_boxes_without_prior():
    config = load_config("configs/default.toml")
    pipeline = SafeLandPipeline(config)  # no human_prior wired
    frame = _synthetic_frame(config)
    with pytest.raises(RuntimeError, match="human_prior"):
        pipeline.step(
            frame=frame,
            altitude_m=10.0,
            human_boxes_xyxy=[(0, 0, 4, 4)],
        )


def test_pipeline_reset_clears_map_state():
    config = load_config("configs/default.toml")
    pipeline = SafeLandPipeline(config)
    frame = _synthetic_frame(config)

    pipeline.step(frame=frame, altitude_m=10.0)
    assert pipeline.mapper.warmed_up

    pipeline.reset()
    assert not pipeline.mapper.warmed_up
