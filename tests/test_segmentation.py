"""Tests for the SafeLand segmentation adapters."""

from __future__ import annotations

import numpy as np

from anima_hovawart.segmentation import (
    SegFormerSafeLandSegmenter,
    SyntheticSafeLandSegmenter,
    Yolo26HumanPrior,
    build_default_segmenter,
)
from anima_hovawart.types import PAPER_CLASS_ORDER


def test_synthetic_segmenter_emits_probability_map():
    seg = SyntheticSafeLandSegmenter(class_names=list(PAPER_CLASS_ORDER))
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    probs = seg.infer(frame)

    assert probs.shape == (64, 64, len(PAPER_CLASS_ORDER))
    assert probs.dtype == np.float32

    # A region must carry the person prior so the mapper can exercise the
    # conservative update rule during smoke tests.
    person_index = PAPER_CLASS_ORDER.index("Person")
    assert probs[..., person_index].max() == 1.0


def test_segformer_falls_back_without_weights():
    # With no weights on disk the adapter must transparently fall back to the
    # synthetic segmenter so the pipeline can still run end to end.
    seg = SegFormerSafeLandSegmenter(
        class_names=list(PAPER_CLASS_ORDER),
        weights_path=None,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    probs = seg.infer(frame)

    assert not seg.is_loaded
    assert probs.shape == (32, 32, len(PAPER_CLASS_ORDER))
    assert np.isfinite(probs).all()


def test_build_default_segmenter_uses_paper_classes():
    seg = build_default_segmenter()
    assert seg.class_names == list(PAPER_CLASS_ORDER)


def test_yolo26_human_prior_overrides_semantic_cells():
    prior = Yolo26HumanPrior(model_name="yolo26m.pt")
    class_names = list(PAPER_CLASS_ORDER)
    person_index = class_names.index("Person")
    grass_index = class_names.index("Grass")

    probs = np.zeros((16, 16, len(class_names)), dtype=np.float32)
    probs[..., grass_index] = 1.0
    fused = prior.apply_boxes(probs, class_names, boxes_xyxy=[(2, 2, 6, 6)])

    # Cells inside the box must become hard person probability.
    assert fused[3, 3, person_index] == 1.0
    assert fused[3, 3, grass_index] == 0.0
    # Cells outside the box must stay untouched.
    assert fused[10, 10, grass_index] == 1.0
