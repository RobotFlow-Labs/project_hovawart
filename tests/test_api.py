"""Tests for the HOVAWART FastAPI serving helpers.

The tests focus on pure helpers that do not require FastAPI to be installed,
so they run in the same lightweight venv as the rest of the suite.  Endpoint
integration tests belong in a separate CI job that provisions uvicorn.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from anima_hovawart.api import _build_state, _decode_frame


def test_decode_frame_accepts_well_formed_buffer():
    arr = np.arange(3 * 4 * 3, dtype=np.uint8).reshape((3, 4, 3))
    encoded = base64.b64encode(arr.tobytes()).decode("ascii")

    out = _decode_frame(encoded, height=3, width=4)
    assert out.shape == (3, 4, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(out, arr)


def test_decode_frame_rejects_wrong_length():
    bogus = base64.b64encode(b"\x00\x01").decode("ascii")
    with pytest.raises(ValueError, match="expected"):
        _decode_frame(bogus, height=3, width=4)


def test_decode_frame_rejects_non_base64():
    with pytest.raises(ValueError, match="valid base64"):
        _decode_frame("not base64!!", height=1, width=1)


def test_build_state_uses_default_config_without_weights(tmp_path, monkeypatch):
    # Clear the weights env var so the service runs in degraded mode.
    monkeypatch.delenv("HOVAWART_WEIGHTS", raising=False)
    state = _build_state("configs/default.toml")
    assert state.weights_loaded is False
    assert state.weights_path is None
    assert state.pipeline is not None
    assert state.config.paper.arxiv_id == "2603.17430"
