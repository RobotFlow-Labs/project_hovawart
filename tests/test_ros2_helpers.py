"""Tests for ROS2 helpers that do not require rclpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from anima_hovawart.ros2_node import _image_msg_to_numpy


@dataclass
class _FakeImage:
    height: int
    width: int
    encoding: str
    data: bytes


def test_rgb8_round_trip():
    arr = np.arange(4 * 3 * 3, dtype=np.uint8).reshape((4, 3, 3))
    msg = _FakeImage(height=4, width=3, encoding="rgb8", data=arr.tobytes())
    out = _image_msg_to_numpy(msg)
    assert out.shape == (4, 3, 3)
    assert np.array_equal(out, arr)


def test_bgr8_gets_flipped_to_rgb():
    arr = np.zeros((2, 2, 3), dtype=np.uint8)
    # Fill the red channel in BGR ordering (last byte per pixel).
    arr[..., 2] = 200
    msg = _FakeImage(height=2, width=2, encoding="bgr8", data=arr.tobytes())
    out = _image_msg_to_numpy(msg)
    # After the flip, the red channel should be in RGB index 0.
    assert (out[..., 0] == 200).all()
    assert (out[..., 2] == 0).all()


def test_shape_mismatch_raises():
    msg = _FakeImage(height=4, width=4, encoding="rgb8", data=b"\x00" * 10)
    with pytest.raises(ValueError, match="expected"):
        _image_msg_to_numpy(msg)
