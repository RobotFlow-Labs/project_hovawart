"""ROS2 wrapper for the HOVAWART SafeLand pipeline.

This node subscribes to:

- ``/camera/image_raw`` (sensor_msgs/Image) — nadir RGB frame
- ``/mavros/altitude`` (mavros_msgs/Altitude) — AGL altitude
- ``/hovawart/dynamic_obstacle`` (std_msgs/Bool) — external person veto

and publishes:

- ``/hovawart/landing_candidate`` (std_msgs/String as JSON)
- ``/hovawart/landing_decision``  (std_msgs/String as JSON)

The node is intentionally light: it does not ship its own timer loop or
QoS policies beyond SENSOR_DATA because those are configured from the
launch file (see ``launch/hovawart.launch.py``).

``rclpy`` is imported lazily so unit tests and ``python -m anima_hovawart``
do not require a ROS2 workspace to be sourced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .pipeline import SafeLandPipeline


def _image_msg_to_numpy(msg: Any) -> np.ndarray:
    """Convert a ``sensor_msgs/Image`` to an ``(H, W, 3) uint8`` array.

    We avoid depending on ``cv_bridge`` so the module can be unit-tested
    without a ROS2 install.  ``rgb8`` and ``bgr8`` encodings are both
    handled; ``bgr8`` is transparently flipped to RGB for the segmenter.
    """
    height = int(msg.height)
    width = int(msg.width)
    encoding = getattr(msg, "encoding", "rgb8")
    data = bytes(msg.data)

    expected = height * width * 3
    if len(data) != expected:
        raise ValueError(
            f"image buffer has {len(data)} bytes, expected {expected} "
            f"for {height}x{width}x3"
        )

    frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
    if encoding == "bgr8":
        frame = frame[..., ::-1].copy()
    return frame


def build_node(config_path: str = "configs/default.toml", weights_path: str | None = None) -> Any:
    """Factory that returns a ready-to-spin ``rclpy.node.Node``.

    Importing this function requires ``rclpy`` on the PYTHONPATH; calling
    it does.  Put the import inside the factory so ``anima_hovawart`` stays
    importable in environments without ROS2 (CI, Docker serve image).
    """
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSPresetProfiles
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool, Float32, String

    config = load_config(config_path)
    pipeline = SafeLandPipeline(
        config,
        weights_path=Path(weights_path) if weights_path else None,
    )

    class HovawartNode(Node):
        def __init__(self) -> None:
            super().__init__("hovawart_safeland")
            self.pipeline = pipeline
            self.latest_altitude_m: float = float(config.landing.search_altitude_m)
            self.dynamic_obstacle: bool = False

            sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
            self.sub_image = self.create_subscription(
                Image, "/camera/image_raw", self.on_image, sensor_qos
            )
            self.sub_altitude = self.create_subscription(
                Float32, "/mavros/altitude", self.on_altitude, sensor_qos
            )
            self.sub_obstacle = self.create_subscription(
                Bool, "/hovawart/dynamic_obstacle", self.on_obstacle, 10
            )
            self.pub_candidate = self.create_publisher(
                String, "/hovawart/landing_candidate", 10
            )
            self.pub_decision = self.create_publisher(
                String, "/hovawart/landing_decision", 10
            )
            self.get_logger().info(
                f"HOVAWART SafeLand node started "
                f"(paper={config.paper.title})"
            )

        def on_altitude(self, msg: Float32) -> None:
            self.latest_altitude_m = float(msg.data)

        def on_obstacle(self, msg: Bool) -> None:
            self.dynamic_obstacle = bool(msg.data)

        def on_image(self, msg: Image) -> None:
            try:
                frame = _image_msg_to_numpy(msg)
            except ValueError as exc:
                self.get_logger().warn(f"skipping frame: {exc}")
                return

            result = self.pipeline.step(
                frame=frame,
                altitude_m=self.latest_altitude_m,
                dynamic_obstacle=self.dynamic_obstacle,
            )
            self.pub_candidate.publish(String(data=json.dumps(result.candidate)))
            self.pub_decision.publish(String(data=json.dumps(result.decision)))

    if not rclpy.ok():
        rclpy.init()
    return HovawartNode()


def main() -> None:  # pragma: no cover - requires ROS2 runtime
    import rclpy

    node = build_node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
