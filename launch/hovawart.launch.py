"""ROS2 launch file for the HOVAWART SafeLand node.

Usage::

    ros2 launch anima_hovawart hovawart.launch.py \
        config_path:=/app/configs/default.toml \
        weights_path:=/opt/weights/segformer_mit_b3_fp32.pth \
        backend:=cuda
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    config_arg = DeclareLaunchArgument(
        "config_path",
        default_value="/app/configs/default.toml",
        description="Path to HOVAWART TOML config.",
    )
    weights_arg = DeclareLaunchArgument(
        "weights_path",
        default_value="",
        description="Optional SafeLand segmentation weights path.",
    )
    backend_arg = DeclareLaunchArgument(
        "backend",
        default_value="auto",
        description="ANIMA compute backend override (auto|mlx|cuda|cpu).",
    )

    set_backend = SetEnvironmentVariable(
        name="ANIMA_BACKEND",
        value=LaunchConfiguration("backend"),
    )
    set_weights = SetEnvironmentVariable(
        name="HOVAWART_WEIGHTS",
        value=LaunchConfiguration("weights_path"),
    )

    node = Node(
        package="anima_hovawart",
        executable="hovawart_safeland",
        name="hovawart_safeland",
        output="screen",
        parameters=[{"config_path": LaunchConfiguration("config_path")}],
    )

    return LaunchDescription([
        config_arg,
        weights_arg,
        backend_arg,
        set_backend,
        set_weights,
        node,
    ])
