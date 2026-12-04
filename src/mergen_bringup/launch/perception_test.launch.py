"""Yalnızca kamera/video + şerit + (opsiyonel) YOLO + Foxglove test başlatması."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mergen_bringup")
    params_file = os.path.join(pkg_share, "config", "buyuk_rov.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument("source", default_value="/data/videolar/havuz.mp4"),
            DeclareLaunchArgument("lane_mode", default_value="dark_lane"),
            DeclareLaunchArgument("enable_yolo", default_value="false"),
            Node(
                package="mergen_sensors",
                executable="camera_node",
                name="camera_node",
                parameters=[params_file, {"source": LaunchConfiguration("source")}],
                output="screen",
            ),
            Node(
                package="mergen_perception",
                executable="lane_detector_node",
                name="lane_detector_node",
                parameters=[params_file, {"mode": LaunchConfiguration("lane_mode")}],
                output="screen",
            ),
            Node(
                package="mergen_perception",
                executable="target_detector_node",
                name="target_detector_node",
                parameters=[params_file],
                condition=IfCondition(LaunchConfiguration("enable_yolo")),
                output="screen",
            ),
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                parameters=[{"port": 8765, "address": "0.0.0.0"}],
                output="screen",
            ),
        ]
    )
