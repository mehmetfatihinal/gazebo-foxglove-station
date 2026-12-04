"""Donanımsız tam sistem simülasyonu + Foxglove Studio köprüsü.

Çalıştırma (Docker veya Ubuntu 22.04 ROS 2 Humble içinde):
  ros2 launch mergen_bringup sim.launch.py
  ros2 launch mergen_bringup sim.launch.py camera_source:=fake lane_mode:=red_black

Ardından Foxglove Studio'da Open Connection -> Foxglove WebSocket:
  ws://localhost:8765
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mergen_bringup")
    params_file = os.path.join(pkg_share, "config", "buyuk_rov.yaml")
    urdf_file = os.path.join(pkg_share, "urdf", "buyuk_rov.urdf")
    with open(urdf_file, "r", encoding="utf-8") as f:
        robot_description = f.read()

    camera_source = LaunchConfiguration("camera_source")
    lane_mode = LaunchConfiguration("lane_mode")
    initial_mission = LaunchConfiguration("initial_mission")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_source",
                default_value="/data/videolar/havuz.mp4",
                description="Video yolu veya 'fake'",
            ),
            DeclareLaunchArgument(
                "lane_mode",
                default_value="dark_lane",
                description="'dark_lane' veya 'red_black'",
            ),
            DeclareLaunchArgument(
                "initial_mission",
                default_value="idle",
                description="'idle' | 'lane_patrol' | 'red_black_track' | 'open_water_buoy'",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
                output="screen",
            ),
            Node(
                package="mergen_hardware",
                executable="vehicle_bridge_node",
                name="vehicle_bridge_node",
                parameters=[params_file, {"driver": "fake_rov"}],
                output="screen",
            ),
            Node(
                package="mergen_control",
                executable="cmd_arbiter_node",
                name="cmd_arbiter_node",
                parameters=[params_file],
                output="screen",
            ),
            Node(
                package="mergen_navigation",
                executable="dead_reckoning_node",
                name="dead_reckoning_node",
                parameters=[params_file],
                output="screen",
            ),
            Node(
                package="mergen_sensors",
                executable="camera_node",
                name="camera_node",
                parameters=[params_file, {"source": camera_source, "topic_prefix": "/camera"}],
                output="screen",
            ),
            Node(
                package="mergen_sensors",
                executable="ping360_node",
                name="ping360_node",
                parameters=[params_file, {"connection": "fake"}],
                output="screen",
            ),
            Node(
                package="mergen_perception",
                executable="lane_detector_node",
                name="lane_detector_node",
                parameters=[params_file, {"mode": lane_mode}],
                output="screen",
            ),
            Node(
                package="mergen_mission",
                executable="mission_manager_node",
                name="mission_manager_node",
                parameters=[params_file, {"initial_mission": initial_mission}],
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
