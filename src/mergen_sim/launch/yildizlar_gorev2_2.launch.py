"""TEKNOFEST 2026 Yıldızlar — Görev 2.2 (Seçmeli 2: 45 kHz Pingerli Geçit + Yeşil Dairesel Halka).

Çalıştırma (Docker konteyneri içinde):
  # Varsayılan gerçekçi deniz şartları:
  ros2 launch mergen_sim yildizlar_gorev2_2.launch.py
  # Zorlu deniz + rastgele parkur (farklı tohumlarla test):
  ros2 launch mergen_sim yildizlar_gorev2_2.launch.py sea_level:=harsh randomize:=true seed:=7
  # Berrak havuz kıyaslaması:
  ros2 launch mergen_sim yildizlar_gorev2_2.launch.py sea_level:=calm

Foxglove Studio:
  ws://127.0.0.1:8766 -> Aynı layout kullanılabilir: src/mergen_sim/config/foxglove_gorev2_layout.json
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    sim_share = get_package_share_directory("mergen_sim")
    base_launch = os.path.join(sim_share, "launch", "yildizlar_gorev2.launch.py")
    return LaunchDescription(
        [
            DeclareLaunchArgument("sea_level", default_value="realistic"),
            DeclareLaunchArgument("randomize", default_value="false"),
            DeclareLaunchArgument("seed", default_value="0"),
            DeclareLaunchArgument("auto_arm", default_value="true"),
            DeclareLaunchArgument("software_rendering", default_value="true"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(base_launch),
                launch_arguments={
                    "mission_variant": "2.2",
                    "sea_level": LaunchConfiguration("sea_level"),
                    "randomize": LaunchConfiguration("randomize"),
                    "seed": LaunchConfiguration("seed"),
                    "auto_arm": LaunchConfiguration("auto_arm"),
                    "software_rendering": LaunchConfiguration("software_rendering"),
                }.items(),
            ),
        ]
    )
