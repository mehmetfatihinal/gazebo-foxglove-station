"""TEKNOFEST 2026 Yıldızlar — Görev 1 (3 Karesel Waypoint + Hakem Arayüzü + Ping360 + Yüzey GPS).

Çalıştırma (Docker konteyneri içinde):
  ros2 launch mergen_sim yildizlar_gorev1.launch.py

Tarayıcıda Hakem Kullanıcı Arayüzü:
  http://127.0.0.1:8090

Foxglove Studio:
  ws://127.0.0.1:8766  ->  Layouts -> Import -> src/mergen_sim/config/foxglove_gorev1_layout.json
"""

import json
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from mergen_sim.gorev1_layout import (
    ORIGIN_LAT,
    ORIGIN_LON,
    all_buoy_ropes_xy,
    default_waypoints_preset,
)


def generate_launch_description():
    sim_share = get_package_share_directory("mergen_sim")
    bringup_share = get_package_share_directory("mergen_bringup")

    world_file = os.path.join(sim_share, "worlds", "yildizlar_gorev1.sdf")
    bridge_cfg = os.path.join(sim_share, "config", "gz_bridge.yaml")
    params_file = os.path.join(bringup_share, "config", "buyuk_rov.yaml")
    urdf_file = os.path.join(bringup_share, "urdf", "buyuk_rov.urdf")
    with open(urdf_file, "r", encoding="utf-8") as f:
        robot_description = f.read()

    # 3 karesel alanın toplam 12 köşe halatı (Ping360 simülatörüne düz liste olarak verilir)
    buoys_flat = [coord for xy in all_buoy_ropes_xy() for coord in xy]
    presets_json = json.dumps(default_waypoints_preset(), ensure_ascii=False)

    software_rendering = LaunchConfiguration("software_rendering")
    current_east_ms = LaunchConfiguration("current_east_ms")
    current_north_ms = LaunchConfiguration("current_north_ms")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "software_rendering",
                default_value="true",
                description="MacBook ARM64 Docker için Mesa yazılım kamera render'ı",
            ),
            DeclareLaunchArgument(
                "current_east_ms",
                default_value="0.05",
                description="DVL'siz kayma testi için doğu yönlü deniz akıntısı (m/s)",
            ),
            DeclareLaunchArgument(
                "current_north_ms",
                default_value="0.03",
                description="DVL'siz kayma testi için kuzey yönlü deniz akıntısı (m/s)",
            ),
            SetEnvironmentVariable(
                name="LIBGL_ALWAYS_SOFTWARE",
                value="1",
                condition=IfCondition(software_rendering),
            ),
            # 1) Headless Gazebo Fortress — Görev 1 (önce olası eski yetim ign gazebo sürecini temizle, çıkışta da kapat!)
            ExecuteProcess(
                cmd=[
                    "bash",
                    "-c",
                    (
                        'pkill -9 -f "^ign gazebo" 2>/dev/null || true; '
                        'cleanup() { pkill -9 -f "^ign gazebo" 2>/dev/null || true; }; '
                        "trap cleanup INT TERM EXIT; "
                        f'xvfb-run -a -s "-screen 0 1280x720x24" ign gazebo -s -r "{world_file}" & '
                        "wait $!"
                    ),
                ],
                output="screen",
            ),
            # 2) Gazebo <-> ROS 2 köprüsü
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="gz_bridge",
                parameters=[{"config_file": bridge_cfg}],
                output="screen",
            ),
            # 3) Gerçek SolidWorks 3D ROV modeli
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
                output="screen",
            ),
            # 4) Gazebo adaptörü (yüzey-only GPS + deniz akıntısı + 3B iz çizgisi)
            Node(
                package="mergen_sim",
                executable="gz_vehicle_adapter_node",
                name="gz_vehicle_adapter_node",
                parameters=[
                    {
                        "world_profile": "yildizlar_gorev1",
                        "max_depth_m": 4.6,
                        "origin_lat": ORIGIN_LAT,
                        "origin_lon": ORIGIN_LON,
                        "current_east_ms": current_east_ms,
                        "current_north_ms": current_north_ms,
                        "auto_arm": False,
                        "publish_hz": 20.0,
                        "jpeg_quality": 75,
                    }
                ],
                output="screen",
            ),
            # 5) Güvenlik hakemi (E-STOP > Manuel > Otonom)
            Node(
                package="mergen_control",
                executable="cmd_arbiter_node",
                name="cmd_arbiter_node",
                parameters=[params_file],
                output="screen",
            ),
            # 6) Ping360 360° sonar (12 şamandıra halatını 14 m menzilden canlı yakalar)
            Node(
                package="mergen_sensors",
                executable="ping360_node",
                name="ping360_node",
                parameters=[
                    params_file,
                    {
                        "connection": "fake",
                        "range_m": 14.0,
                        "sector_center_deg": 0.0,
                        "sector_width_deg": 360.0,
                        "scan_hz": 4.0,
                        "buoys_xy_flat": buoys_flat,
                    },
                ],
                output="screen",
            ),
            # 7) Görev 1 otonom görev yöneticisi (DVL'siz Ölü Hesap + Ping360 + Yüzey GPS + Fotoğraf)
            Node(
                package="mergen_mission",
                executable="mission_manager_node",
                name="mission_manager_node",
                parameters=[
                    params_file,
                    {
                        "initial_mission": "yildizlar_g1",
                        "cruise_depth_m": 1.8,
                        "origin_lat": ORIGIN_LAT,
                        "origin_lon": ORIGIN_LON,
                        "photo_dir": "/ros2_ws/gorev1_fotograflar",
                    },
                ],
                output="screen",
            ),
            # 8) TEKNOFEST Görev 1 Hakem Kullanıcı Arayüzü (http://127.0.0.1:8090)
            Node(
                package="mergen_mission",
                executable="referee_ui_node",
                name="referee_ui_node",
                parameters=[
                    {
                        "port": 8090,
                        "photo_dir": "/ros2_ws/gorev1_fotograflar",
                        "presets_json": presets_json,
                    }
                ],
                output="screen",
            ),
            # 9) Foxglove Studio WebSocket köprüsü (Docker 8765 -> Mac 8766)
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                parameters=[{"port": 8765, "address": "0.0.0.0"}],
                output="screen",
            ),
        ]
    )
