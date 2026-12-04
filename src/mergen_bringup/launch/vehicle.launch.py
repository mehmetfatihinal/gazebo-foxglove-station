"""Jetson Orin Nano + Cube Orange (ArduSub) araç üstü başlatma dosyası.

Çalışma alanı yolu (`~/mergen_ws` veya `/ros2_ws`) otomatik bulunur; hiçbir sabit
Docker yolu gerekmez. YOLO modeli olarak önce TensorRT `.engine`, yoksa `.pt` seçilir.

Kullanım örnekleri (Jetson Orin Nano üzerinde):
  # Şerit / Kablo Takibi + YOLOv8 (Tatlı su havuzu, Cube UART TELEM2):
  ros2 launch mergen_bringup vehicle.launch.py mission_profile:=red_black_track enable_yolo:=true water_density:=997.0

  # Cube Orange Jetson'a USB ile bağlıysa (TELEM2 yerine):
  ros2 launch mergen_bringup vehicle.launch.py mission_profile:=red_black_track mavlink_url:=/dev/ttyACM0 mavlink_baud:=115200

  # Görev 1 (3 Waypoint + Ping360 + Hakem Web UI :8090):
  ros2 launch mergen_bringup vehicle.launch.py mission_profile:=yildizlar_g1

  # Görev 2.1 (Pingerli Geçit + A/B/C Üçgen Prizma):
  ros2 launch mergen_bringup vehicle.launch.py mission_profile:=yildizlar_g2 pinger_connection:=serial

  # Görev 2.2 (Pingerli Geçit + Yeşil Dairesel Halka):
  ros2 launch mergen_bringup vehicle.launch.py mission_profile:=yildizlar_g2_2 pinger_connection:=serial

  # Masaüstü kuru test (Cube Orange bağlı değilken fake_rov ile):
  ros2 launch mergen_bringup vehicle.launch.py driver:=fake_rov camera_source:=fake mission_profile:=red_black_track
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _detect_ws_dir(pkg_share: str, requested: str) -> str:
    req = requested.strip()
    if req and req.lower() != "auto":
        return os.path.expanduser(req)
    # <ws>/install/mergen_bringup/share/mergen_bringup -> 4 üst dizin çalışma alanı köküdür
    p = Path(pkg_share).resolve()
    for parent in p.parents:
        if (parent / "src").is_dir() and (parent / "scripts").is_dir():
            return str(parent)
    if os.path.isdir("/ros2_ws/src"):
        return "/ros2_ws"
    return os.path.expanduser("~/mergen_ws")


def _resolve_yolo_model(ws_dir: str, requested: str) -> str:
    req = requested.strip()
    if req and req.lower() != "auto":
        return os.path.expanduser(req)
    trt_path = os.path.join(ws_dir, "models", "yolov8n_trained.engine")
    if os.path.exists(trt_path):
        return trt_path
    return os.path.join(ws_dir, "models", "yolov8n_trained.pt")


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory("mergen_bringup")
    params_file = os.path.join(pkg_share, "config", "buyuk_rov.yaml")
    urdf_file = os.path.join(pkg_share, "urdf", "buyuk_rov.urdf")
    with open(urdf_file, "r", encoding="utf-8") as f:
        robot_description = f.read()

    ws_dir = _detect_ws_dir(pkg_share, LaunchConfiguration("workspace_dir").perform(context))
    driver = LaunchConfiguration("driver").perform(context).strip()
    mavlink_url = LaunchConfiguration("mavlink_url").perform(context).strip()
    mavlink_baud = int(LaunchConfiguration("mavlink_baud").perform(context).strip())
    water_density = float(LaunchConfiguration("water_density").perform(context).strip())
    depth_source = LaunchConfiguration("depth_source").perform(context).strip()
    mission_profile = LaunchConfiguration("mission_profile").perform(context).strip()
    camera_source = LaunchConfiguration("camera_source").perform(context).strip()
    sonar_connection = LaunchConfiguration("sonar_connection").perform(context).strip()
    pinger_connection = LaunchConfiguration("pinger_connection").perform(context).strip()
    enable_yolo = LaunchConfiguration("enable_yolo").perform(context).lower() == "true"
    yolo_model = _resolve_yolo_model(ws_dir, LaunchConfiguration("yolo_model").perform(context))
    enable_joy = LaunchConfiguration("enable_joy").perform(context).lower() == "true"
    enable_foxglove = LaunchConfiguration("enable_foxglove").perform(context).lower() == "true"

    photo_dir = os.path.join(ws_dir, "gorev1_fotograflar")
    output_dir = os.path.join(ws_dir, "gorev2_sonuclar")

    # Tek kamera yönlendirmesi: Yıldızlar görevleri ön kamerayı (/front_camera), kablo görevi /camera kullanır
    is_lane = mission_profile in ("red_black_track", "lane_patrol")
    cam_prefix = "/camera" if is_lane else "/front_camera"
    cam_frame = "bottom_camera_link" if is_lane else "front_camera_link"

    nodes = [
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
            parameters=[
                params_file,
                {
                    "driver": driver,
                    "mavlink_url": mavlink_url,
                    "mavlink_baud": mavlink_baud,
                    "water_density_kgm3": water_density,
                    "depth_source": depth_source,
                },
            ],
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
        # Tek kamera düğümü (ön kamera veya şerit takibi için alt kamera)
        Node(
            package="mergen_sensors",
            executable="camera_node",
            name="camera_node",
            parameters=[
                params_file,
                {
                    "source": camera_source,
                    "topic_prefix": cam_prefix,
                    "frame_id": cam_frame,
                },
            ],
            output="screen",
        ),
        Node(
            package="mergen_mission",
            executable="mission_manager_node",
            name="mission_manager_node",
            parameters=[
                params_file,
                {
                    # Görev 1'de araç Hakem UI'dan BAŞLAT komutu gelene kadar idle bekler;
                    # red_black_track / yildizlar_g2 / yildizlar_g2_2 ise ARM edilene kadar bekler.
                    "initial_mission": "idle" if mission_profile == "yildizlar_g1" else mission_profile,
                    "photo_dir": photo_dir,
                },
            ],
            output="screen",
        ),
    ]

    # Opsiyonel gamepad manuel kontrol (cmd_arbiter_node otonomu anında ezer)
    if enable_joy:
        nodes.extend(
            [
                Node(package="joy", executable="joy_node", name="joy_node", output="screen"),
                Node(
                    package="mergen_control",
                    executable="joy_teleop_node",
                    name="joy_teleop_node",
                    parameters=[params_file],
                    output="screen",
                ),
            ]
        )

    # Görev 1: Ping360 halat tarayıcı + Hakem Web Arayüzü (:8090)
    if mission_profile in ("yildizlar_g1", "open_water_buoy"):
        nodes.append(
            Node(
                package="mergen_sensors",
                executable="ping360_node",
                name="ping360_node",
                parameters=[params_file, {"connection": sonar_connection}],
                output="screen",
            )
        )
    if mission_profile == "yildizlar_g1":
        nodes.append(
            Node(
                package="mergen_mission",
                executable="referee_ui_node",
                name="referee_ui_node",
                parameters=[{"port": 8090, "photo_dir": photo_dir}],
                output="screen",
            )
        )

    # Görev 2.1 & 2.2: Ön kamera geçit/prizma/halka algılayıcı + 45 kHz pinger okuyucu
    if mission_profile in ("yildizlar_g2", "yildizlar_g2_2"):
        variant = "2.2" if mission_profile == "yildizlar_g2_2" else "2.1"
        nodes.append(
            Node(
                package="mergen_perception",
                executable="gorev2_vision_node",
                name="gorev2_vision_node",
                parameters=[
                    params_file,
                    {
                        "mission_variant": variant,
                        "image_topic": "/front_camera/image_raw",
                        "output_dir": output_dir,
                    },
                ],
                output="screen",
            )
        )
        if pinger_connection != "none":
            nodes.append(
                Node(
                    package="mergen_sensors",
                    executable="pinger_node",
                    name="pinger_node",
                    parameters=[params_file, {"connection": pinger_connection}],
                    output="screen",
                )
            )

    # Havuz kablo takibi + opsiyonel YOLOv8
    if is_lane:
        nodes.append(
            Node(
                package="mergen_perception",
                executable="lane_detector_node",
                name="lane_detector_node",
                parameters=[
                    params_file,
                    {
                        "mode": "red_black" if mission_profile == "red_black_track" else "dark_lane",
                        "image_topic": "/camera/image_raw",
                    },
                ],
                output="screen",
            )
        )
    if enable_yolo:
        nodes.append(
            Node(
                package="mergen_perception",
                executable="target_detector_node",
                name="target_detector_node",
                parameters=[
                    params_file,
                    {
                        "model_path": yolo_model,
                        "image_topic": f"{cam_prefix}/image_raw",
                    },
                ],
                output="screen",
            )
        )

    if enable_foxglove:
        nodes.append(
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                parameters=[{"port": 8765, "address": "0.0.0.0"}],
                output="screen",
            )
        )

    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("workspace_dir", default_value="auto"),
            DeclareLaunchArgument("driver", default_value="ardusub_mavlink"),
            DeclareLaunchArgument("mavlink_url", default_value="/dev/ttyTHS1"),
            DeclareLaunchArgument("mavlink_baud", default_value="921600"),
            DeclareLaunchArgument(
                "water_density",
                default_value="1025.0",
                description="Deniz suyu: 1025.0 | Tatlı su havuzu: 997.0",
            ),
            DeclareLaunchArgument(
                "depth_source",
                default_value="vfr_hud",
                description="'vfr_hud' (Cube Orange'ın kendi kalibreli Bar30 derinliği) | 'bar30' (yerel basınç hesabı)",
            ),
            DeclareLaunchArgument(
                "mission_profile",
                default_value="red_black_track",
                description="red_black_track | lane_patrol | yildizlar_g1 | yildizlar_g2 | yildizlar_g2_2 | idle",
            ),
            DeclareLaunchArgument("camera_source", default_value="/dev/video0"),
            DeclareLaunchArgument("sonar_connection", default_value="udp"),
            DeclareLaunchArgument(
                "pinger_connection",
                default_value="serial",
                description="45 kHz hidrofon kartı: serial | udp | fake | none",
            ),
            DeclareLaunchArgument("enable_yolo", default_value="false"),
            DeclareLaunchArgument(
                "yolo_model",
                default_value="auto",
                description="'auto' (önce .engine sonra .pt) veya tam model yolu",
            ),
            DeclareLaunchArgument("enable_joy", default_value="false"),
            DeclareLaunchArgument("enable_foxglove", default_value="true"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
