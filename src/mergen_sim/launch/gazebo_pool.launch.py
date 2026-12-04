"""3B Gazebo Fortress su altı şerit takibi & YOLOv8 anomali algılama simülasyonu + Foxglove Studio.

Çalıştırma (Docker konteyneri içinde):
  # Varsayılan: otomatik ARM + 5 köşeli kırmızı-siyah şerit + gerçekçi deniz (bulanıklık/akıntı/dalga):
  ros2 launch mergen_sim gazebo_pool.launch.py
  # Zorlu deniz şartları:
  ros2 launch mergen_sim gazebo_pool.launch.py sea_level:=harsh seed:=5
  # Berrak havuz:
  ros2 launch mergen_sim gazebo_pool.launch.py sea_level:=calm
  # Siyah kulvar şeridi:
  ros2 launch mergen_sim gazebo_pool.launch.py lane_mode:=dark_lane initial_mission:=lane_patrol
  # CPU'yu rahatlatmak için YOLO kapalı:
  ros2 launch mergen_sim gazebo_pool.launch.py enable_yolo:=false

Foxglove Studio:
  Open Connection -> Foxglove WebSocket -> ws://127.0.0.1:8766
  Layouts -> Import from file -> src/mergen_sim/config/foxglove_gazebo_layout.json
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from mergen_sim.sea_environment import sea_config_for_level


def _launch_setup(context, *args, **kwargs):
    sim_share = get_package_share_directory("mergen_sim")
    bringup_share = get_package_share_directory("mergen_bringup")

    base_world_file = os.path.join(sim_share, "worlds", "teknofest_pool.sdf")
    bridge_cfg = os.path.join(sim_share, "config", "gz_bridge.yaml")
    params_file = os.path.join(bringup_share, "config", "buyuk_rov.yaml")
    urdf_file = os.path.join(bringup_share, "urdf", "buyuk_rov.urdf")
    with open(urdf_file, "r", encoding="utf-8") as f:
        robot_description = f.read()

    lane_mode = LaunchConfiguration("lane_mode").perform(context).strip()
    initial_mission = LaunchConfiguration("initial_mission").perform(context).strip()
    enable_yolo = LaunchConfiguration("enable_yolo").perform(context).lower() == "true"
    yolo_model = LaunchConfiguration("yolo_model").perform(context).strip()
    auto_arm = LaunchConfiguration("auto_arm").perform(context).lower() == "true"
    sea_level = LaunchConfiguration("sea_level").perform(context).strip().lower()
    sea_seed = int(LaunchConfiguration("seed").perform(context).strip())

    # Gerçek deniz zorluk profili aktifse (realistic / harsh) SDF sahnesine OGRE üstel sis ekle
    sea_cfg = sea_config_for_level(sea_level, seed=sea_seed)
    world_file = base_world_file
    if sea_cfg.fog_density > 0.0:
        with open(base_world_file, "r", encoding="utf-8") as f:
            sdf_txt = f.read()
        bg_rgba = "0.11 0.36 0.42 1" if sea_level == "harsh" else "0.14 0.42 0.50 1"
        fog_xml = (
            f"      <background>{bg_rgba}</background>\n"
            f"      <fog><color>{bg_rgba}</color><type>exp</type>"
            f"<density>{sea_cfg.fog_density:.3f}</density>"
            f"<start>{sea_cfg.fog_start_m:.1f}</start>"
            f"<end>{sea_cfg.fog_end_m:.1f}</end></fog>"
        )
        sdf_txt = sdf_txt.replace("      <background>0.06 0.24 0.36 1</background>", fog_xml, 1)
        world_file = os.path.join(tempfile.gettempdir(), f"teknofest_pool_{sea_level}_runtime.sdf")
        with open(world_file, "w", encoding="utf-8") as f:
            f.write(sdf_txt)

    nodes = [
        # 1) Headless Ignition Gazebo Fortress (önce olası eski yetim ign gazebo sürecini temizle, çıkışta da kapat!)
        ExecuteProcess(
            cmd=[
                "bash",
                "-c",
                (
                    'pkill -9 -f "^ign gazebo" 2>/dev/null || true; '
                    'cleanup() { kill -TERM "${XVFB_PID:-}" 2>/dev/null || true; '
                    'pkill -9 -f "^ign gazebo" 2>/dev/null || true; }; '
                    "trap cleanup INT TERM EXIT; "
                    f'xvfb-run -a -s "-screen 0 1280x720x24" ign gazebo -s -r "{world_file}" & '
                    "XVFB_PID=$!; wait $XVFB_PID"
                ),
            ],
            output="screen",
        ),
        # 2) Gazebo <-> ROS 2 topic köprüsü
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="gz_bridge",
            parameters=[{"config_file": bridge_cfg}],
            output="screen",
        ),
        # 3) Gerçek SolidWorks 3D ROV modeli (URDF + buyuk_rov.glb)
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
            output="screen",
        ),
        # 4) Gazebo <-> MERGENIYE donanım adaptörü (gerçek deniz optiği + akıntı/dalga)
        Node(
            package="mergen_sim",
            executable="gz_vehicle_adapter_node",
            name="gz_vehicle_adapter_node",
            parameters=[
                {
                    "world_profile": "teknofest_pool",
                    "auto_arm": auto_arm,
                    "sea_level": sea_level,
                    "sea_seed": sea_seed,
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
        # 6) Ping360 sonar (simülasyon modu)
        Node(
            package="mergen_sensors",
            executable="ping360_node",
            name="ping360_node",
            parameters=[params_file, {"connection": "fake"}],
            output="screen",
        ),
        # 7) Şerit algılama düğümü (deniz optik filtreli /camera/image_sea akışından canlı işler)
        Node(
            package="mergen_perception",
            executable="lane_detector_node",
            name="lane_detector_node",
            parameters=[params_file, {"mode": lane_mode, "image_topic": "/camera/image_sea"}],
            output="screen",
        ),
        # 9) Otonom görev yöneticisi (5 köşeli zorlaştırılmış parkur)
        Node(
            package="mergen_mission",
            executable="mission_manager_node",
            name="mission_manager_node",
            parameters=[params_file, {"initial_mission": initial_mission}],
            output="screen",
        ),
        # 10) Foxglove Studio WebSocket köprüsü (Docker 8765 -> Mac 8766)
        Node(
            package="foxglove_bridge",
            executable="foxglove_bridge",
            name="foxglove_bridge",
            parameters=[{"port": 8765, "address": "0.0.0.0"}],
            output="screen",
        ),
    ]

    if enable_yolo:
        nodes.append(
            # 8) YOLOv8 sarı anomali şekil algılama düğümü (deniz optik filtreli /camera/image_sea)
            Node(
                package="mergen_perception",
                executable="target_detector_node",
                name="target_detector_node",
                parameters=[
                    params_file,
                    {
                        "model_path": yolo_model,
                        "image_topic": "/camera/image_sea",
                        "max_fps": 2.0,
                        "imgsz": 480,
                    },
                ],
                output="screen",
            )
        )
    return nodes


def generate_launch_description():
    sim_share = get_package_share_directory("mergen_sim")
    meshes_dir = os.path.join(sim_share, "meshes")
    existing_gz_res = os.environ.get("IGN_GAZEBO_RESOURCE_PATH", "")
    gz_res_path = f"{meshes_dir}:{existing_gz_res}" if existing_gz_res else meshes_dir
    software_rendering = LaunchConfiguration("software_rendering")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "lane_mode",
                default_value="red_black",
                description="'red_black' (5 köşeli kırmızı-siyah parkur) veya 'dark_lane' (siyah kulvar)",
            ),
            DeclareLaunchArgument(
                "initial_mission",
                default_value="red_black_track",
                description="'red_black_track' | 'lane_patrol' | 'open_water_buoy' | 'idle'",
            ),
            DeclareLaunchArgument(
                "sea_level",
                default_value="realistic",
                description="Deniz şartları: 'calm' (berrak havuz) | 'realistic' (gerçek kıyı denizi) | 'harsh' (zorlu)",
            ),
            DeclareLaunchArgument(
                "seed",
                default_value="0",
                description="Deniz akıntısı/dalga tohumu (ör. seed:=5)",
            ),
            DeclareLaunchArgument(
                "enable_yolo",
                default_value="true",
                description="true ise YOLOv8 anomali tespit düğümünü de başlatır",
            ),
            DeclareLaunchArgument(
                "yolo_model",
                default_value="/ros2_ws/models/yolov8n_trained.pt",
                description="Eğitilmiş YOLOv8 .pt/.engine model dosya yolu",
            ),
            DeclareLaunchArgument(
                "software_rendering",
                default_value="true",
                description="MacBook ARM64 / GPU'suz Docker için Mesa yazılım kamera render'ı",
            ),
            DeclareLaunchArgument(
                "auto_arm",
                default_value="true",
                description="true ise Gazebo ROV açılışta otomatik ARM edilir",
            ),
            SetEnvironmentVariable(
                name="IGN_GAZEBO_RESOURCE_PATH",
                value=gz_res_path,
            ),
            SetEnvironmentVariable(
                name="LIBGL_ALWAYS_SOFTWARE",
                value="1",
                condition=IfCondition(software_rendering),
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
