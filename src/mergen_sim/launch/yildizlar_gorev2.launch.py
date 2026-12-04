"""TEKNOFEST 2026 Yıldızlar — Görev 2.1 (45 kHz Pingerli Kapı + A/B/C Prizma Açılımı).

Çalıştırma (Docker konteyneri içinde):
  # Varsayılan gerçekçi deniz şartları (bulanıklık + akıntı/dalga + kaya/yosun):
  ros2 launch mergen_sim yildizlar_gorev2.launch.py
  # Zorlu deniz + rastgele parkur ve renk/harf permütasyonu:
  ros2 launch mergen_sim yildizlar_gorev2.launch.py sea_level:=harsh randomize:=true seed:=7
  # Berrak su + özel renk/harf sırası:
  ros2 launch mergen_sim yildizlar_gorev2.launch.py sea_level:=calm prism_config:="kirmizi:C,yesil:A,mavi:B"

Foxglove Studio:
  ws://127.0.0.1:8766 -> Layouts -> Import -> src/mergen_sim/config/foxglove_gorev2_layout.json
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from mergen_sim.gorev2_layout import build_gorev2_course, generate_gorev2_sdf


def _launch_setup(context, *args, **kwargs):
    sim_share = get_package_share_directory("mergen_sim")
    bringup_share = get_package_share_directory("mergen_bringup")

    bridge_cfg = os.path.join(sim_share, "config", "gz_bridge.yaml")
    params_file = os.path.join(bringup_share, "config", "buyuk_rov.yaml")
    urdf_file = os.path.join(bringup_share, "urdf", "buyuk_rov.urdf")
    with open(urdf_file, "r", encoding="utf-8") as f:
        robot_description = f.read()

    mission_variant = LaunchConfiguration("mission_variant").perform(context).strip()
    prism_cfg_str = LaunchConfiguration("prism_config").perform(context)
    sea_level = LaunchConfiguration("sea_level").perform(context).strip().lower()
    sea_seed = int(LaunchConfiguration("seed").perform(context).strip())
    randomize = LaunchConfiguration("randomize").perform(context).lower() == "true"
    auto_arm = LaunchConfiguration("auto_arm").perform(context).lower() == "true"
    initial_mission = LaunchConfiguration("initial_mission").perform(context).strip()
    if initial_mission == "auto":
        initial_mission = "yildizlar_g2_2" if mission_variant == "2.2" else "yildizlar_g2"
    world_profile = "yildizlar_gorev2_2" if mission_variant == "2.2" else "yildizlar_gorev2"

    # Seçilen varyant + gerçek deniz zorluğu (calm/realistic/harsh) + rastgele tohumla SDF dünyasını üret
    course = build_gorev2_course(
        variant=mission_variant,
        sea_level=sea_level,
        seed=sea_seed,
        prism_config=prism_cfg_str,
        randomize=randomize,
    )
    world_file = os.path.join(tempfile.gettempdir(), f"{world_profile}_runtime.sdf")
    with open(world_file, "w", encoding="utf-8") as f:
        f.write(generate_gorev2_sdf(course=course))

    return [
        # 1) Headless Gazebo Fortress — Görev 2 (önce olası eski yetim ign gazebo sürecini temizle, çıkışta da kapat!)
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
        # 4) Gazebo adaptörü (45 kHz 1 PPS sanal pinger + kapı/prizma 3B işaretçileri)
        Node(
            package="mergen_sim",
            executable="gz_vehicle_adapter_node",
            name="gz_vehicle_adapter_node",
            parameters=[
                {
                    "world_profile": world_profile,
                    "max_depth_m": 3.7,
                    "prism_config": prism_cfg_str,
                    "sea_level": sea_level,
                    "sea_seed": sea_seed,
                    "randomize_course": randomize,
                    "auto_arm": auto_arm,
                    "publish_hz": 20.0,
                    "jpeg_quality": 78,
                }
            ],
            output="screen",
        ),
        # 5) Güvenlik hakemi
        Node(
            package="mergen_control",
            executable="cmd_arbiter_node",
            name="cmd_arbiter_node",
            parameters=[params_file],
            output="screen",
        ),
        # 6) Görev 2 ön kamera görüntü işleme (gerçek deniz optik filtreli /front_camera/image_sea akışı!)
        Node(
            package="mergen_perception",
            executable="gorev2_vision_node",
            name="gorev2_vision_node",
            parameters=[
                params_file,
                {
                    "output_dir": "/ros2_ws/gorev2_sonuclar",
                    "min_votes_per_face": 3,
                    "mission_variant": mission_variant,
                    "image_topic": "/front_camera/image_sea",
                },
            ],
            output="screen",
        ),
        # 7) Görev 2.1 otonom görev yöneticisi
        Node(
            package="mergen_mission",
            executable="mission_manager_node",
            name="mission_manager_node",
            parameters=[params_file, {"initial_mission": initial_mission}],
            output="screen",
        ),
        # 8) Foxglove Studio WebSocket köprüsü (Docker 8765 -> Mac 8766)
        Node(
            package="foxglove_bridge",
            executable="foxglove_bridge",
            name="foxglove_bridge",
            parameters=[{"port": 8765, "address": "0.0.0.0"}],
            output="screen",
        ),
    ]


def generate_launch_description():
    software_rendering = LaunchConfiguration("software_rendering")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "mission_variant",
                default_value="2.1",
                description="Seçmeli görev: '2.1' (Üçgen Prizma, 100p) veya '2.2' (Yeşil Dairesel Halka, 70p)",
            ),
            DeclareLaunchArgument(
                "sea_level",
                default_value="realistic",
                description="Deniz şartları: 'calm' (berrak) | 'realistic' (gerçek kıyı denizi) | 'harsh' (zorlu bulanık/akıntılı)",
            ),
            DeclareLaunchArgument(
                "randomize",
                default_value="false",
                description="true ise başlangıç açısı, geçit, halka/prizma ve akıntı rastgele üretilir",
            ),
            DeclareLaunchArgument(
                "seed",
                default_value="0",
                description="Rastgele parkur & deniz tohumu (ör. seed:=7)",
            ),
            DeclareLaunchArgument(
                "prism_config",
                default_value="mavi:A,kirmizi:B,yesil:C",
                description="3 yüzün renk:harf dizilimi (ör. 'kirmizi:C,yesil:A,mavi:B')",
            ),
            DeclareLaunchArgument(
                "auto_arm",
                default_value="true",
                description="true ise ROV açılışta otomatik ARM edilir",
            ),
            DeclareLaunchArgument(
                "initial_mission",
                default_value="auto",
                description="'auto' (varyanta göre yildizlar_g2 / yildizlar_g2_2) veya 'idle'",
            ),
            DeclareLaunchArgument(
                "software_rendering",
                default_value="true",
                description="MacBook ARM64 Docker için Mesa yazılım kamera render'ı",
            ),
            SetEnvironmentVariable(
                name="LIBGL_ALWAYS_SOFTWARE",
                value="1",
                condition=IfCondition(software_rendering),
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
