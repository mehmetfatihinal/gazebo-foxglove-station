"""TEKNOFEST 2026 Yıldızlar — Görev 1 (3 Karesel Waypoint) deniz parkuru tek doğruluk kaynağı.

Koordinat sistemi: ENU (+X Doğu, +Y Kuzey, +Z Yukarı; z=0 su yüzeyi, z=-5.0 m deniz tabanı).
Başlangıç noktası (İskele önü): (0.0, 0.0) -> Gölcük/Marmara referans GPS (40.720000, 29.820000).
"""

from __future__ import annotations

import math

ORIGIN_LAT = 40.720000
ORIGIN_LON = 29.820000
SEA_FLOOR_Z = -5.0
SQUARE_SIDE_M = 3.0  # Her karesel alan 3m x 3m (4 köşe şamandırası + 4 dikey halat)

# 3 karesel alanın merkezleri (ENU metre: Doğu, Kuzey) — Şartname Sayfa 14 düzeni
GOREV1_SQUARES: list[tuple[str, str, tuple[float, float], tuple[float, float, float, float]]] = [
    ("A", "Alan A (Sol-Yakın)", (-4.0, 8.0), (0.95, 0.22, 0.18, 1.0)),
    ("B", "Alan B (Sağ-Orta)", (6.0, 12.0), (0.98, 0.55, 0.12, 1.0)),
    ("C", "Alan C (Sol-Uzak)", (-5.0, 17.0), (0.95, 0.22, 0.55, 1.0)),
]

_EARTH_R = 6_371_000.0


def enu_to_latlon(east_m: float, north_m: float) -> tuple[float, float]:
    lat = ORIGIN_LAT + math.degrees(north_m / _EARTH_R)
    lon = ORIGIN_LON + math.degrees(east_m / (_EARTH_R * math.cos(math.radians(ORIGIN_LAT))))
    return lat, lon


def square_corners_xy(cx: float, cy: float, side: float = SQUARE_SIDE_M) -> list[tuple[float, float]]:
    h = side * 0.5
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


def all_buoy_ropes_xy() -> list[tuple[float, float]]:
    """Ping360 simülatörü için 3 karesel alanın toplam 12 köşe halatı (x, y) koordinatı."""
    out: list[tuple[float, float]] = []
    for _code, _label, (cx, cy), _rgba in GOREV1_SQUARES:
        out.extend(square_corners_xy(cx, cy))
    return out


def default_waypoints_preset() -> list[dict]:
    """Hakem arayüzü için varsayılan 3 waypoint (A, B, C) listesi."""
    out = []
    for idx, (code, label, (cx, cy), _rgba) in enumerate(GOREV1_SQUARES, start=1):
        lat, lon = enu_to_latlon(cx, cy)
        out.append(
            {
                "index": idx,
                "code": code,
                "label": label,
                "east_m": cx,
                "north_m": cy,
                "lat": round(lat, 7),
                "lon": round(lon, 7),
                "camera_on": idx in (1, 3),  # Varsayılan: WP1 Açık, WP2 Kapalı, WP3 Açık
            }
        )
    return out


def generate_gorev1_sdf() -> str:
    """TEKNOFEST 2026 Yıldızlar Görev 1 için saf SDF (harici mesh yok) 3B deniz dünyası üretir."""
    models: list[str] = []

    # Deniz tabanı (50m x 50m, z = -5.0 m)
    models.append(
        """    <model name="seabed">
      <static>true</static>
      <pose>0.0 10.0 -5.10 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><box><size>50.0 50.0 0.20</size></box></geometry></collision>
        <visual name="vis">
          <geometry><box><size>50.0 50.0 0.20</size></box></geometry>
          <material><ambient>0.12 0.28 0.34 1</ambient><diffuse>0.16 0.34 0.40 1</diffuse></material>
        </visual>
      </link>
    </model>"""
    )

    # İskele (başlangıç noktasının hemen güneyi, y = -2.4 m)
    models.append(
        """    <model name="iskele">
      <static>true</static>
      <pose>0.0 -2.4 0.15 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><box><size>5.0 2.0 0.60</size></box></geometry></collision>
        <visual name="vis">
          <geometry><box><size>5.0 2.0 0.60</size></box></geometry>
          <material><ambient>0.12 0.48 0.20 1</ambient><diffuse>0.16 0.56 0.24 1</diffuse></material>
        </visual>
      </link>
    </model>"""
    )

    # 3 Karesel alan: her biri 4 kırmızı yüzey şamandırası + 4 tabana inen halat + 4 kesikli yüzey kenarı
    rope_len = abs(SEA_FLOOR_Z) - 0.15
    rope_z = SEA_FLOOR_Z + rope_len * 0.5
    for code, _label, (cx, cy), (r, g, b, _a) in GOREV1_SQUARES:
        corners = square_corners_xy(cx, cy)
        for cidx, (bx, by) in enumerate(corners, start=1):
            models.append(
                f"""    <model name="wp_{code}_buoy_{cidx}">
      <static>true</static>
      <pose>{bx:.3f} {by:.3f} -0.05 0 0 0</pose>
      <link name="link">
        <visual name="ball">
          <geometry><sphere><radius>0.22</radius></sphere></geometry>
          <material><ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient><diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse><emissive>0.15 0.03 0.02 1</emissive></material>
        </visual>
        <visual name="rope">
          <pose>0 0 {rope_z + 0.05:.3f} 0 0 0</pose>
          <geometry><cylinder><radius>0.025</radius><length>{rope_len:.3f}</length></cylinder></geometry>
          <material><ambient>0.85 0.85 0.80 1</ambient><diffuse>0.90 0.90 0.85 1</diffuse></material>
        </visual>
      </link>
    </model>"""
            )
        # Yüzey sınır çizgileri (kamerada karesel alanın sınırını net gösterir)
        h = SQUARE_SIDE_M * 0.5
        edges = [
            ("n", cx, cy + h, SQUARE_SIDE_M, 0.04),
            ("s", cx, cy - h, SQUARE_SIDE_M, 0.04),
            ("e", cx + h, cy, 0.04, SQUARE_SIDE_M),
            ("w", cx - h, cy, 0.04, SQUARE_SIDE_M),
        ]
        for ename, ex, ey, sx, sy in edges:
            models.append(
                f"""    <model name="wp_{code}_edge_{ename}">
      <static>true</static>
      <pose>{ex:.3f} {ey:.3f} -0.02 0 0 0</pose>
      <link name="link">
        <visual name="vis">
          <geometry><box><size>{sx:.3f} {sy:.3f} 0.03</size></box></geometry>
          <material><ambient>0.95 0.92 0.15 1</ambient><diffuse>0.98 0.95 0.20 1</diffuse></material>
        </visual>
      </link>
    </model>"""
            )

    models_xml = "\n\n".join(models)
    return f"""<?xml version="1.0"?>
<sdf version="1.8">
  <world name="yildizlar_gorev1">
    <physics name="1ms" type="ignored">
      <max_step_size>0.01</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="libignition-gazebo-physics-system.so"
            name="ignition::gazebo::systems::Physics"/>
    <plugin filename="libignition-gazebo-user-commands-system.so"
            name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="libignition-gazebo-scene-broadcaster-system.so"
            name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="libignition-gazebo-buoyancy-system.so"
            name="ignition::gazebo::systems::Buoyancy">
      <uniform_fluid_density>1000</uniform_fluid_density>
    </plugin>
    <plugin filename="libignition-gazebo-sensors-system.so"
            name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre</render_engine>
    </plugin>
    <plugin filename="libignition-gazebo-imu-system.so"
            name="ignition::gazebo::systems::Imu"/>

    <scene>
      <ambient>0.62 0.72 0.80 1</ambient>
      <background>0.06 0.28 0.44 1</background>
      <shadows>false</shadows>
    </scene>

    <light type="directional" name="sea_sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 10 12 0 0 0</pose>
      <diffuse>0.95 0.97 1.0 1</diffuse>
      <specular>0.2 0.25 0.3 1</specular>
      <direction>-0.15 0.10 -0.98</direction>
    </light>

{models_xml}

    <!-- MERGENIYE BÜYÜK ROV: Başlangıçta İskele önünde, Kuzeye (+Y, yaw=pi/2) bakar -->
    <model name="mergeniye_rov">
      <pose>0.0 0.0 -0.20 0 0 1.5708</pose>
      <link name="base_link">
        <inertial>
          <mass>95.04</mass>
          <inertia>
            <ixx>2.8</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>4.2</iyy><iyz>0</iyz>
            <izz>4.6</izz>
          </inertia>
        </inertial>

        <collision name="hull_collision">
          <geometry><box><size>0.60 0.44 0.36</size></box></geometry>
        </collision>

        <visual name="hull_visual">
          <geometry><box><size>0.36 0.26 0.20</size></box></geometry>
          <material>
            <ambient>0.10 0.14 0.20 1</ambient>
            <diffuse>0.15 0.22 0.32 1</diffuse>
          </material>
        </visual>

        <sensor name="bottom_camera" type="camera">
          <pose>0.220 0.0 -0.146 0 1.0472 0</pose>
          <always_on>true</always_on>
          <update_rate>8</update_rate>
          <topic>/mergeniye_rov/bottom_camera/image</topic>
          <camera>
            <horizontal_fov>1.0472</horizontal_fov>
            <image><width>640</width><height>360</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>35.0</far></clip>
          </camera>
        </sensor>

        <sensor name="front_camera" type="camera">
          <pose>0.304 -0.013 0.144 0 0 0</pose>
          <always_on>true</always_on>
          <update_rate>8</update_rate>
          <topic>/mergeniye_rov/front_camera/image</topic>
          <camera>
            <horizontal_fov>1.22</horizontal_fov>
            <image><width>640</width><height>360</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>40.0</far></clip>
          </camera>
        </sensor>

        <sensor name="imu_sensor" type="imu">
          <pose>0.159 -0.003 -0.017 0 0 0</pose>
          <always_on>true</always_on>
          <update_rate>50</update_rate>
          <topic>/mergeniye_rov/imu</topic>
        </sensor>
      </link>

      <plugin filename="libignition-gazebo-hydrodynamics-system.so"
              name="ignition::gazebo::systems::Hydrodynamics">
        <link_name>base_link</link_name>
        <xDotU>-4.8</xDotU><yDotV>-8.0</yDotV><zDotW>-10.0</zDotW>
        <kDotP>-0.5</kDotP><mDotQ>-0.8</mDotQ><nDotR>-0.8</nDotR>
        <xUabsU>-35.0</xUabsU><xU>-12.0</xU>
        <yVabsV>-55.0</yVabsV><yV>-18.0</yV>
        <zWabsW>-65.0</zWabsW><zW>-20.0</zW>
        <kPabsP>-4.0</kPabsP><kP>-2.5</kP>
        <mQabsQ>-4.0</mQabsQ><mQ>-2.5</mQ>
        <nRabsR>-5.0</nRabsR><nR>-3.0</nR>
      </plugin>

      <plugin filename="libignition-gazebo-velocity-control-system.so"
              name="ignition::gazebo::systems::VelocityControl">
        <topic>/model/mergeniye_rov/cmd_vel</topic>
      </plugin>

      <plugin filename="libignition-gazebo-odometry-publisher-system.so"
              name="ignition::gazebo::systems::OdometryPublisher">
        <odom_frame>odom</odom_frame>
        <robot_base_frame>base_link</robot_base_frame>
        <odom_publish_frequency>30</odom_publish_frequency>
        <odom_topic>/model/mergeniye_rov/odometry</odom_topic>
        <dimensions>3</dimensions>
      </plugin>
    </model>
  </world>
</sdf>
"""
