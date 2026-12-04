"""Gazebo Fortress <-> MERGENIYE ROS 2 donanım adaptör düğümü.

Bu düğüm Gazebo'daki fiziksel ROV ile mevcut MERGENIYE ROS 2 mimarisi arasında
birebir uyumlu köprü kurar:
  - /auv/cmd_vel + /auv/set_armed + /auv/set_depth + /auv/turn_relative + /auv/estop
    -> kapalı çevrim derinlik/pusula tutma -> /gz/cmd_vel (Gazebo VelocityControl)
  - Gazebo /gz/odom -> /auv/state, /auv/depth, /auv/heading, /odom + TF2 (odom->base_link)
  - Gazebo ham kamera akışları (/camera/image_raw, /front_camera/image_raw)
    -> Foxglove için sıkıştırılmış JPEG (/compressed)
  - /sim/world_markers (MarkerArray): Havuz, şerit, sarı hedefler, kapı ve şamandıraları
    Foxglove 3B panelinde 3D ROV ile birlikte gösterir.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped, Twist
from mergen_interfaces.msg import SonarTarget, VehicleState
from mergen_interfaces.srv import SetDepth, TurnRelative
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image, NavSatFix, NavSatStatus
from std_msgs.msg import ColorRGBA, Float32
from std_srvs.srv import SetBool, Trigger
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .flight_controller import GzFlightController, quat_to_rpy_deg
from .gorev1_layout import (
    GOREV1_SQUARES,
    ORIGIN_LAT,
    ORIGIN_LON,
    SEA_FLOOR_Z,
    SQUARE_SIDE_M,
    square_corners_xy,
)
from .gorev2_layout import (
    DEFAULT_PRISM_FACES,
    FACE_COLORS_RGB,
    GATE_BAR_THICK,
    GATE_HEIGHT_M,
    GATE_POS,
    GATE_WIDTH_M,
    HOOP_POLE_RADIUS_M,
    HOOP_POS,
    HOOP_RADIUS_M,
    HOOP_TUBE_THICK,
    HOOP_YAW_DEG,
    PINGER_POS,
    PRISM_BASE_SIDE_M,
    PRISM_HEIGHT_M,
    PRISM_POS,
    SEA_FLOOR_Z as G2_FLOOR_Z,
    build_gorev2_course,
    parse_prism_config,
)
from .sea_environment import SeaDisturbanceModel, UnderwaterOpticsFilter, sea_config_for_level
from .pool_layout import (
    ANOMALY_OBJECTS,
    POOL_NAVY_BANDS,
    POOL_NAVY_TILES,
    TILE_SIZE_M,
    WORLD_OBJECTS,
    extrude_polygon_triangles,
    shape_polygon_2d,
)

_EARTH_R = 6_371_000.0


class GzVehicleAdapterNode(Node):
    def __init__(self):
        super().__init__("gz_vehicle_adapter_node")

        self.declare_parameter("publish_hz", 20.0)
        self.declare_parameter("jpeg_quality", 75)
        self.declare_parameter("auto_arm", False)
        self.declare_parameter("world_profile", "teknofest_pool")  # "teknofest_pool" | "yildizlar_gorev1" | "yildizlar_gorev2"
        self.declare_parameter("max_depth_m", 2.35)
        self.declare_parameter("origin_lat", ORIGIN_LAT)
        self.declare_parameter("origin_lon", ORIGIN_LON)
        self.declare_parameter("current_east_ms", 0.0)
        self.declare_parameter("current_north_ms", 0.0)
        self.declare_parameter("prism_config", "mavi:A,kirmizi:B,yesil:C")
        self.declare_parameter("sea_level", "calm")       # "calm" | "realistic" | "harsh"
        self.declare_parameter("sea_seed", 0)
        self.declare_parameter("randomize_course", False)
        self.declare_parameter("hil_cmd_file", "/ros2_ws/.hil_cmd.json")

        self._profile = str(self.get_parameter("world_profile").value)
        self._origin_lat = float(self.get_parameter("origin_lat").value)
        self._origin_lon = float(self.get_parameter("origin_lon").value)
        self._cur_e = float(self.get_parameter("current_east_ms").value)
        self._cur_n = float(self.get_parameter("current_north_ms").value)
        self._sea_level = str(self.get_parameter("sea_level").value)
        self._sea_seed = int(self.get_parameter("sea_seed").value)
        self._randomize = bool(self.get_parameter("randomize_course").value)
        self._hil_cmd_file = str(self.get_parameter("hil_cmd_file").value).strip()
        self._hil_seq = 0

        g2_variant = "2.2" if self._profile == "yildizlar_gorev2_2" else "2.1"
        self._g2_course = build_gorev2_course(
            variant=g2_variant,
            sea_level=self._sea_level,
            seed=self._sea_seed,
            prism_config=str(self.get_parameter("prism_config").value),
            randomize=self._randomize,
        )
        self._g2_faces = self._g2_course.prism_faces
        sea_cfg = (
            self._g2_course.sea_cfg
            if self._profile in ("yildizlar_gorev2", "yildizlar_gorev2_2")
            else sea_config_for_level(self._sea_level, seed=self._sea_seed)
        )
        self._sea_optics = UnderwaterOpticsFilter(sea_cfg, seed=self._sea_seed)
        self._sea_disturb = SeaDisturbanceModel(sea_cfg, seed=self._sea_seed)
        self._last_timer_s = 0.0
        self._ping_pulse_phase = 0

        self._ctrl = GzFlightController(max_depth_m=float(self.get_parameter("max_depth_m").value))
        if self._profile == "yildizlar_gorev1":
            self._ctrl.depth_m = 0.20
            self._ctrl.target_depth_m = 0.20
        elif self._profile in ("yildizlar_gorev2", "yildizlar_gorev2_2"):
            self._ctrl.depth_m = 0.40
            self._ctrl.target_depth_m = 0.40
        if bool(self.get_parameter("auto_arm").value):
            self._ctrl.set_armed(True)
        self._jpeg_q = int(self.get_parameter("jpeg_quality").value)
        self._last_odom: Odometry | None = None
        self._roll_deg = 0.0
        self._pitch_deg = 0.0
        self._yaw_enu_rad = math.pi / 2.0 if self._profile == "yildizlar_gorev1" else 0.0
        self._trail: list[tuple[float, float, float]] = []

        self._pub_gz_cmd = self.create_publisher(Twist, "/gz/cmd_vel", 10)
        self._pub_state = self.create_publisher(VehicleState, "/auv/state", 10)
        self._pub_depth = self.create_publisher(Float32, "/auv/depth", 10)
        self._pub_heading = self.create_publisher(Float32, "/auv/heading", 10)
        self._pub_gps = self.create_publisher(NavSatFix, "/auv/gps", 10)
        self._pub_pinger = self.create_publisher(SonarTarget, "/acoustic/pinger", 10)
        self._pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self._pub_markers = self.create_publisher(MarkerArray, "/sim/world_markers", 2)
        self._pub_bottom_comp = self.create_publisher(CompressedImage, "/camera/image_raw/compressed", 5)
        self._pub_bottom_sea = self.create_publisher(Image, "/camera/image_sea", 5)
        self._pub_front_comp = self.create_publisher(CompressedImage, "/front_camera/image_raw/compressed", 5)
        self._pub_front_sea = self.create_publisher(Image, "/front_camera/image_sea", 5)
        self._tf_br = TransformBroadcaster(self)

        self.create_subscription(Twist, "/auv/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Odometry, "/gz/odom", self._on_gz_odom, 10)
        self.create_subscription(Image, "/camera/image_raw", self._on_bottom_img, 5)
        self.create_subscription(Image, "/front_camera/image_raw", self._on_front_img, 5)

        self.create_service(SetBool, "/auv/set_armed", self._srv_arm)
        self.create_service(Trigger, "/auv/estop", self._srv_estop)
        self.create_service(Trigger, "/auv/stop", self._srv_stop)
        self.create_service(Trigger, "/auv/calibrate_depth", self._srv_cal_depth)
        self.create_service(SetDepth, "/auv/set_depth", self._srv_depth)
        self.create_service(TurnRelative, "/auv/turn_relative", self._srv_turn)

        hz = max(1.0, float(self.get_parameter("publish_hz").value))
        self.create_timer(1.0 / hz, self._on_timer)
        self.create_timer(1.0, self._publish_world_markers)
        if self._profile in ("yildizlar_gorev2", "yildizlar_gorev2_2"):
            # ULB-362C/45 Pinger: tam 1 PPS (saniyede 1 kez 45 kHz darbe kerterizi!)
            self.create_timer(1.0, self._publish_pinger_pulse)
        self.get_logger().info(
            f"gz_vehicle_adapter_node hazır (profile={self._profile}, sea={sea_cfg.level}, "
            f"seed={self._sea_seed}, randomize={self._randomize}, "
            f"akinti={sea_cfg.current_speed_ms:.2f}m/s@{sea_cfg.current_dir_deg:.0f}deg, "
            f"kaya={len(self._g2_course.rocks)}, yosun={len(self._g2_course.seaweeds)})"
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._ctrl.set_cmd(
            msg.linear.x, msg.linear.y, msg.linear.z, msg.angular.z, self._now_s()
        )

    def _on_gz_odom(self, msg: Odometry) -> None:
        first_odom = self._last_odom is None
        self._last_odom = msg
        q = msg.pose.pose.orientation
        roll, pitch, yaw_enu = quat_to_rpy_deg(q.x, q.y, q.z, q.w)
        self._roll_deg = roll
        self._pitch_deg = -pitch
        self._yaw_enu_rad = math.radians(yaw_enu)
        if self._profile in ("yildizlar_gorev1", "yildizlar_gorev2", "yildizlar_gorev2_2"):
            # ENU (+X Doğu, +Y Kuzey) -> gerçek pusula (0°=Kuzey, 90°=Doğu)
            self._ctrl.yaw_compass_deg = (90.0 - yaw_enu) % 360.0
        else:
            self._ctrl.yaw_compass_deg = (-yaw_enu) % 360.0
        if first_odom:
            self._ctrl.target_yaw_deg = self._ctrl.yaw_compass_deg
        self._ctrl.depth_m = max(0.0, -float(msg.pose.pose.position.z))
        p = msg.pose.pose.position
        if not self._trail or math.hypot(p.x - self._trail[-1][0], p.y - self._trail[-1][1]) >= 0.25:
            self._trail.append((float(p.x), float(p.y), float(p.z)))
            if len(self._trail) > 600:
                self._trail = self._trail[-600:]

    def _compress_and_pub(self, msg: Image, pub, frame_id: str) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        expected = msg.height * msg.width * 3
        if msg.width == 0 or msg.height == 0 or len(msg.data) < expected:
            return
        img = np.frombuffer(msg.data[:expected], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_q])
        if ok:
            c = CompressedImage()
            c.header = msg.header
            c.header.frame_id = frame_id
            c.format = "jpeg"
            c.data = buf.tobytes()
            pub.publish(c)

    def _process_sea_camera(self, msg: Image, pub_sea, pub_comp, frame_id: str) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        expected = msg.height * msg.width * 3
        if msg.width == 0 or msg.height == 0 or len(msg.data) < expected:
            return
        img = np.frombuffer(msg.data[:expected], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # Madde 1: Gerçek deniz bulanıklığı, kırmızı sönümleme, caustics ve marine snow
        img = self._sea_optics.apply(img, self._now_s())

        sea_msg = Image()
        sea_msg.header = msg.header
        sea_msg.header.frame_id = frame_id
        sea_msg.height = img.shape[0]
        sea_msg.width = img.shape[1]
        sea_msg.encoding = "bgr8"
        sea_msg.step = img.shape[1] * 3
        sea_msg.data = img.tobytes()
        pub_sea.publish(sea_msg)

        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_q])
        if ok:
            c = CompressedImage()
            c.header = msg.header
            c.header.frame_id = frame_id
            c.format = "jpeg"
            c.data = buf.tobytes()
            pub_comp.publish(c)

    def _on_bottom_img(self, msg: Image) -> None:
        self._process_sea_camera(msg, self._pub_bottom_sea, self._pub_bottom_comp, "bottom_camera_link")

    def _on_front_img(self, msg: Image) -> None:
        self._process_sea_camera(msg, self._pub_front_sea, self._pub_front_comp, "front_camera_link")

    def _srv_arm(self, req: SetBool.Request, res: SetBool.Response):
        res.success, res.message = self._ctrl.set_armed(req.data)
        self.get_logger().info(res.message)
        return res

    def _srv_estop(self, _req: Trigger.Request, res: Trigger.Response):
        res.success, res.message = self._ctrl.estop()
        self.get_logger().warn(res.message)
        return res

    def _srv_stop(self, _req: Trigger.Request, res: Trigger.Response):
        res.success, res.message = self._ctrl.stop_motion()
        return res

    def _srv_cal_depth(self, _req: Trigger.Request, res: Trigger.Response):
        res.success = True
        res.message = "Gazebo derinlik referansı su yüzeyi (z=0)"
        return res

    def _srv_depth(self, req: SetDepth.Request, res: SetDepth.Response):
        res.success, res.message = self._ctrl.set_depth(req.depth_m)
        self.get_logger().info(res.message)
        return res

    def _srv_turn(self, req: TurnRelative.Request, res: TurnRelative.Response):
        res.success, res.message = self._ctrl.turn_relative(req.delta_deg)
        self.get_logger().info(res.message)
        return res

    def _write_hil_cmd(
        self,
        surge: float,
        sway: float,
        heave: float,
        yaw_rate: float,
        armed: bool,
        estop: bool,
        efforts: list[float],
    ) -> None:
        if not self._hil_cmd_file:
            return
        self._hil_seq += 1
        payload = {
            "seq": self._hil_seq,
            "wall_ts": time.time(),
            "profile": self._profile,
            "armed": bool(armed),
            "estop": bool(estop),
            "surge": round(max(-1.0, min(1.0, float(surge))), 4),
            "sway": round(max(-1.0, min(1.0, float(sway))), 4),
            "heave": round(max(-1.0, min(1.0, float(heave))), 4),
            "yaw_rate": round(max(-1.0, min(1.0, float(yaw_rate))), 4),
            "depth_m": round(float(self._ctrl.depth_m), 3),
            "target_depth_m": round(float(self._ctrl.target_depth_m), 3),
            "yaw_deg": round(float(self._ctrl.yaw_compass_deg), 2),
            "target_yaw_deg": round(float(self._ctrl.target_yaw_deg), 2),
            "efforts": [round(float(v), 3) for v in efforts],
        }
        tmp_path = f"{self._hil_cmd_file}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp_path, self._hil_cmd_file)
        except OSError:
            pass

    def publish_hil_stop(self) -> None:
        self._write_hil_cmd(0.0, 0.0, 0.0, 0.0, False, True, [0.0] * 8)

    def _on_timer(self) -> None:
        now_s = self._now_s()
        dt = max(0.01, min(0.2, now_s - self._last_timer_s)) if self._last_timer_s > 0.0 else 0.05
        self._last_timer_s = now_s
        vx, vy, vz, wz, efforts = self._ctrl.compute(now_s)
        # Gerçek Cube Orange HIL köprüsü için deniz bozucusu eklenmeden önceki temiz kontrolcü komutları (-1..+1)
        self._write_hil_cmd(
            surge=vx / max(1e-3, self._ctrl.max_surge_ms),
            sway=vy / max(1e-3, self._ctrl.max_sway_ms),
            heave=vz / max(1e-3, self._ctrl.max_heave_ms),
            yaw_rate=wz / max(1e-3, self._ctrl.max_yaw_rads),
            armed=self._ctrl.armed,
            estop=self._ctrl.estop_active,
            efforts=efforts,
        )
        # Gerçekçi su altı deniz akıntısı + dalga salınımı + türbülans (Madde 2)
        if self._ctrl.armed and not self._ctrl.estop_active and self._last_odom is not None:
            ve, vn, dvz, dwz = self._sea_disturb.sample_world_disturbance(now_s, dt, self._ctrl.depth_m)
            ve += self._cur_e
            vn += self._cur_n
            if abs(ve) > 1e-4 or abs(vn) > 1e-4 or abs(dvz) > 1e-4 or abs(dwz) > 1e-4:
                dvx, dvy, dvz, dwz = self._sea_disturb.world_to_body(ve, vn, dvz, dwz, self._yaw_enu_rad)
                vx += dvx
                vy += dvy
                vz += dvz
                wz += dwz
        gz_cmd = Twist()
        gz_cmd.linear.x = float(vx)
        gz_cmd.linear.y = float(vy)
        gz_cmd.linear.z = float(vz)
        gz_cmd.angular.z = float(wz)
        self._pub_gz_cmd.publish(gz_cmd)

        stamp = self.get_clock().now().to_msg()
        # Yalnızca su yüzeyinde (<0.35 m) çalışan gerçekçi GPS yayını (su altında sinyal kesilir!)
        gps = NavSatFix()
        gps.header.stamp = stamp
        gps.header.frame_id = "base_link"
        if self._last_odom is not None and self._ctrl.depth_m < 0.35:
            p = self._last_odom.pose.pose.position
            gps.status.status = NavSatStatus.STATUS_FIX
            gps.latitude = self._origin_lat + math.degrees(float(p.y) / _EARTH_R)
            gps.longitude = self._origin_lon + math.degrees(
                float(p.x) / (_EARTH_R * math.cos(math.radians(self._origin_lat)))
            )
            gps.altitude = float(p.z)
        else:
            gps.status.status = NavSatStatus.STATUS_NO_FIX
        self._pub_gps.publish(gps)
        state = VehicleState()
        state.header.stamp = stamp
        state.header.frame_id = "base_link"
        state.armed = self._ctrl.armed
        state.estop_active = self._ctrl.estop_active
        state.active_control_source = (
            "estop" if self._ctrl.estop_active else ("active" if self._ctrl.armed else "idle")
        )
        state.driver_name = "gazebo_fortress"
        state.roll_deg = float(self._roll_deg)
        state.pitch_deg = float(self._pitch_deg)
        state.yaw_deg = float(self._ctrl.yaw_compass_deg)
        state.depth_m = float(self._ctrl.depth_m)
        state.target_depth_m = float(self._ctrl.target_depth_m)
        state.target_yaw_deg = float(self._ctrl.target_yaw_deg)
        state.thruster_efforts = [float(v) for v in efforts]
        state.battery_voltage = 16.2
        self._pub_state.publish(state)

        self._pub_depth.publish(Float32(data=float(self._ctrl.depth_m)))
        self._pub_heading.publish(Float32(data=float(self._ctrl.yaw_compass_deg)))

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"

        if self._last_odom is not None:
            odom.pose = self._last_odom.pose
            odom.twist = self._last_odom.twist
            p = self._last_odom.pose.pose.position
            q = self._last_odom.pose.pose.orientation
            tf_msg.transform.translation.x = p.x
            tf_msg.transform.translation.y = p.y
            tf_msg.transform.translation.z = p.z
            tf_msg.transform.rotation = q
        else:
            odom.pose.pose.position.z = -1.2
            odom.pose.pose.orientation.w = 1.0
            tf_msg.transform.translation.z = -1.2
            tf_msg.transform.rotation.w = 1.0

        self._pub_odom.publish(odom)
        self._tf_br.sendTransform(tf_msg)

    def _publish_pinger_pulse(self) -> None:
        """Sanal 45 kHz 1 PPS pasif hidrofon TDOA kerteriz yayını (+-2.5° gerçekçi gürültü)."""
        if self._last_odom is None:
            return
        p = self._last_odom.pose.pose.position
        ping_pos = self._g2_course.pinger_pos
        dx = ping_pos[0] - float(p.x)
        dy = ping_pos[1] - float(p.y)
        dist = math.hypot(dx, dy)
        # ENU dünya yön açısı -> gerçek pusula açısı
        bearing_compass = math.degrees(math.atan2(dx, dy)) % 360.0
        rel_cw = ((bearing_compass - self._ctrl.yaw_compass_deg + 180.0) % 360.0) - 180.0
        noisy_rel = ((rel_cw + random.gauss(0.0, 2.5) + 180.0) % 360.0) - 180.0

        msg = SonarTarget()
        msg.bearing_deg = float(noisy_rel)
        msg.range_m = 0.0  # Pasif TDOA mesafe vermez, yalnızca yön açısı!
        msg.intensity = int(max(40, min(255, 255 - dist * 10.0)))
        self._pub_pinger.publish(msg)
        self._ping_pulse_phase = (self._ping_pulse_phase + 1) % 3

    def _publish_world_markers(self) -> None:
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        if self._profile == "yildizlar_gorev1":
            self._append_gorev1_markers(arr, stamp)
            self._pub_markers.publish(arr)
            return
        if self._profile in ("yildizlar_gorev2", "yildizlar_gorev2_2"):
            self._append_gorev2_markers(arr, stamp, is_hoop=(self._profile == "yildizlar_gorev2_2"))
            self._pub_markers.publish(arr)
            return
        type_map = {
            "box": Marker.CUBE,
            "cylinder": Marker.CYLINDER,
            "sphere": Marker.SPHERE,
        }
        for idx, (name, kind, pos, scale, rgba) in enumerate(WORLD_OBJECTS):
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "odom"
            m.ns = "teknofest_pool"
            m.id = idx
            m.type = type_map[kind]
            m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2])
            m.pose.orientation.w = 1.0
            m.scale.x = float(scale[0])
            m.scale.y = float(scale[1])
            m.scale.z = float(scale[2])
            m.color.r = float(rgba[0])
            m.color.g = float(rgba[1])
            m.color.b = float(rgba[2])
            m.color.a = float(rgba[3])
            arr.markers.append(m)

        # Sarı anomali şekilleri (gerçek 3B çokgen ağ olarak Foxglove 3B sahnesinde görünür)
        base_id = len(WORLD_OBJECTS) + 10
        for aidx, (_name, shape, pos, radius, thickness, yaw, rgba) in enumerate(ANOMALY_OBJECTS):
            tris = extrude_polygon_triangles(shape_polygon_2d(shape, radius), thickness)
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "odom"
            m.ns = "teknofest_anomalies"
            m.id = base_id + aidx
            m.type = Marker.TRIANGLE_LIST
            m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2])
            m.pose.orientation.z = math.sin(float(yaw) * 0.5)
            m.pose.orientation.w = math.cos(float(yaw) * 0.5)
            m.scale.x = 1.0
            m.scale.y = 1.0
            m.scale.z = 1.0
            m.color.r = float(rgba[0])
            m.color.g = float(rgba[1])
            m.color.b = float(rgba[2])
            m.color.a = float(rgba[3])
            pts = []
            for v0, v1, v2 in tris:
                for vx, vy, vz in (v0, v1, v2):
                    pt = Point()
                    pt.x = float(vx)
                    pt.y = float(vy)
                    pt.z = float(vz)
                    pts.append(pt)
            m.points = pts
            arr.markers.append(m)

        # Havuz dibi lacivert fayans mozaikleri (tek hızlı CUBE_LIST işaretçisi)
        tile_m = Marker()
        tile_m.header.stamp = stamp
        tile_m.header.frame_id = "odom"
        tile_m.ns = "pool_navy_tiles"
        tile_m.id = 0
        tile_m.type = Marker.CUBE_LIST
        tile_m.action = Marker.ADD
        tile_m.pose.orientation.w = 1.0
        tile_m.scale.x = float(TILE_SIZE_M)
        tile_m.scale.y = float(TILE_SIZE_M)
        tile_m.scale.z = 0.002
        for (tx, ty, tz), (r, g, b, a) in POOL_NAVY_TILES:
            pt = Point()
            pt.x, pt.y, pt.z = float(tx), float(ty), float(tz)
            tile_m.points.append(pt)
            col = ColorRGBA()
            col.r, col.g, col.b, col.a = float(r), float(g), float(b), float(a)
            tile_m.colors.append(col)
        arr.markers.append(tile_m)

        # Koyu lacivert havuz kulvar fayans bantları
        for bidx, (_bname, pos, scale, rgba) in enumerate(POOL_NAVY_BANDS):
            bm = Marker()
            bm.header.stamp = stamp
            bm.header.frame_id = "odom"
            bm.ns = "pool_navy_tiles"
            bm.id = 10 + bidx
            bm.type = Marker.CUBE
            bm.action = Marker.ADD
            bm.pose.position.x = float(pos[0])
            bm.pose.position.y = float(pos[1])
            bm.pose.position.z = float(pos[2])
            bm.pose.orientation.w = 1.0
            bm.scale.x = float(scale[0])
            bm.scale.y = float(scale[1])
            bm.scale.z = float(scale[2])
            bm.color.r = float(rgba[0])
            bm.color.g = float(rgba[1])
            bm.color.b = float(rgba[2])
            bm.color.a = float(rgba[3])
            arr.markers.append(bm)

        self._pub_markers.publish(arr)

    def _append_gorev1_markers(self, arr: MarkerArray, stamp) -> None:
        mid = 0
        # Deniz tabanı + İskele
        for pos, scale, rgba in (
            ((0.0, 10.0, -5.05), (44.0, 44.0, 0.10), (0.10, 0.25, 0.34, 0.45)),
            ((0.0, -2.4, 0.15), (5.0, 2.0, 0.60), (0.14, 0.56, 0.24, 0.95)),
        ):
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "odom"
            m.ns = "yildizlar_g1"
            m.id = mid
            mid += 1
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)

        # 3 karesel alan: 4 kırmızı köşe şamandırası + 4 halat + sarı kenar çizgisi + etiket
        rope_len = abs(SEA_FLOOR_Z) - 0.10
        rope_z = SEA_FLOOR_Z + rope_len * 0.5
        for code, label, (cx, cy), rgba in GOREV1_SQUARES:
            corners = square_corners_xy(cx, cy)
            for bx, by in corners:
                bm = Marker()
                bm.header.stamp = stamp
                bm.header.frame_id = "odom"
                bm.ns = "yildizlar_g1"
                bm.id = mid
                mid += 1
                bm.type = Marker.SPHERE
                bm.action = Marker.ADD
                bm.pose.position.x, bm.pose.position.y, bm.pose.position.z = bx, by, -0.05
                bm.pose.orientation.w = 1.0
                bm.scale.x = bm.scale.y = bm.scale.z = 0.44
                bm.color.r, bm.color.g, bm.color.b, bm.color.a = rgba
                arr.markers.append(bm)

                rm = Marker()
                rm.header.stamp = stamp
                rm.header.frame_id = "odom"
                rm.ns = "yildizlar_g1"
                rm.id = mid
                mid += 1
                rm.type = Marker.CYLINDER
                rm.action = Marker.ADD
                rm.pose.position.x, rm.pose.position.y, rm.pose.position.z = bx, by, rope_z
                rm.pose.orientation.w = 1.0
                rm.scale.x = rm.scale.y = 0.06
                rm.scale.z = rope_len
                rm.color.r, rm.color.g, rm.color.b, rm.color.a = 0.85, 0.88, 0.85, 0.85
                arr.markers.append(rm)

            # Kare sınır çizgisi (su yüzeyinde)
            lm = Marker()
            lm.header.stamp = stamp
            lm.header.frame_id = "odom"
            lm.ns = "yildizlar_g1"
            lm.id = mid
            mid += 1
            lm.type = Marker.LINE_STRIP
            lm.action = Marker.ADD
            lm.pose.orientation.w = 1.0
            lm.scale.x = 0.08
            lm.color.r, lm.color.g, lm.color.b, lm.color.a = 0.98, 0.92, 0.15, 0.95
            for bx, by in corners + [corners[0]]:
                pt = Point()
                pt.x, pt.y, pt.z = float(bx), float(by), 0.0
                lm.points.append(pt)
            arr.markers.append(lm)

            # Yüzer alan etiketi
            tm = Marker()
            tm.header.stamp = stamp
            tm.header.frame_id = "odom"
            tm.ns = "yildizlar_g1"
            tm.id = mid
            mid += 1
            tm.type = Marker.TEXT_VIEW_FACING
            tm.action = Marker.ADD
            tm.pose.position.x, tm.pose.position.y, tm.pose.position.z = cx, cy, 0.85
            tm.pose.orientation.w = 1.0
            tm.scale.z = 0.65
            tm.color.r, tm.color.g, tm.color.b, tm.color.a = 1.0, 1.0, 1.0, 1.0
            tm.text = label
            arr.markers.append(tm)

        # Aracın 3B iz çizgisi (su altında mavi, su yüzeyinde parlak yeşil!)
        if len(self._trail) >= 2:
            tr = Marker()
            tr.header.stamp = stamp
            tr.header.frame_id = "odom"
            tr.ns = "yildizlar_g1_trail"
            tr.id = 0
            tr.type = Marker.LINE_STRIP
            tr.action = Marker.ADD
            tr.pose.orientation.w = 1.0
            tr.scale.x = 0.10
            for px, py, pz in self._trail:
                pt = Point()
                pt.x, pt.y, pt.z = px, py, pz
                tr.points.append(pt)
                col = ColorRGBA()
                if pz > -0.35:
                    col.r, col.g, col.b, col.a = 0.15, 1.0, 0.35, 1.0  # Yüzeyde yeşil
                else:
                    col.r, col.g, col.b, col.a = 0.15, 0.82, 1.0, 0.95  # Su altında camgöbeği
                tr.colors.append(col)
            arr.markers.append(tr)

    def _append_gorev2_markers(self, arr: MarkerArray, stamp, is_hoop: bool = False) -> None:
        mid = 0
        crs = self._g2_course
        gx, gy, gz = crs.gate_pos
        gyaw = math.radians(crs.gate_yaw_deg)
        cgy, sgy = math.cos(gyaw), math.sin(gyaw)
        hw, hh, bt = GATE_WIDTH_M * 0.5, GATE_HEIGHT_M * 0.5, GATE_BAR_THICK

        def add_box(pos, scale, rgba, yaw_rad: float = 0.0):
            nonlocal mid
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "odom"
            m.ns = "yildizlar_g2"
            m.id = mid
            mid += 1
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
            m.pose.orientation.z = math.sin(yaw_rad * 0.5)
            m.pose.orientation.w = math.cos(yaw_rad * 0.5)
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)

        # Deniz tabanı + eğimli kum tepeleri + koyu kayalar + yeşil yosunlar (Madde 4)
        add_box((8.0, 2.0, G2_FLOOR_Z - 0.05), (36.0, 26.0, 0.10), (0.24, 0.42, 0.46, 0.45))
        for mx, my, mz, sx, sy, sz, _rr, _rp, ry in crs.mounds:
            add_box((mx, my, mz), (sx, sy, sz), (0.22, 0.33, 0.35, 0.72), ry)
        for rx, ry, rz, sx, sy, sz, yaw in crs.rocks:
            add_box((rx, ry, rz), (sx, sy, sz), (0.07, 0.12, 0.15, 0.96), yaw)
        for wx, wy, wz, wh, yaw in crs.seaweeds:
            add_box((wx, wy, wz + wh * 0.5), (0.14, 0.16, wh), (0.08, 0.52, 0.16, 0.90), yaw)

        # Doğrudan tabana oturan koyu lacivert-petrol kapalı kapı çerçevesi (dönüşlü!)
        navy_frame = (0.04, 0.22, 0.30, 1.0)
        add_box((gx - hw * sgy, gy + hw * cgy, gz), (bt, bt, GATE_HEIGHT_M + bt), navy_frame, gyaw)
        add_box((gx + hw * sgy, gy - hw * cgy, gz), (bt, bt, GATE_HEIGHT_M + bt), navy_frame, gyaw)
        add_box((gx, gy, gz + hh), (bt, GATE_WIDTH_M + bt, bt), navy_frame, gyaw)
        add_box((gx, gy, gz - hh + bt * 0.5), (bt, GATE_WIDTH_M + bt, bt), navy_frame, gyaw)

        # Pinger silindiri + 45 kHz akustik halka
        ppos = crs.pinger_pos
        pm = Marker()
        pm.header.stamp = stamp
        pm.header.frame_id = "odom"
        pm.ns = "yildizlar_g2"
        pm.id = mid
        mid += 1
        pm.type = Marker.CYLINDER
        pm.action = Marker.ADD
        pm.pose.position.x, pm.pose.position.y, pm.pose.position.z = ppos
        pm.pose.orientation.w = 1.0
        pm.scale.x = pm.scale.y = 0.22
        pm.scale.z = 0.42
        pm.color.r, pm.color.g, pm.color.b, pm.color.a = 0.05, 0.58, 0.82, 1.0
        arr.markers.append(pm)

        ring = Marker()
        ring.header.stamp = stamp
        ring.header.frame_id = "odom"
        ring.ns = "yildizlar_g2"
        ring.id = mid
        mid += 1
        ring.type = Marker.LINE_STRIP
        ring.action = Marker.ADD
        ring.pose.orientation.w = 1.0
        ring.scale.x = 0.05
        ring.color.r, ring.color.g, ring.color.b, ring.color.a = 0.15, 0.90, 1.0, 0.75
        ring_r = 0.55 + self._ping_pulse_phase * 0.55
        for k in range(25):
            a = 2.0 * math.pi * k / 24.0
            pt = Point()
            pt.x = ppos[0] + ring_r * math.cos(a)
            pt.y = ppos[1] + ring_r * math.sin(a)
            pt.z = ppos[2]
            ring.points.append(pt)
        arr.markers.append(ring)

        if is_hoop:
            # 2. HEDEF (Seçmeli 2): Siyah dikey direk + Yeşil dairesel geçiş halkası (Sayfa 19)
            hx, hy, hz = crs.hoop_pos
            pole_top = hz - HOOP_RADIUS_M
            pole_len = max(0.20, pole_top - G2_FLOOR_Z)
            pole = Marker()
            pole.header.stamp = stamp
            pole.header.frame_id = "odom"
            pole.ns = "yildizlar_g2"
            pole.id = mid
            mid += 1
            pole.type = Marker.CYLINDER
            pole.action = Marker.ADD
            pole.pose.position.x, pole.pose.position.y, pole.pose.position.z = hx, hy, G2_FLOOR_Z + pole_len * 0.5
            pole.pose.orientation.w = 1.0
            pole.scale.x = pole.scale.y = HOOP_POLE_RADIUS_M * 2.0
            pole.scale.z = pole_len
            pole.color.r, pole.color.g, pole.color.b, pole.color.a = 0.08, 0.08, 0.09, 1.0
            arr.markers.append(pole)

            hoop_ring = Marker()
            hoop_ring.header.stamp = stamp
            hoop_ring.header.frame_id = "odom"
            hoop_ring.ns = "yildizlar_g2"
            hoop_ring.id = mid
            mid += 1
            hoop_ring.type = Marker.LINE_STRIP
            hoop_ring.action = Marker.ADD
            hoop_ring.pose.orientation.w = 1.0
            hoop_ring.scale.x = HOOP_TUBE_THICK
            hoop_ring.color.r, hoop_ring.color.g, hoop_ring.color.b, hoop_ring.color.a = 0.08, 0.85, 0.25, 1.0
            hyaw = math.radians(crs.hoop_yaw_deg)
            sh, ch = math.sin(hyaw), math.cos(hyaw)
            for k in range(37):
                a = 2.0 * math.pi * k / 36.0
                ly = HOOP_RADIUS_M * math.cos(a)
                pt = Point()
                pt.x = hx - ly * sh
                pt.y = hy + ly * ch
                pt.z = hz + HOOP_RADIUS_M * math.sin(a)
                hoop_ring.points.append(pt)
            arr.markers.append(hoop_ring)
        else:
            # 3B Eşkenar Üçgen Piramit / Prizma (3 renkli üçgen yüz + yüzer harf etiketleri)
            prx, pry, prz = crs.prism_pos
            r_in = PRISM_BASE_SIDE_M / (2.0 * math.sqrt(3.0))
            apex = (prx, pry, prz + PRISM_HEIGHT_M)
            for norm_deg, cname, let in crs.prism_faces:
                rad = math.radians(norm_deg + crs.prism_yaw_deg)
                nx, ny = math.cos(rad), math.sin(rad)
                tx, ty = -ny, nx
                cx = prx + r_in * nx
                cy = pry + r_in * ny
                v1 = (cx - 0.5 * PRISM_BASE_SIDE_M * tx, cy - 0.5 * PRISM_BASE_SIDE_M * ty, prz)
                v2 = (cx + 0.5 * PRISM_BASE_SIDE_M * tx, cy + 0.5 * PRISM_BASE_SIDE_M * ty, prz)
                r, g, b = FACE_COLORS_RGB[cname]
                fm = Marker()
                fm.header.stamp = stamp
                fm.header.frame_id = "odom"
                fm.ns = "yildizlar_g2"
                fm.id = mid
                mid += 1
                fm.type = Marker.TRIANGLE_LIST
                fm.action = Marker.ADD
                fm.pose.orientation.w = 1.0
                fm.scale.x = fm.scale.y = fm.scale.z = 1.0
                fm.color.r, fm.color.g, fm.color.b, fm.color.a = r, g, b, 0.96
                for vx, vy, vz in (v1, v2, apex):
                    pt = Point()
                    pt.x, pt.y, pt.z = vx, vy, vz
                    fm.points.append(pt)
                arr.markers.append(fm)

                tm = Marker()
                tm.header.stamp = stamp
                tm.header.frame_id = "odom"
                tm.ns = "yildizlar_g2"
                tm.id = mid
                mid += 1
                tm.type = Marker.TEXT_VIEW_FACING
                tm.action = Marker.ADD
                tm.pose.position.x = prx + (r_in + 0.18) * nx
                tm.pose.position.y = pry + (r_in + 0.18) * ny
                tm.pose.position.z = prz + PRISM_HEIGHT_M * 0.42
                tm.pose.orientation.w = 1.0
                tm.scale.z = 0.36
                tm.color.r = tm.color.g = tm.color.b = tm.color.a = 1.0
                tm.text = let
                arr.markers.append(tm)

        # Aracın 3B izi
        if len(self._trail) >= 2:
            tr = Marker()
            tr.header.stamp = stamp
            tr.header.frame_id = "odom"
            tr.ns = "yildizlar_g2_trail"
            tr.id = 0
            tr.type = Marker.LINE_STRIP
            tr.action = Marker.ADD
            tr.pose.orientation.w = 1.0
            tr.scale.x = 0.08
            tr.color.r, tr.color.g, tr.color.b, tr.color.a = 0.20, 0.92, 1.0, 0.95
            for px, py, pz in self._trail:
                pt = Point()
                pt.x, pt.y, pt.z = px, py, pz
                tr.points.append(pt)
            arr.markers.append(tr)


def main(args=None):
    rclpy.init(args=args)
    node = GzVehicleAdapterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_hil_stop()
        node.destroy_node()
        rclpy.shutdown()
