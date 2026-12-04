"""Merkezi Görev Yöneticisi ROS 2 düğümü.

`/mission/set` servisi ile aktif otonom görevi seçer:
  - `idle`             : otonom kapalı (yalnız manuel kontrol)
  - `lane_patrol`      : havuz kulvar şeridi gidiş-dönüş devriyesi
  - `red_black_track`  : 5 köşeli kırmızı-siyah şerit parkuru
  - `open_water_buoy`  : Ping360 + Dead Reckoning açık su şamandıra görevi
  - `yildizlar_g1`     : TEKNOFEST 2026 Yıldızlar Görev 1 (3 waypoint + koşullu kamera)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from mergen_interfaces.msg import LaneState, SonarTarget, SonarTargetArray, VehicleState
from mergen_interfaces.srv import SetDepth, SetMission, TurnRelative
from mergen_navigation.dead_reckoning import konum_kaydir
from mergen_sensors.ping360_core import Hedef
from rclpy.node import Node
from sensor_msgs.msg import Image, NavSatFix, NavSatStatus
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from .gorev1_fsm import Gorev1Config, Gorev1MissionFSM, WaypointTask
from .gorev2_fsm import (
    Gorev22Config,
    Gorev22MissionFSM,
    Gorev22Observation,
    Gorev2Config,
    Gorev2MissionFSM,
    Gorev2Observation,
)
from .lane_mission_fsm import LaneMissionConfig, LaneMissionFSM, LaneObservation
from .open_water_fsm import GorevPlani, OpenWaterMissionFSM


class _RosOpenWaterAdapter:
    def __init__(self, node: "MissionManagerNode"):
        self._node = node
        self.surge = 0.0
        self.yaw_rate = 0.0

    def pusula_derece(self) -> float:
        return float(self._node.vehicle_state.yaw_deg) if self._node.vehicle_state else 0.0

    def derinlik_m(self) -> float:
        return float(self._node.vehicle_state.depth_m) if self._node.vehicle_state else 0.0

    def sur(self, ileri: float, donus_cw: float) -> None:
        self.surge = float(ileri)
        self.yaw_rate = -float(donus_cw)

    def derinlik_ayarla(self, m: float) -> None:
        self._node.call_set_depth(m)

    def motor_kes(self) -> None:
        self.surge = 0.0
        self.yaw_rate = 0.0
        self._node.call_disarm()


class MissionManagerNode(Node):
    def __init__(self):
        super().__init__("mission_manager_node")

        self.declare_parameter("initial_mission", "idle")
        self.declare_parameter("tick_hz", 10.0)
        self.declare_parameter("cruise_depth_m", 1.2)
        self.declare_parameter("expected_corners", 5)
        self.declare_parameter("expected_corner_dirs", [1, -1, -1, 1, 1])
        self.declare_parameter("origin_lat", 40.720000)
        self.declare_parameter("origin_lon", 29.820000)
        self.declare_parameter("photo_dir", "/ros2_ws/gorev1_fotograflar")

        self._mission = str(self.get_parameter("initial_mission").value)
        self._photo_dir = Path(str(self.get_parameter("photo_dir").value)).expanduser()
        self.vehicle_state: VehicleState | None = None
        self._lane_obs = LaneObservation()
        self._lane_rx_count: int = 0
        self._lane_started: bool = False
        self._g2_started: bool = False
        self._g22_started: bool = False
        self._sonar_targets: list[Hedef] = []
        self._gps_fix: tuple[float, float] | None = None
        self._last_front_frame: np.ndarray | None = None
        self._pinger_bearing: float = 0.0
        self._pinger_rx_s: float = -1e9
        self._g2_vision: dict = {}

        self._lane_fsm: LaneMissionFSM | None = None
        self._ow_fsm: OpenWaterMissionFSM | None = None
        self._ow_adapter = _RosOpenWaterAdapter(self)
        self._g1_fsm = Gorev1MissionFSM(
            float(self.get_parameter("origin_lat").value),
            float(self.get_parameter("origin_lon").value),
            Gorev1Config(cruise_depth_m=float(self.get_parameter("cruise_depth_m").value)),
        )
        self._g2_fsm = Gorev2MissionFSM(Gorev2Config())
        self._g22_fsm = Gorev22MissionFSM(Gorev22Config())
        self._last_depth_sent: float | None = None

        self._pub_cmd = self.create_publisher(Twist, "/cmd_vel/autonomy", 10)
        self._pub_status = self.create_publisher(String, "/mission/status", 10)
        self._pub_g1_status = self.create_publisher(String, "/gorev1/status_json", 10)

        self.create_subscription(VehicleState, "/auv/state", self._on_state, 10)
        self.create_subscription(LaneState, "/perception/lane", self._on_lane, 10)
        self.create_subscription(SonarTargetArray, "/sonar/targets", self._on_sonar, 10)
        self.create_subscription(SonarTarget, "/acoustic/pinger", self._on_pinger, 10)
        self.create_subscription(String, "/perception/gorev2_json", self._on_g2_vision, 10)
        self.create_subscription(NavSatFix, "/auv/gps", self._on_gps, 10)
        self.create_subscription(Image, "/front_camera/image_raw", self._on_front_img, 5)
        self.create_subscription(String, "/gorev1/plan_json", self._on_g1_plan, 10)

        self._cli_depth = self.create_client(SetDepth, "/auv/set_depth")
        self._cli_turn = self.create_client(TurnRelative, "/auv/turn_relative")
        self._cli_stop = self.create_client(Trigger, "/auv/stop")
        self._cli_arm = self.create_client(SetBool, "/auv/set_armed")

        self.create_service(SetMission, "/mission/set", self._srv_set_mission)
        self.create_service(Trigger, "/gorev1/start", self._srv_g1_start)

        self._dt = 1.0 / max(1.0, float(self.get_parameter("tick_hz").value))
        self.create_timer(self._dt, self._on_timer)
        self.create_timer(0.5, self._publish_g1_status)
        self._activate_mission(self._mission)
        self.get_logger().info(f"mission_manager_node hazır (active={self._mission})")

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_state(self, msg: VehicleState) -> None:
        self.vehicle_state = msg

    def _on_gps(self, msg: NavSatFix) -> None:
        if msg.status.status >= NavSatStatus.STATUS_FIX:
            self._gps_fix = (float(msg.latitude), float(msg.longitude))
        else:
            self._gps_fix = None

    def _on_front_img(self, msg: Image) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        expected = msg.height * msg.width * 3
        if msg.width == 0 or msg.height == 0 or len(msg.data) < expected:
            return
        img = np.frombuffer(msg.data[:expected], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        self._last_front_frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img.copy()

    def _on_g1_plan(self, msg: String) -> None:
        try:
            items = json.loads(msg.data)
            wps = [
                WaypointTask(
                    index=int(it.get("index", idx)),
                    lat=float(it["lat"]),
                    lon=float(it["lon"]),
                    camera_on=bool(it["camera_on"]),
                    label=str(it.get("label", f"WP{idx}")),
                )
                for idx, it in enumerate(items, start=1)
            ]
            self._g1_fsm.load_plan(wps)
            self.get_logger().info(
                "Görev 1 planı yüklendi: "
                + ", ".join(f"WP{w.index}({w.lat:.6f},{w.lon:.6f}, cam={'AÇIK' if w.camera_on else 'KAPALI'})" for w in wps)
            )
            self._publish_g1_status()
        except Exception as exc:
            self.get_logger().error(f"Görev 1 planı okunamadı: {exc}")

    def _srv_g1_start(self, _req: Trigger.Request, res: Trigger.Response):
        if not self._g1_fsm.waypoints:
            res.success = False
            res.message = "Önce Hakem Arayüzünden 3 waypoint yükleyin."
            return res
        self._mission = "yildizlar_g1"
        self._lane_fsm = None
        self._ow_fsm = None
        self._last_depth_sent = None
        self._g1_fsm.start()
        res.success = True
        res.message = "Görev 1 otonom icrası başlatıldı!"
        self.get_logger().info(res.message)
        self._publish_g1_status()
        return res

    def _capture_wp_photo(self, wp_index: int) -> None:
        self._photo_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        fname = f"wp{wp_index}_{ts}.jpg"
        fpath = self._photo_dir / fname
        if self._last_front_frame is not None:
            img = self._last_front_frame.copy()
        else:
            img = np.full((360, 640, 3), (40, 90, 120), dtype=np.uint8)
        gps_txt = (
            f"GPS {self._gps_fix[0]:.6f}, {self._gps_fix[1]:.6f}"
            if self._gps_fix is not None
            else "GPS beklemede"
        )
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (12, 24, 38), -1)
        cv2.putText(
            img,
            f"TEKNOFEST YILDIZLAR G1 | WP{wp_index} | {gps_txt} | {ts}",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (90, 255, 140),
            1,
        )
        cv2.imwrite(str(fpath), img)
        for r in self._g1_fsm.results:
            if r.index == wp_index:
                r.photo_path = fname
                break
        self.get_logger().info(f"[GÖREV 1 FOTOĞRAF] WP{wp_index} fotoğrafı kaydedildi: {fpath}")

    def _publish_g1_status(self) -> None:
        payload = {
            "active_mission": self._mission,
            "state": self._g1_fsm.state.name,
            "active_wp": min(self._g1_fsm.active_idx + 1, len(self._g1_fsm.waypoints)) if self._g1_fsm.waypoints else 0,
            "elapsed_s": round(self._g1_fsm.elapsed_s, 1),
            "gps_locked": self._gps_fix is not None,
            "gps_lat": round(self._gps_fix[0], 7) if self._gps_fix else None,
            "gps_lon": round(self._gps_fix[1], 7) if self._gps_fix else None,
            "est_lat": round(self._g1_fsm.kestirici.enlem, 7),
            "est_lon": round(self._g1_fsm.kestirici.boylam, 7),
            "sonar_locked": self._g1_fsm._sonar_locked,
            "sonar_ropes": self._g1_fsm._sonar_ropes,
            "dist_to_wp_m": round(self._g1_fsm._last_dist_m, 2),
            "depth_m": round(float(self.vehicle_state.depth_m), 2) if self.vehicle_state else 0.0,
            "yaw_deg": round(float(self.vehicle_state.yaw_deg), 1) if self.vehicle_state else 0.0,
            "armed": bool(self.vehicle_state.armed) if self.vehicle_state else False,
            "estop": bool(self.vehicle_state.estop_active) if self.vehicle_state else False,
            "score": self._g1_fsm.score_summary(),
            "waypoints": [
                {
                    "index": w.index,
                    "label": w.label,
                    "lat": w.lat,
                    "lon": w.lon,
                    "camera_on": w.camera_on,
                    "reached": r.reached,
                    "photo_taken": r.photo_taken,
                    "photo_path": r.photo_path,
                    "arrived_s": r.arrived_s,
                    "gps_reset_done": r.gps_reset_done,
                }
                for w, r in zip(self._g1_fsm.waypoints, self._g1_fsm.results)
            ],
        }
        self._pub_g1_status.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _on_lane(self, msg: LaneState) -> None:
        self._lane_rx_count += 1
        self._lane_obs = LaneObservation(
            detected=msg.detected,
            angle_deg=msg.angle_deg,
            lateral_norm=msg.lateral_norm,
            confidence=msg.confidence,
            corner_detected=msg.corner_detected,
            corner_dir=int(msg.corner_dir),
            corner_proximity=msg.corner_proximity,
            corner_confidence=msg.corner_confidence,
        )

    def _on_sonar(self, msg: SonarTargetArray) -> None:
        self._sonar_targets = [
            Hedef(aci_derece=t.bearing_deg, mesafe_m=t.range_m, siddet=int(t.intensity))
            for t in msg.targets
        ]

    def _on_pinger(self, msg: SonarTarget) -> None:
        self._pinger_bearing = float(msg.bearing_deg)
        self._pinger_rx_s = self._now_s()

    def _on_g2_vision(self, msg: String) -> None:
        try:
            self._g2_vision = json.loads(msg.data)
        except Exception:
            pass

    def call_set_depth(self, depth_m: float) -> None:
        if self._last_depth_sent is not None and abs(self._last_depth_sent - depth_m) < 0.05:
            return
        if self._cli_depth.service_is_ready():
            req = SetDepth.Request()
            req.depth_m = float(depth_m)
            self._cli_depth.call_async(req)
            self._last_depth_sent = depth_m

    def call_turn_relative(self, delta_deg: float) -> None:
        if self._cli_turn.service_is_ready():
            req = TurnRelative.Request()
            req.delta_deg = float(delta_deg)
            self._cli_turn.call_async(req)

    def call_stop(self) -> None:
        if self._cli_stop.service_is_ready():
            self._cli_stop.call_async(Trigger.Request())

    def call_disarm(self) -> None:
        if self._cli_arm.service_is_ready():
            req = SetBool.Request()
            req.data = False
            self._cli_arm.call_async(req)

    def _activate_mission(self, name: str) -> tuple[bool, str]:
        valid = ("idle", "lane_patrol", "red_black_track", "open_water_buoy", "yildizlar_g1", "yildizlar_g2", "yildizlar_g2_2")
        if name not in valid:
            return False, f"Bilinmeyen görev: {name!r} (geçerli: {', '.join(valid)})"

        self._mission = name
        self._lane_fsm = None
        self._ow_fsm = None
        self._last_depth_sent = None

        if name == "yildizlar_g2":
            self._g2_fsm = Gorev2MissionFSM(Gorev2Config())
            self._g2_started = False
        elif name == "yildizlar_g2_2":
            self._g22_fsm = Gorev22MissionFSM(Gorev22Config())
            self._g22_started = False
        elif name in ("lane_patrol", "red_black_track"):
            exp_corners = int(self.get_parameter("expected_corners").value)
            raw_dirs = self.get_parameter("expected_corner_dirs").value
            exp_dirs = tuple(int(v) for v in raw_dirs) if raw_dirs else (1, -1)
            self._lane_fsm = LaneMissionFSM(
                LaneMissionConfig(
                    mode=name,
                    expected_corners=exp_corners,
                    expected_corner_dirs=exp_dirs,
                )
            )
            self._lane_started = False
            self._lane_rx_count = 0
        elif name == "open_water_buoy":
            ref = (
                float(self.get_parameter("origin_lat").value),
                float(self.get_parameter("origin_lon").value),
            )
            plan = GorevPlani(
                baslangic=ref,
                donme=konum_kaydir(*ref, 0.0, 12.0),
                bitis=konum_kaydir(*ref, 9.0, 23.0),
                seyir_derinlik_m=float(self.get_parameter("cruise_depth_m").value),
            )
            self._ow_fsm = OpenWaterMissionFSM(
                self._ow_adapter,
                lambda _c, _w: list(self._sonar_targets),
                plan,
                log=lambda s: self.get_logger().info(s),
            )
        return True, f"Aktif görev: {name}"

    def _srv_set_mission(self, req: SetMission.Request, res: SetMission.Response):
        res.success, res.message = self._activate_mission(req.mission_name)
        self.get_logger().info(res.message)
        return res

    def _on_timer(self) -> None:
        status_text = f"{self._mission}:IDLE"
        if self._mission == "idle":
            self._pub_status.publish(String(data=status_text))
            return

        twist = Twist()
        if self._mission == "yildizlar_g2":
            if not self._g2_started:
                if self.vehicle_state is not None and self.vehicle_state.armed:
                    self._g2_fsm.start()
                    self._g2_started = True
                    self.get_logger().info("yildizlar_g2: araç ARM edildi -> Görev 2.1 başlıyor!")
                else:
                    self._pub_status.publish(String(data="yildizlar_g2:HAZIRLANIYOR (ARM bekleniyor...)"))
                    return
            g = self._g2_vision.get("gate", {})
            pr = self._g2_vision.get("prism", {})
            obs = Gorev2Observation(
                compass_deg=float(self.vehicle_state.yaw_deg) if self.vehicle_state else 0.0,
                depth_m=float(self.vehicle_state.depth_m) if self.vehicle_state else 0.4,
                pinger_valid=(self._now_s() - self._pinger_rx_s) < 3.0,
                pinger_bearing_deg=self._pinger_bearing,
                gate_detected=bool(g.get("detected", False)),
                gate_dx=float(g.get("dx", 0.0)),
                gate_dy=float(g.get("dy", 0.0)),
                gate_width_norm=float(g.get("width_norm", 0.0)),
                prism_detected=bool(pr.get("detected", False)),
                prism_dx=float(pr.get("dx", 0.0)),
                prism_area_ratio=float(pr.get("area_ratio", 0.0)),
                prism_faces_locked=int(self._g2_vision.get("faces_locked", 0)),
                prism_solved=bool(self._g2_vision.get("solved", False)),
            )
            out = self._g2_fsm.step(self._dt, obs)
            twist.linear.x = float(out.surge)
            twist.linear.y = float(out.sway)
            twist.angular.z = float(out.yaw_rate)
            if out.target_depth_m is not None:
                self.call_set_depth(out.target_depth_m)
            status_text = f"yildizlar_g2:{out.state} ({out.note})"
            self._pub_cmd.publish(twist)
        elif self._mission == "yildizlar_g2_2":
            if not self._g22_started:
                if self.vehicle_state is not None and self.vehicle_state.armed:
                    self._g22_fsm.start()
                    self._g22_started = True
                    self.get_logger().info("yildizlar_g2_2: araç ARM edildi -> Görev 2.2 başlıyor!")
                else:
                    self._pub_status.publish(String(data="yildizlar_g2_2:HAZIRLANIYOR (ARM bekleniyor...)"))
                    return
            g = self._g2_vision.get("gate", {})
            hp = self._g2_vision.get("hoop", {})
            obs = Gorev22Observation(
                compass_deg=float(self.vehicle_state.yaw_deg) if self.vehicle_state else 0.0,
                depth_m=float(self.vehicle_state.depth_m) if self.vehicle_state else 0.4,
                pinger_valid=(self._now_s() - self._pinger_rx_s) < 3.0,
                pinger_bearing_deg=self._pinger_bearing,
                gate_detected=bool(g.get("detected", False)),
                gate_dx=float(g.get("dx", 0.0)),
                gate_dy=float(g.get("dy", 0.0)),
                gate_width_norm=float(g.get("width_norm", 0.0)),
                hoop_detected=bool(hp.get("detected", False)),
                hoop_dx=float(hp.get("dx", 0.0)),
                hoop_dy=float(hp.get("dy", 0.0)),
                hoop_width_norm=float(hp.get("width_norm", 0.0)),
            )
            out = self._g22_fsm.step(self._dt, obs)
            twist.linear.x = float(out.surge)
            twist.linear.y = float(out.sway)
            twist.angular.z = float(out.yaw_rate)
            if out.target_depth_m is not None:
                self.call_set_depth(out.target_depth_m)
            status_text = f"yildizlar_g2_2:{out.state} ({out.note})"
            self._pub_cmd.publish(twist)
        elif self._mission == "yildizlar_g1":
            compass = float(self.vehicle_state.yaw_deg) if self.vehicle_state else 0.0
            depth = float(self.vehicle_state.depth_m) if self.vehicle_state else 0.2
            out = self._g1_fsm.step(self._dt, compass, depth, list(self._sonar_targets), self._gps_fix)
            twist.linear.x = float(out.surge)
            twist.linear.y = float(out.sway)
            twist.angular.z = float(out.yaw_rate)
            if out.target_depth_m is not None:
                self.call_set_depth(out.target_depth_m)
            if out.capture_photo_wp is not None:
                self._capture_wp_photo(out.capture_photo_wp)
            status_text = f"yildizlar_g1:{out.state} (WP{out.active_wp} | {out.note})"
            self._pub_cmd.publish(twist)
        elif self._lane_fsm is not None:
            # Gazebo ve alt kamera hazır olup araç ARM edilmeden arama zamanlayıcısını başlatma (erken STOPPED kilidini önler!)
            if not self._lane_started:
                if self.vehicle_state is not None and self.vehicle_state.armed and self._lane_rx_count > 0:
                    self._lane_fsm.start(self._now_s())
                    self.call_set_depth(float(self.get_parameter("cruise_depth_m").value))
                    self._lane_started = True
                    self.get_logger().info(f"{self._mission}: alt kamera ve ARM hazır -> şerit takibi başlıyor!")
                else:
                    status_text = f"{self._mission}:HAZIRLANIYOR (Gazebo/kamera/ARM bekleniyor...)"
                    self._pub_status.publish(String(data=status_text))
                    return
            out = self._lane_fsm.step(self._lane_obs, self._now_s())
            twist.linear.x = float(out.surge)
            twist.linear.y = float(out.sway)
            twist.angular.z = float(out.yaw_rate)
            if out.turn_delta_deg is not None:
                self.call_turn_relative(out.turn_delta_deg)
            if out.target_depth_m is not None:
                self.call_set_depth(out.target_depth_m)
            if out.stop_motion:
                self.call_stop()
            status_text = f"{self._mission}:{out.state} ({out.note})"
            self._pub_cmd.publish(twist)
        elif self._ow_fsm is not None:
            self._ow_fsm.adim(self._dt)
            twist.linear.x = float(self._ow_adapter.surge)
            twist.angular.z = float(self._ow_adapter.yaw_rate)
            status_text = f"{self._mission}:{self._ow_fsm.durum.name}"
            self._pub_cmd.publish(twist)

        self._pub_status.publish(String(data=status_text))


def main(args=None):
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
