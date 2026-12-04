"""Ping360 Sonar ROS 2 Düğümü.

Gerçek donanım (`connection: "udp"` / `"serial"`) veya simülasyon (`connection: "fake"`)
ile çalışır. İki topic yayınlar:
  - `/sonar/targets` (mergen_interfaces/SonarTargetArray) -> görev ve navigasyon için
  - `/sonar/scan`    (sensor_msgs/LaserScan)             -> Foxglove 3D görünüm için
"""

from __future__ import annotations

import math

import rclpy
from mergen_interfaces.msg import SonarTarget, SonarTargetArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from .ping360_core import (
    Hedef,
    hedef_bul,
    kumele,
    sektor_tara,
    simulate_sonar_targets,
    sonar_ayarla,
)


class Ping360Node(Node):
    def __init__(self):
        super().__init__("ping360_node")

        self.declare_parameter("connection", "fake")  # "fake" | "udp" | "serial"
        self.declare_parameter("udp_host", "192.168.2.2")
        self.declare_parameter("udp_port", 9092)
        self.declare_parameter("serial_port", "/dev/ttyUSB0")
        self.declare_parameter("serial_baud", 115200)
        self.declare_parameter("range_m", 20.0)
        self.declare_parameter("sector_center_deg", 0.0)
        self.declare_parameter("sector_width_deg", 120.0)
        self.declare_parameter("intensity_threshold", 120)
        self.declare_parameter("scan_hz", 2.0)
        self.declare_parameter("frame_id", "ping360_link")
        self.declare_parameter("buoys_xy_flat", [0.0, 12.0, 6.0, 20.0, 12.0, 20.0, 6.0, 26.0, 12.0, 26.0, 9.0, 23.0])

        self._conn = str(self.get_parameter("connection").value)
        self._range_m = float(self.get_parameter("range_m").value)
        self._center_deg = float(self.get_parameter("sector_center_deg").value)
        self._width_deg = float(self.get_parameter("sector_width_deg").value)
        self._threshold = int(self.get_parameter("intensity_threshold").value)
        self._frame_id = str(self.get_parameter("frame_id").value)

        self._sonar = None
        if self._conn != "fake":
            self._init_hardware()

        # Simülasyon şamandıraları (launch dosyasından özelleştirilebilir)
        flat = list(self.get_parameter("buoys_xy_flat").value)
        self._sim_buoys = [
            (float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)
        ]
        self._veh_x = 0.0
        self._veh_y = 0.0
        self._veh_yaw_deg = 0.0

        self._pub_targets = self.create_publisher(SonarTargetArray, "/sonar/targets", 10)
        self._pub_scan = self.create_publisher(LaserScan, "/sonar/scan", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)

        hz = max(0.2, float(self.get_parameter("scan_hz").value))
        self.create_timer(1.0 / hz, self._on_timer)
        self.get_logger().info(
            f"ping360_node hazır: connection={self._conn}, range={self._range_m:.1f} m"
        )

    def _init_hardware(self) -> None:
        try:
            from brping import Ping360
        except ImportError:
            self.get_logger().warn("brping kurulu değil; fake sonar moduna düşülüyor.")
            self._conn = "fake"
            return

        p = Ping360()
        if self._conn == "udp":
            p.connect_udp(
                str(self.get_parameter("udp_host").value),
                int(self.get_parameter("udp_port").value),
            )
        else:
            p.connect_serial(
                str(self.get_parameter("serial_port").value),
                int(self.get_parameter("serial_baud").value),
            )

        if not p.initialize():
            self.get_logger().error("Ping360 başlatılamadı; fake moda düşülüyor.")
            self._conn = "fake"
            return

        sonar_ayarla(p, self._range_m)
        self._sonar = p

    def _on_odom(self, msg: Odometry) -> None:
        self._veh_x = float(msg.pose.pose.position.x)
        self._veh_y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw_enu_deg = math.degrees(math.atan2(siny, cosy))
        # ENU (+CCW, 0=+X Doğu, +90=+Y Kuzey) -> gerçek pusula (+CW, 0=Kuzey, 90=Doğu)
        self._veh_yaw_deg = (90.0 - yaw_enu_deg) % 360.0

    def _scan_targets(self) -> list[Hedef]:
        if self._sonar is not None:
            raw = sektor_tara(self._sonar, self._center_deg, self._width_deg)
            return kumele(hedef_bul(raw, self._range_m, esik=self._threshold))
        return simulate_sonar_targets(
            self._veh_x,
            self._veh_y,
            self._veh_yaw_deg,
            self._sim_buoys,
            max_range_m=self._range_m,
            center_deg=self._center_deg,
            width_deg=self._width_deg,
        )

    def _on_timer(self) -> None:
        targets = self._scan_targets()
        stamp = self.get_clock().now().to_msg()

        arr = SonarTargetArray()
        arr.header.stamp = stamp
        arr.header.frame_id = self._frame_id
        arr.max_range_m = float(self._range_m)
        for h in targets:
            t = SonarTarget()
            t.bearing_deg = float(h.aci_derece)
            t.range_m = float(h.mesafe_m)
            t.intensity = int(max(0, min(255, h.siddet)))
            arr.targets.append(t)
        self._pub_targets.publish(arr)

        # Foxglove 3D Panel için 180 ışınlık LaserScan temsili (-pi..+pi, REP-103 +CCW)
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = self._frame_id
        num_bins = 180
        scan.angle_min = -math.pi
        scan.angle_max = math.pi
        scan.angle_increment = (2.0 * math.pi) / num_bins
        scan.range_min = 0.5
        scan.range_max = float(self._range_m)
        ranges = [float("inf")] * num_bins
        intensities = [0.0] * num_bins
        for h in targets:
            # bearing_deg (+CW) -> LaserScan (+CCW)
            rad = math.radians(-h.aci_derece)
            idx = int(round((rad - scan.angle_min) / scan.angle_increment)) % num_bins
            if h.mesafe_m < ranges[idx]:
                ranges[idx] = float(h.mesafe_m)
                intensities[idx] = float(h.siddet)
        scan.ranges = ranges
        scan.intensities = intensities
        self._pub_scan.publish(scan)


def main(args=None):
    rclpy.init(args=args)
    node = Ping360Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
