"""Görsel servo kontrol düğümü.

`/perception/targets` (hedef kilidi) veya `/perception/lane` (siyah şerit)
ölçümlerini anti-windup PID ile `/cmd_vel/vision` hız komutlarına çevirir.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from mergen_interfaces.msg import LaneState, TargetArray
from rclpy.node import Node

from .pid import PID


class VisualServoNode(Node):
    def __init__(self):
        super().__init__("visual_servo_node")

        self.declare_parameter("mode", "lane")  # "lane" | "target"
        self.declare_parameter("cruise_surge", 0.25)
        self.declare_parameter("yaw_kp", 1.2)
        self.declare_parameter("yaw_ki", 0.05)
        self.declare_parameter("yaw_kd", 0.15)
        self.declare_parameter("sway_kp", 0.8)
        self.declare_parameter("sway_ki", 0.05)
        self.declare_parameter("sway_kd", 0.10)

        self._mode = str(self.get_parameter("mode").value)
        self._cruise_surge = float(self.get_parameter("cruise_surge").value)
        self._yaw_pid = PID(
            self.get_parameter("yaw_kp").value,
            self.get_parameter("yaw_ki").value,
            self.get_parameter("yaw_kd").value,
        )
        self._sway_pid = PID(
            self.get_parameter("sway_kp").value,
            self.get_parameter("sway_ki").value,
            self.get_parameter("sway_kd").value,
        )
        self._last_ts: float | None = None

        self._pub_cmd = self.create_publisher(Twist, "/cmd_vel/vision", 10)
        self.create_subscription(LaneState, "/perception/lane", self._on_lane, 10)
        self.create_subscription(TargetArray, "/perception/targets", self._on_targets, 10)
        self.get_logger().info(f"visual_servo_node hazır (mode={self._mode})")

    def _dt(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.0 if self._last_ts is None else max(0.0, min(0.5, now - self._last_ts))
        self._last_ts = now
        return dt

    def _on_lane(self, msg: LaneState) -> None:
        if self._mode != "lane":
            return
        dt = self._dt()
        out = Twist()
        if msg.detected:
            # angle_deg > 0 -> sağa dönmeli -> REP-103 angular.z negatif (CW)
            yaw_cw = self._yaw_pid.update(max(-1.0, min(1.0, msg.angle_deg / 90.0)), dt)
            # lateral_norm > 0 -> şerit sağda -> sağa ötele -> REP-103 linear.y negatif
            sway_right = self._sway_pid.update(max(-1.0, min(1.0, msg.lateral_norm)), dt)
            out.linear.x = self._cruise_surge
            out.linear.y = -sway_right
            out.angular.z = -yaw_cw
        else:
            self._yaw_pid.reset()
            self._sway_pid.reset()
        self._pub_cmd.publish(out)

    def _on_targets(self, msg: TargetArray) -> None:
        if self._mode != "target":
            return
        dt = self._dt()
        out = Twist()
        locked = next((t for t in msg.targets if t.track_id == msg.locked_track_id), None)
        if locked is not None:
            # dx > 0 -> hedef sağda -> sağa dön (angular.z < 0)
            yaw_cw = self._yaw_pid.update(locked.dx, dt)
            # dy > 0 -> hedef aşağıda -> dal (linear.z < 0)
            heave_down = self._sway_pid.update(locked.dy, dt)
            out.linear.x = self._cruise_surge * 0.6
            out.linear.z = -heave_down
            out.angular.z = -yaw_cw
        else:
            self._yaw_pid.reset()
            self._sway_pid.reset()
        self._pub_cmd.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = VisualServoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
