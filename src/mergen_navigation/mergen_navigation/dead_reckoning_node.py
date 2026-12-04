"""Ölü hesap Odometry + TF2 (`odom` -> `base_link`) ROS 2 düğümü.

`/auv/state` (pusula, roll, pitch, derinlik) ve `/auv/cmd_vel` (ileri/yanal hız
kestirimi) verilerini birleştirip `/odom` ve TF2 yayınlar; Foxglove 3D Paneli
bu TF ağacını kullanarak aracın hareketini canlı çizer.
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from mergen_interfaces.msg import VehicleState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from .dead_reckoning import KonumKestirici


def _euler_to_quat(roll: float, pitch: float, yaw: float):
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class DeadReckoningNode(Node):
    def __init__(self):
        super().__init__("dead_reckoning_node")

        self.declare_parameter("origin_lat", 40.0)
        self.declare_parameter("origin_lon", 29.0)
        self.declare_parameter("magnetic_declination_deg", 6.0)
        self.declare_parameter("max_surge_speed_ms", 1.0)
        self.declare_parameter("max_sway_speed_ms", 0.6)
        self.declare_parameter("publish_hz", 20.0)

        self._dr = KonumKestirici(
            float(self.get_parameter("origin_lat").value),
            float(self.get_parameter("origin_lon").value),
            float(self.get_parameter("magnetic_declination_deg").value),
        )
        self._max_surge = float(self.get_parameter("max_surge_speed_ms").value)
        self._max_sway = float(self.get_parameter("max_sway_speed_ms").value)

        self._state: VehicleState | None = None
        self._cmd_surge = 0.0
        self._cmd_sway = 0.0
        self._last_ts = self._now_s()

        self._pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self._tf_br = TransformBroadcaster(self)

        self.create_subscription(VehicleState, "/auv/state", self._on_state, 10)
        self.create_subscription(Twist, "/auv/cmd_vel", self._on_cmd, 10)

        hz = max(1.0, float(self.get_parameter("publish_hz").value))
        self.create_timer(1.0 / hz, self._on_timer)
        self.get_logger().info("dead_reckoning_node hazır (/odom + TF odom->base_link)")

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_state(self, msg: VehicleState) -> None:
        self._state = msg

    def _on_cmd(self, msg: Twist) -> None:
        self._cmd_surge = float(msg.linear.x)
        self._cmd_sway = float(msg.linear.y)

    def _on_timer(self) -> None:
        now_s = self._now_s()
        dt = max(0.0, min(0.5, now_s - self._last_ts))
        self._last_ts = now_s

        if self._state is None:
            return

        if self._state.armed:
            # REP-103 sway (+sola) -> saga_hiz_ms = -sway
            self._dr.guncelle(
                pusula_derece=self._state.yaw_deg,
                ileri_hiz_ms=self._cmd_surge * self._max_surge,
                dt_s=dt,
                saga_hiz_ms=-self._cmd_sway * self._max_sway,
            )

        x_east, y_north = self._dr.yerel_konum()
        z_up = -float(self._state.depth_m)  # ENU: yüzey=0, su altı negatif Z

        # ENU yönelimi (0° kuzey = +Y ekseni -> ROS yaw = pi/2 - compass)
        yaw_enu = math.radians(90.0 - self._dr.gercek_yon(self._state.yaw_deg))
        qx, qy, qz, qw = _euler_to_quat(
            math.radians(self._state.roll_deg),
            math.radians(-self._state.pitch_deg),
            yaw_enu,
        )

        stamp = self.get_clock().now().to_msg()

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = float(x_east)
        tf_msg.transform.translation.y = float(y_north)
        tf_msg.transform.translation.z = z_up
        tf_msg.transform.rotation.x = qx
        tf_msg.transform.rotation.y = qy
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self._tf_br.sendTransform(tf_msg)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(x_east)
        odom.pose.pose.position.y = float(y_north)
        odom.pose.pose.position.z = z_up
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = self._cmd_surge * self._max_surge
        odom.twist.twist.linear.y = self._cmd_sway * self._max_sway
        self._pub_odom.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = DeadReckoningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
