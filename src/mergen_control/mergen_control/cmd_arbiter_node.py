"""Komut hakemi ROS 2 düğümü (E-STOP > Manuel > Otonom)."""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .arbiter import CommandArbiter, Twist4


class CmdArbiterNode(Node):
    def __init__(self):
        super().__init__("cmd_arbiter_node")

        self.declare_parameter("publish_hz", 20.0)
        self.declare_parameter("manual_timeout_s", 0.5)
        self.declare_parameter("manual_override_hold_s", 1.0)
        self.declare_parameter("autonomy_timeout_s", 0.5)

        self._arbiter = CommandArbiter(
            manual_timeout_s=self.get_parameter("manual_timeout_s").value,
            manual_override_hold_s=self.get_parameter("manual_override_hold_s").value,
            autonomy_timeout_s=self.get_parameter("autonomy_timeout_s").value,
        )

        self._pub_cmd = self.create_publisher(Twist, "/auv/cmd_vel", 10)
        self._pub_src = self.create_publisher(String, "/auv/control_source", 10)

        self.create_subscription(Twist, "/cmd_vel/manual", self._on_manual, 10)
        self.create_subscription(Twist, "/cmd_vel/autonomy", self._on_autonomy, 10)
        self.create_service(SetBool, "/arbiter/set_estop", self._srv_estop)

        hz = max(1.0, float(self.get_parameter("publish_hz").value))
        self.create_timer(1.0 / hz, self._on_timer)
        self.get_logger().info("cmd_arbiter_node hazır (E-STOP > Manuel > Otonom)")

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _from_twist(msg: Twist) -> Twist4:
        return Twist4(
            surge=float(msg.linear.x),
            sway=float(msg.linear.y),
            heave=float(msg.linear.z),
            yaw_rate=float(msg.angular.z),
        )

    def _on_manual(self, msg: Twist) -> None:
        self._arbiter.update_manual(self._from_twist(msg), self._now_s())

    def _on_autonomy(self, msg: Twist) -> None:
        self._arbiter.update_autonomy(self._from_twist(msg), self._now_s())

    def _srv_estop(self, req: SetBool.Request, res: SetBool.Response):
        self._arbiter.set_estop(req.data)
        res.success = True
        res.message = "E-STOP AÇIK" if req.data else "E-STOP KAPALI"
        return res

    def _on_timer(self) -> None:
        cmd, src = self._arbiter.select(self._now_s())
        out = Twist()
        out.linear.x = cmd.surge
        out.linear.y = cmd.sway
        out.linear.z = cmd.heave
        out.angular.z = cmd.yaw_rate
        self._pub_cmd.publish(out)

        s = String()
        s.data = src
        self._pub_src.publish(s)


def main(args=None):
    rclpy.init(args=args)
    node = CmdArbiterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
