"""DualShock 4 / standart joystick ROS 2 teleop düğümü.

`/joy` (sensor_msgs/Joy) verisini `/cmd_vel/manual` (geometry_msgs/Twist) ve
`/auv/set_armed` + `/auv/estop` servis çağrılarına dönüştürür.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_srvs.srv import SetBool, Trigger


def apply_deadzone(value: float, deadzone: float) -> float:
    if abs(value) <= deadzone:
        return 0.0
    sign = 1.0 if value > 0.0 else -1.0
    return sign * (abs(value) - deadzone) / max(1e-6, 1.0 - deadzone)


class JoyTeleopNode(Node):
    def __init__(self):
        super().__init__("joy_teleop_node")

        self.declare_parameter("deadzone", 0.12)
        self.declare_parameter("power_scale", 0.7)
        self.declare_parameter("axis_surge", 1)     # Sol stick dikey
        self.declare_parameter("axis_sway", 0)      # Sol stick yatay
        self.declare_parameter("axis_yaw", 3)       # Sağ stick yatay
        self.declare_parameter("axis_dive", 5)      # R2 (1 -> -1)
        self.declare_parameter("axis_climb", 2)     # L2 (1 -> -1)
        self.declare_parameter("btn_arm", 9)        # Options
        self.declare_parameter("btn_disarm", 8)     # Share

        self._deadzone = float(self.get_parameter("deadzone").value)
        self._scale = float(self.get_parameter("power_scale").value)
        self._prev_buttons: list[int] = []

        self._pub_manual = self.create_publisher(Twist, "/cmd_vel/manual", 10)
        self._cli_arm = self.create_client(SetBool, "/auv/set_armed")
        self._cli_estop = self.create_client(Trigger, "/auv/estop")
        self.create_subscription(Joy, "/joy", self._on_joy, 10)

        self.get_logger().info("joy_teleop_node hazır (/joy -> /cmd_vel/manual)")

    def _axis(self, msg: Joy, idx: int) -> float:
        return float(msg.axes[idx]) if 0 <= idx < len(msg.axes) else 0.0

    def _pressed(self, msg: Joy, idx: int) -> bool:
        if idx < 0 or idx >= len(msg.buttons):
            return False
        prev = self._prev_buttons[idx] if idx < len(self._prev_buttons) else 0
        return msg.buttons[idx] == 1 and prev == 0

    def _on_joy(self, msg: Joy) -> None:
        surge = apply_deadzone(self._axis(msg, self.get_parameter("axis_surge").value), self._deadzone)
        sway = apply_deadzone(self._axis(msg, self.get_parameter("axis_sway").value), self._deadzone)
        yaw = apply_deadzone(self._axis(msg, self.get_parameter("axis_yaw").value), self._deadzone)

        # DS4 L2/R2 tetikleri boşta +1.0, tam basılı -1.0 verir
        r2 = (1.0 - self._axis(msg, self.get_parameter("axis_dive").value)) * 0.5
        l2 = (1.0 - self._axis(msg, self.get_parameter("axis_climb").value)) * 0.5
        heave = apply_deadzone(l2 - r2, 0.05)

        twist = Twist()
        twist.linear.x = surge * self._scale
        twist.linear.y = sway * self._scale
        twist.linear.z = heave * self._scale
        twist.angular.z = yaw * self._scale
        self._pub_manual.publish(twist)

        if self._pressed(msg, self.get_parameter("btn_arm").value) and self._cli_arm.service_is_ready():
            req = SetBool.Request()
            req.data = True
            self._cli_arm.call_async(req)
        elif self._pressed(msg, self.get_parameter("btn_disarm").value) and self._cli_estop.service_is_ready():
            self._cli_estop.call_async(Trigger.Request())

        self._prev_buttons = list(msg.buttons)


def main(args=None):
    rclpy.init(args=args)
    node = JoyTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
