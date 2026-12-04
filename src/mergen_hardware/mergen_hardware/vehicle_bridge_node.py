"""Firmware-bağımsız ROS 2 Araç Köprü Düğümü.

Seçilen `driver` parametresine göre (`fake_rov` veya gelecekte eklenecek gerçek
otopilot sürücüsü) araç ile standart ROS 2 topic/servisleri arasında köprü kurar.

Yayınlanan Topic'ler:
  /auv/state    (mergen_interfaces/VehicleState)
  /auv/imu      (sensor_msgs/Imu)
  /auv/depth    (std_msgs/Float32)   — metre (+ aşağı)
  /auv/heading  (std_msgs/Float32)   — derece (0..360)

Dinlenen Topic'ler:
  /auv/cmd_vel  (geometry_msgs/Twist)

Servisler:
  /auv/set_armed       (std_srvs/SetBool)
  /auv/estop           (std_srvs/Trigger)
  /auv/stop            (std_srvs/Trigger)
  /auv/calibrate_depth (std_srvs/Trigger)
  /auv/set_depth       (mergen_interfaces/SetDepth)
  /auv/turn_relative   (mergen_interfaces/TurnRelative)
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from mergen_interfaces.msg import VehicleState
from mergen_interfaces.srv import SetDepth, TurnRelative
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Float32
from std_srvs.srv import SetBool, Trigger

from .ardusub_mavlink_driver import ArduSubConfig, ArduSubMavlinkDriver
from .driver_base import VehicleCommand, VehicleDriver
from .fake_rov_driver import FakeRovDriver


def euler_to_quaternion(roll_rad: float, pitch_rad: float, yaw_rad: float):
    """ZYX (yaw-pitch-roll) Euler açılarından (x, y, z, w) kuaterniyon üretir."""
    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def create_driver(
    driver_type: str,
    cmd_timeout_s: float,
    mavlink_url: str = "/dev/ttyTHS1",
    mavlink_baud: int = 921600,
    water_density_kgm3: float = 1025.0,
    surface_pressure_mbar: float = 1013.25,
    depth_source: str = "vfr_hud",
) -> VehicleDriver:
    """Parametreye göre sürücü örneği oluşturur."""
    if driver_type == "fake_rov":
        return FakeRovDriver(cmd_timeout_s=cmd_timeout_s)
    if driver_type == "ardusub_mavlink":
        return ArduSubMavlinkDriver(
            ArduSubConfig(
                connection_url=mavlink_url,
                baudrate=int(mavlink_baud),
                cmd_timeout_s=cmd_timeout_s,
                water_density_kgm3=float(water_density_kgm3),
                surface_pressure_mbar=float(surface_pressure_mbar),
                depth_source=str(depth_source).strip().lower(),
            )
        )
    raise ValueError(
        f"Bilinmeyen sürücü tipi: {driver_type!r}. "
        "Geçerli sürücüler: 'fake_rov', 'ardusub_mavlink'."
    )


class VehicleBridgeNode(Node):
    def __init__(self):
        super().__init__("vehicle_bridge_node")

        self.declare_parameter("driver", "fake_rov")
        self.declare_parameter("publish_hz", 20.0)
        self.declare_parameter("cmd_timeout_s", 0.6)
        self.declare_parameter("imu_frame_id", "imu_link")
        self.declare_parameter("mavlink_url", "/dev/ttyTHS1")
        self.declare_parameter("mavlink_baud", 921600)
        self.declare_parameter("water_density_kgm3", 1025.0)
        self.declare_parameter("surface_pressure_mbar", 1013.25)
        self.declare_parameter("depth_source", "vfr_hud")

        driver_type = self.get_parameter("driver").get_parameter_value().string_value
        publish_hz = self.get_parameter("publish_hz").get_parameter_value().double_value
        cmd_timeout_s = self.get_parameter("cmd_timeout_s").get_parameter_value().double_value
        self._imu_frame = self.get_parameter("imu_frame_id").get_parameter_value().string_value

        self._driver: VehicleDriver = create_driver(
            driver_type,
            cmd_timeout_s,
            mavlink_url=str(self.get_parameter("mavlink_url").value),
            mavlink_baud=int(self.get_parameter("mavlink_baud").value),
            water_density_kgm3=float(self.get_parameter("water_density_kgm3").value),
            surface_pressure_mbar=float(self.get_parameter("surface_pressure_mbar").value),
            depth_source=str(self.get_parameter("depth_source").value),
        )
        self._driver.connect()

        self._pub_state = self.create_publisher(VehicleState, "/auv/state", 10)
        self._pub_imu = self.create_publisher(Imu, "/auv/imu", 10)
        self._pub_depth = self.create_publisher(Float32, "/auv/depth", 10)
        self._pub_heading = self.create_publisher(Float32, "/auv/heading", 10)
        self._pub_gps = self.create_publisher(NavSatFix, "/auv/gps", 10)

        self._sub_cmd = self.create_subscription(Twist, "/auv/cmd_vel", self._on_cmd_vel, 10)

        self.create_service(SetBool, "/auv/set_armed", self._srv_set_armed)
        self.create_service(Trigger, "/auv/estop", self._srv_estop)
        self.create_service(Trigger, "/auv/stop", self._srv_stop)
        self.create_service(Trigger, "/auv/calibrate_depth", self._srv_calibrate_depth)
        self.create_service(SetDepth, "/auv/set_depth", self._srv_set_depth)
        self.create_service(TurnRelative, "/auv/turn_relative", self._srv_turn_relative)

        self._dt = 1.0 / max(1.0, publish_hz)
        self._last_time = self._now_s()
        self.create_timer(self._dt, self._on_timer)

        self.get_logger().info(
            f"vehicle_bridge_node hazır: driver={self._driver.name}, rate={publish_hz:.1f} Hz"
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._driver.set_velocity(
            VehicleCommand(
                surge=float(msg.linear.x),
                sway=float(msg.linear.y),
                heave=float(msg.linear.z),
                yaw_rate=float(msg.angular.z),
            ),
            now_s=self._now_s(),
        )

    def _srv_set_armed(self, req: SetBool.Request, res: SetBool.Response):
        res.success, res.message = self._driver.set_armed(bool(req.data))
        self.get_logger().info(res.message)
        return res

    def _srv_estop(self, _req: Trigger.Request, res: Trigger.Response):
        res.success, res.message = self._driver.emergency_stop()
        self.get_logger().warn(res.message)
        return res

    def _srv_stop(self, _req: Trigger.Request, res: Trigger.Response):
        res.success, res.message = self._driver.stop_motion()
        self.get_logger().info(res.message)
        return res

    def _srv_calibrate_depth(self, _req: Trigger.Request, res: Trigger.Response):
        res.success, res.message = self._driver.calibrate_depth()
        self.get_logger().info(res.message)
        return res

    def _srv_set_depth(self, req: SetDepth.Request, res: SetDepth.Response):
        res.success, res.message = self._driver.set_depth(req.depth_m)
        self.get_logger().info(res.message)
        return res

    def _srv_turn_relative(self, req: TurnRelative.Request, res: TurnRelative.Response):
        res.success, res.message = self._driver.turn_relative(req.delta_deg)
        self.get_logger().info(res.message)
        return res

    def _on_timer(self) -> None:
        now_s = self._now_s()
        dt = max(0.0, min(0.5, now_s - self._last_time))
        self._last_time = now_s

        self._driver.step(dt, now_s)
        tlm = self._driver.read_telemetry()
        stamp = self.get_clock().now().to_msg()

        state = VehicleState()
        state.header.stamp = stamp
        state.header.frame_id = "base_link"
        state.armed = tlm.armed
        state.estop_active = tlm.estop_active
        state.active_control_source = "estop" if tlm.estop_active else ("active" if tlm.armed else "idle")
        state.driver_name = self._driver.name
        state.roll_deg = float(tlm.roll_deg)
        state.pitch_deg = float(tlm.pitch_deg)
        state.yaw_deg = float(tlm.yaw_deg)
        state.depth_m = float(tlm.depth_m)
        state.target_depth_m = float(tlm.target_depth_m)
        state.target_yaw_deg = float(tlm.target_yaw_deg)
        state.thruster_efforts = [float(v) for v in tlm.thruster_efforts[:8]]
        state.battery_voltage = float(tlm.battery_voltage)
        self._pub_state.publish(state)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self._imu_frame
        # Pusula (CW+) -> ROS ENU yaw (CCW+)
        qx, qy, qz, qw = euler_to_quaternion(
            math.radians(tlm.roll_deg),
            math.radians(-tlm.pitch_deg),
            math.radians(-tlm.yaw_deg),
        )
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        self._pub_imu.publish(imu)

        depth_msg = Float32()
        depth_msg.data = float(tlm.depth_m)
        self._pub_depth.publish(depth_msg)

        heading_msg = Float32()
        heading_msg.data = float(tlm.yaw_deg)
        self._pub_heading.publish(heading_msg)

        gps_msg = NavSatFix()
        gps_msg.header.stamp = stamp
        gps_msg.header.frame_id = "base_link"
        if tlm.gps_valid:
            gps_msg.status.status = NavSatStatus.STATUS_FIX
            gps_msg.latitude = float(tlm.gps_lat)
            gps_msg.longitude = float(tlm.gps_lon)
            gps_msg.altitude = float(tlm.gps_alt_m)
        else:
            gps_msg.status.status = NavSatStatus.STATUS_NO_FIX
        self._pub_gps.publish(gps_msg)

    def destroy_node(self):
        self._driver.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VehicleBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
