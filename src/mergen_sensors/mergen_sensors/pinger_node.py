"""Gerçek 45 kHz pasif hidrofon (TDOA) kartı ROS 2 düğümü.

Bağlantı kipleri (`connection` parametresi):
  - `"serial"` : USB/UART hidrofon kartı (ör. `/dev/ttyUSB0`, 115200 bps)
  - `"udp"`    : UDP soketinden gelen TDOA paketleri (`0.0.0.0:9095`)
  - `"fake"`   : Masaüstü test için sabit 1 PPS test kerterizi (`fake_bearing_deg`)

Yayınlanan Topic:
  - `/acoustic/pinger` (`mergen_interfaces/SonarTarget`): `bearing_deg` (+sağ/-sol), `range_m = 0.0`
"""

from __future__ import annotations

import socket
import threading

import rclpy
from mergen_interfaces.msg import SonarTarget
from rclpy.node import Node

from .pinger_core import normalize_bearing_deg, parse_pinger_line


class PingerNode(Node):
    def __init__(self):
        super().__init__("pinger_node")

        self.declare_parameter("connection", "serial")  # "serial" | "udp" | "fake"
        self.declare_parameter("serial_port", "/dev/ttyUSB0")
        self.declare_parameter("serial_baud", 115200)
        self.declare_parameter("udp_host", "0.0.0.0")
        self.declare_parameter("udp_port", 9095)
        self.declare_parameter("bearing_offset_deg", 0.0)
        self.declare_parameter("fake_bearing_deg", 0.0)

        self._conn_mode = str(self.get_parameter("connection").value)
        self._offset = float(self.get_parameter("bearing_offset_deg").value)
        self._fake_deg = float(self.get_parameter("fake_bearing_deg").value)
        self._running = True

        self._pub = self.create_publisher(SonarTarget, "/acoustic/pinger", 10)

        if self._conn_mode == "fake":
            self.create_timer(1.0, self._on_fake_timer)
        elif self._conn_mode == "udp":
            self._thread = threading.Thread(target=self._udp_loop, daemon=True)
            self._thread.start()
        elif self._conn_mode == "serial":
            self._thread = threading.Thread(target=self._serial_loop, daemon=True)
            self._thread.start()
        else:
            self.get_logger().warn(f"Bilinmeyen pinger connection={self._conn_mode!r}; yayın pasif")

        self.get_logger().info(f"pinger_node hazır (connection={self._conn_mode}, offset={self._offset:+.1f}°)")

    def _publish(self, bearing_deg: float, intensity: int) -> None:
        msg = SonarTarget()
        msg.bearing_deg = float(bearing_deg)
        msg.range_m = 0.0  # Pasif TDOA mesafe vermez, yalnızca kerteriz açısı!
        msg.intensity = int(intensity)
        self._pub.publish(msg)

    def _on_fake_timer(self) -> None:
        self._publish(normalize_bearing_deg(self._fake_deg + self._offset), 200)

    def _udp_loop(self) -> None:
        host = str(self.get_parameter("udp_host").value)
        port = int(self.get_parameter("udp_port").value)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.5)
        sock.bind((host, port))
        try:
            while self._running:
                try:
                    data, _addr = sock.recvfrom(1024)
                except socket.timeout:
                    continue
                parsed = parse_pinger_line(data.decode("utf-8", errors="ignore"), self._offset)
                if parsed is not None:
                    self._publish(*parsed)
        finally:
            sock.close()

    def _serial_loop(self) -> None:
        try:
            import serial
        except ImportError:
            self.get_logger().error("pyserial kurulu değil; serial pinger okunamıyor.")
            return
        port = str(self.get_parameter("serial_port").value)
        baud = int(self.get_parameter("serial_baud").value)
        try:
            ser = serial.Serial(port, baudrate=baud, timeout=0.5)
        except Exception as exc:
            self.get_logger().error(f"Pinger seri portu açılamadı ({port}): {exc}")
            return
        try:
            while self._running:
                raw = ser.readline().decode("utf-8", errors="ignore")
                parsed = parse_pinger_line(raw, self._offset)
                if parsed is not None:
                    self._publish(*parsed)
        finally:
            ser.close()

    def destroy_node(self):
        self._running = False
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PingerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
