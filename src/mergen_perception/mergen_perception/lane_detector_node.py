"""Şerit algılama ROS 2 düğümü (`dark_lane` veya `red_black` modu seçilebilir)."""

from __future__ import annotations

import cv2
import numpy as np
import rclpy
from mergen_interfaces.msg import LaneState
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from .dark_lane_core import DarkLaneConfig, DarkLaneDetector
from .red_black_lane_core import RedBlackLaneConfig, RedBlackLaneDetector


class LaneDetectorNode(Node):
    def __init__(self):
        super().__init__("lane_detector_node")

        self.declare_parameter("mode", "dark_lane")  # "dark_lane" | "red_black"
        self.declare_parameter("dark_threshold", 70)
        self.declare_parameter("camera_pitch_deg", 60.0)
        self.declare_parameter("camera_fov_h_deg", 50.0)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("image_topic", "/camera/image_raw")

        self._mode = str(self.get_parameter("mode").value)
        self._pub_debug_en = bool(self.get_parameter("publish_debug_image").value)
        image_topic = str(self.get_parameter("image_topic").value)

        if self._mode == "red_black":
            self._detector = RedBlackLaneDetector(
                RedBlackLaneConfig(
                    camera_pitch_deg=float(self.get_parameter("camera_pitch_deg").value),
                    camera_fov_h_deg=float(self.get_parameter("camera_fov_h_deg").value),
                )
            )
        else:
            self._detector = DarkLaneDetector(
                DarkLaneConfig(dark_threshold=int(self.get_parameter("dark_threshold").value))
            )

        self._pub_lane = self.create_publisher(LaneState, "/perception/lane", 10)
        self._pub_debug = self.create_publisher(
            CompressedImage, "/perception/lane_debug/compressed", 5
        )
        self.create_subscription(Image, image_topic, self._on_image, 5)
        self.get_logger().info(f"lane_detector_node hazır (mode={self._mode}, topic={image_topic})")

    def _on_image(self, msg: Image) -> None:
        if msg.encoding not in ("bgr8", "rgb8"):
            return
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        res = self._detector.process(frame, draw_debug=self._pub_debug_en)

        out = LaneState()
        out.header = msg.header
        out.detected = res.detected
        out.mode = res.mode
        out.state = res.state
        out.angle_deg = float(res.angle_deg)
        out.lateral_norm = float(res.lateral_norm)
        out.confidence = float(res.confidence)
        out.area_ratio = float(res.area_ratio)
        out.altitude_est_m = float(res.altitude_est_m)
        out.corner_detected = res.corner_detected
        out.corner_dir = int(res.corner_dir)
        out.corner_proximity = float(res.corner_proximity)
        out.corner_confidence = float(res.corner_confidence)
        out.reason = res.reason
        self._pub_lane.publish(out)

        if self._pub_debug_en and res.debug_image is not None:
            ok, buf = cv2.imencode(".jpg", res.debug_image, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                cmsg = CompressedImage()
                cmsg.header = msg.header
                cmsg.format = "jpeg"
                cmsg.data = buf.tobytes()
                self._pub_debug.publish(cmsg)


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
