"""Tekil kamera düğümü: V4L2 / GStreamer / MP4 video / sentetik test karesi.

Kamera cihazını (/dev/video0) yalnız BU düğüm açar; şerit takibi, YOLO,
Foxglove Studio ve ros2 bag aynı anda `/camera/image_raw` veya
`/camera/image_raw/compressed` topic'ine abone olur.
"""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image


def _make_fake_pool_frame(width: int, height: int, tick: int) -> np.ndarray:
    """Video dosyası yoksa şerit takibini test etmek için sentetik havuz karesi."""
    img = np.full((height, width, 3), (175, 145, 70), dtype=np.uint8)
    # Hafif fayans ızgarası
    for x in range(0, width, 40):
        cv2.line(img, (x, 0), (x, height), (195, 165, 90), 1)
    for y in range(0, height, 40):
        cv2.line(img, (0, y), (width, y), (195, 165, 90), 1)
    # Hafif salınan siyah kulvar şeridi
    offset = int(35 * np.sin(tick * 0.05))
    cx = width // 2 + offset
    cv2.line(img, (cx - 12, 0), (cx + 12, height), (35, 35, 35), 26)
    cv2.putText(
        img,
        f"MERGENIYE FAKE CAM #{tick}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
    )
    return img


class CameraNode(Node):
    def __init__(self):
        super().__init__("camera_node")

        self.declare_parameter("source", "fake")  # "fake" | "0" | "/dev/video0" | "/data/videolar/havuz.mp4" | GStreamer
        self.declare_parameter("fps", 20.0)
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 360)
        self.declare_parameter("loop_video", True)
        self.declare_parameter("jpeg_quality", 75)
        self.declare_parameter("frame_id", "bottom_camera_link")
        self.declare_parameter("topic_prefix", "/camera")
        self.declare_parameter("publish_raw", True)
        self.declare_parameter("publish_compressed", True)

        self._source = str(self.get_parameter("source").value)
        self._fps = max(1.0, float(self.get_parameter("fps").value))
        self._width = int(self.get_parameter("width").value)
        self._height = int(self.get_parameter("height").value)
        self._loop = bool(self.get_parameter("loop_video").value)
        self._jpeg_q = int(self.get_parameter("jpeg_quality").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._topic_prefix = str(self.get_parameter("topic_prefix").value).rstrip("/") or "/camera"
        self._pub_raw_en = bool(self.get_parameter("publish_raw").value)
        self._pub_comp_en = bool(self.get_parameter("publish_compressed").value)

        self._pub_raw = self.create_publisher(Image, f"{self._topic_prefix}/image_raw", 5)
        self._pub_comp = self.create_publisher(
            CompressedImage, f"{self._topic_prefix}/image_raw/compressed", 5
        )

        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = True
        self._tick = 0
        self._cap = None
        self._is_file = False

        if self._source != "fake":
            self._open_capture()

        if self._cap is not None:
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
        else:
            self._thread = None

        self.create_timer(1.0 / self._fps, self._on_timer)
        self.get_logger().info(
            f"camera_node hazır: source={self._source}, fps={self._fps:.1f}, frame_id={self._frame_id}"
        )

    def _open_capture(self) -> None:
        src = self._source
        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
        elif "!" in src:
            cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
        elif src.startswith("/dev/video"):
            cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        else:
            if not os.path.exists(src) and "://" not in src:
                self.get_logger().warn(
                    f"Video kaynağı bulunamadı ({src}); sentetik 'fake' kameraya düşülüyor."
                )
                return
            cap = cv2.VideoCapture(src)
            self._is_file = "://" not in src

        if not cap.isOpened():
            self.get_logger().warn(
                f"Kamera açılamadı ({src}); sentetik 'fake' kameraya düşülüyor."
            )
            return
        self._cap = cap

    def _capture_loop(self) -> None:
        period = 1.0 / self._fps
        while self._running and self._cap is not None:
            t0 = time.perf_counter()
            ok, frame = self._cap.read()
            if not ok:
                if self._is_file and self._loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.1)
                continue
            with self._lock:
                self._latest_frame = frame
            if self._is_file:
                rem = period - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

    def _on_timer(self) -> None:
        self._tick += 1
        if self._cap is not None:
            with self._lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is None:
                return
        else:
            frame = _make_fake_pool_frame(self._width, self._height, self._tick)

        stamp = self.get_clock().now().to_msg()

        if self._pub_raw_en:
            h, w = frame.shape[:2]
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self._frame_id
            msg.height = h
            msg.width = w
            msg.encoding = "bgr8"
            msg.is_bigendian = False
            msg.step = w * 3
            msg.data = frame.tobytes()
            self._pub_raw.publish(msg)

        if self._pub_comp_en:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_q])
            if ok:
                cmsg = CompressedImage()
                cmsg.header.stamp = stamp
                cmsg.header.frame_id = self._frame_id
                cmsg.format = "jpeg"
                cmsg.data = buf.tobytes()
                self._pub_comp.publish(cmsg)

    def destroy_node(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
