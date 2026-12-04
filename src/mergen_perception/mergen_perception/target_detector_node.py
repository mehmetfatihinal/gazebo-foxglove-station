"""YOLOv8 / TensorRT anomali ve hedef tespit + takip ROS 2 düğümü.

Özellikler:
  - Doğrudan `.pt` (MacBook CPU / Jetson CUDA) ve `.engine` (Jetson TensorRT) modellerini çalıştırır.
  - Yerleşik saf-Python `SimpleIoUTracker` ile harici `lap` kurulumu gerekmeden takip kimliği atar.
  - `/perception/targets` (TargetArray), `/perception/target_debug/compressed` (Foxglove kutulu görüntü)
    ve `/perception/anomalies_summary` (keşfedilen anomali şekilleri özeti) yayınlar.
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np
import rclpy
from mergen_interfaces.msg import TargetArray, TargetDetection
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from .yolo_tracker_core import RawDetection, SimpleIoUTracker


class TargetDetectorNode(Node):
    def __init__(self):
        super().__init__("target_detector_node")

        self.declare_parameter("model_path", "/ros2_ws/models/yolov8n_trained.pt")
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("conf_threshold", 0.35)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("device", "auto")
        self.declare_parameter("lock_lost_frames", 20)
        self.declare_parameter("max_fps", 5.0)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("image_topic", "/camera/image_raw")

        self._model = None
        self._names: dict[int, str] = {}
        self._device = "cpu"
        self._prev_ts: float | None = None
        self._last_proc_ts = 0.0
        self._fps = 0.0
        self._min_period = 1.0 / max(0.5, float(self.get_parameter("max_fps").value))
        self._tracker = SimpleIoUTracker(
            lock_lost_frames=int(self.get_parameter("lock_lost_frames").value)
        )

        self._pub_targets = self.create_publisher(TargetArray, "/perception/targets", 10)
        self._pub_summary = self.create_publisher(String, "/perception/anomalies_summary", 10)
        self._pub_debug = self.create_publisher(
            CompressedImage, "/perception/target_debug/compressed", 5
        )

        self._try_load_model()
        image_topic = str(self.get_parameter("image_topic").value)
        self.create_subscription(Image, image_topic, self._on_image, 5)

    def _try_load_model(self) -> None:
        model_path = os.path.expanduser(str(self.get_parameter("model_path").value))
        if not os.path.exists(model_path):
            self.get_logger().warn(f"YOLO model dosyası bulunamadı: {model_path}")
            return
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            self.get_logger().warn(
                f"ultralytics/torch kurulu değil ({exc}) — target_detector_node pasif modda bekliyor."
            )
            return

        req_dev = str(self.get_parameter("device").value)
        if req_dev == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = req_dev
        if self._device == "cpu":
            # CPU simülasyonunda PyTorch'un tüm çekirdekleri kilitleyip Gazebo/şerit takibini boğmasını önle
            torch.set_num_threads(min(2, max(1, os.cpu_count() or 2)))

        try:
            self._model = YOLO(model_path)
            self._names = {int(k): str(v) for k, v in self._model.names.items()}
            self.get_logger().info(
                f"target_detector_node hazır: model={model_path}, device={self._device}, "
                f"sınıflar={list(self._names.values())}"
            )
        except Exception as exc:
            self.get_logger().error(f"YOLO modeli yüklenemedi ({model_path}): {exc}")
            self._model = None

    def _on_image(self, msg: Image) -> None:
        if msg.encoding not in ("bgr8", "rgb8"):
            return
        now = time.perf_counter()
        if (now - self._last_proc_ts) < self._min_period:
            return
        self._last_proc_ts = now

        expected = msg.height * msg.width * 3
        if msg.width == 0 or msg.height == 0 or len(msg.data) < expected:
            return

        frame = np.frombuffer(msg.data[:expected], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame = frame.copy()
        h, w = frame.shape[:2]

        if self._model is None:
            if bool(self.get_parameter("publish_debug_image").value):
                cv2.putText(
                    frame,
                    "YOLO pasif (model/ultralytics bekleniyor)",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )
                self._pub_jpeg(frame, msg.header)
            return

        result = self._model.predict(
            frame,
            imgsz=int(self.get_parameter("imgsz").value),
            conf=float(self.get_parameter("conf_threshold").value),
            iou=float(self.get_parameter("iou_threshold").value),
            device=self._device,
            verbose=False,
        )[0]

        after = time.perf_counter()
        if self._prev_ts is not None and (after - self._prev_ts) > 0:
            inst = 1.0 / (after - self._prev_ts)
            self._fps = inst if self._fps == 0.0 else 0.85 * self._fps + 0.15 * inst
        self._prev_ts = after

        raw_dets: list[RawDetection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), g, c in zip(xyxy, confs, clss):
                raw_dets.append(
                    RawDetection(
                        class_name=self._names.get(int(c), str(int(c))),
                        confidence=float(g),
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                    )
                )

        tracked, locked_id, lock_state, newly_found = self._tracker.update(raw_dets, w, h)
        for cls_name in newly_found:
            conf = self._tracker.discovered_classes[cls_name]
            self.get_logger().info(f"[ANOMALİ KEŞFİ] Yeni şekil algılandı: {cls_name} (güven={conf:.2f})")

        dets_msg: list[TargetDetection] = []
        for t in tracked:
            d = TargetDetection()
            d.track_id = int(t.track_id)
            d.class_name = t.class_name
            d.confidence = float(t.confidence)
            d.dx = float(t.dx)
            d.dy = float(t.dy)
            d.area_ratio = float(t.area_ratio)
            d.bbox = [float(v) for v in t.bbox]
            dets_msg.append(d)

        out = TargetArray()
        out.header = msg.header
        out.targets = dets_msg
        out.locked_track_id = int(locked_id)
        out.lock_state = lock_state
        out.fps = float(self._fps)
        self._pub_targets.publish(out)

        discovered_str = ", ".join(
            f"{k}({v:.2f})" for k, v in self._tracker.discovered_classes.items()
        )
        self._pub_summary.publish(
            String(
                data=f"Anlık: {len(tracked)} | Toplam keşif ({len(self._tracker.discovered_classes)}): "
                + (discovered_str or "yok")
            )
        )

        if bool(self.get_parameter("publish_debug_image").value):
            vis = frame.copy()
            for t in tracked:
                x1, y1, x2, y2 = (int(v) for v in t.bbox)
                is_lock = t.track_id == locked_id
                col = (0, 255, 120) if is_lock else (0, 210, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                label = f"#{t.track_id} {t.class_name} {t.confidence:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), col, -1)
                cv2.putText(
                    vis,
                    label,
                    (x1 + 3, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 15, 15),
                    2,
                )

            # Üst bilgi bandı (FPS + keşfedilen anomali şekilleri)
            cv2.rectangle(vis, (0, 0), (w, 48), (16, 24, 36), -1)
            cv2.putText(
                vis,
                f"YOLO Anomali | {self._fps:.1f} FPS | Anlik: {len(tracked)} | Kesif: {len(self._tracker.discovered_classes)}",
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (120, 245, 255),
                1,
            )
            short_names = [k.replace("anomali_", "") for k in self._tracker.discovered_classes]
            cv2.putText(
                vis,
                "Bulunanlar: " + (", ".join(short_names) if short_names else "-"),
                (10, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (100, 255, 140),
                1,
            )
            self._pub_jpeg(vis, msg.header)

    def _pub_jpeg(self, img: np.ndarray, header) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            cmsg = CompressedImage()
            cmsg.header = header
            cmsg.format = "jpeg"
            cmsg.data = buf.tobytes()
            self._pub_debug.publish(cmsg)


def main(args=None):
    rclpy.init(args=args)
    node = TargetDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
