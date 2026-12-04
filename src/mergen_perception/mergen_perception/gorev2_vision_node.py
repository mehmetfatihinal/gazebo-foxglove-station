"""TEKNOFEST 2026 Yıldızlar — Görev 2.1 ön kamera algılama + canlı 2B prizma açılım düğümü.

Abone:
  - `/front_camera/image_raw` (Image)
  - `/auv/state` (VehicleState -> pusula açısı)
  - `/mission/status` (String -> aktif aşama bilgisi)

Yayınlar:
  - `/perception/gorev2_json` (String): Kapı + prizma + açılım durumu (mission_manager için)
  - `/perception/gorev2_debug/compressed` (CompressedImage): Kapı & Prizma A/B/C canlı kutulu görüntü
  - `/perception/prism_unfolding/compressed` (CompressedImage): Canlı 2B eşkenar üçgen açılım diyagramı!
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import rclpy
from mergen_interfaces.msg import VehicleState
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from .gorev2_vision_core import (
    GateColorConfig,
    GateDetector,
    HoopColorConfig,
    HoopDetector,
    PrismColorConfig,
    PrismFaceClassifier,
    PrismUnfoldingSolver,
    render_gorev22_scoreboard,
)


class Gorev2VisionNode(Node):
    def __init__(self):
        super().__init__("gorev2_vision_node")
        self.declare_parameter("output_dir", "/ros2_ws/gorev2_sonuclar")
        self.declare_parameter("min_votes_per_face", 3)
        self.declare_parameter("mission_variant", "2.1")  # "2.1" (Prizma) | "2.2" (Yeşil Halka)
        self.declare_parameter("image_topic", "/front_camera/image_raw")

        # Saha kalibrasyonu için buyuk_rov.yaml'dan ayarlanabilir renk eşikleri (kod derlemeden!)
        gate_def, hoop_def, prism_def = GateColorConfig(), HoopColorConfig(), PrismColorConfig()
        self.declare_parameter("gate_v_min", gate_def.v_min)
        self.declare_parameter("gate_v_max", gate_def.v_max)
        self.declare_parameter("gate_r_max", gate_def.r_max)
        self.declare_parameter("gate_b_minus_r_min", gate_def.b_minus_r_min)
        self.declare_parameter("gate_fill_ratio_max", gate_def.fill_ratio_max)

        self.declare_parameter("hoop_h_min", hoop_def.h_min)
        self.declare_parameter("hoop_h_max", hoop_def.h_max)
        self.declare_parameter("hoop_s_min", hoop_def.s_min)
        self.declare_parameter("hoop_v_min", hoop_def.v_min)
        self.declare_parameter("hoop_g_minus_r_min", hoop_def.g_minus_r_min)
        self.declare_parameter("hoop_g_minus_b_min", hoop_def.g_minus_b_min)
        self.declare_parameter("hoop_fill_ratio_max", hoop_def.fill_ratio_max)

        self.declare_parameter("prism_red_h_lo", prism_def.red_h_lo)
        self.declare_parameter("prism_red_h_hi", prism_def.red_h_hi)
        self.declare_parameter("prism_red_s_min", prism_def.red_s_min)
        self.declare_parameter("prism_red_v_min", prism_def.red_v_min)
        self.declare_parameter("prism_red_margin", prism_def.red_margin)
        self.declare_parameter("prism_green_h_min", prism_def.green_h_min)
        self.declare_parameter("prism_green_h_max", prism_def.green_h_max)
        self.declare_parameter("prism_green_s_min", prism_def.green_s_min)
        self.declare_parameter("prism_green_v_min", prism_def.green_v_min)
        self.declare_parameter("prism_green_r_margin", prism_def.green_r_margin)
        self.declare_parameter("prism_green_b_margin", prism_def.green_b_margin)
        self.declare_parameter("prism_blue_h_min", prism_def.blue_h_min)
        self.declare_parameter("prism_blue_h_max", prism_def.blue_h_max)
        self.declare_parameter("prism_blue_s_min", prism_def.blue_s_min)
        self.declare_parameter("prism_blue_v_min", prism_def.blue_v_min)
        self.declare_parameter("prism_blue_r_margin", prism_def.blue_r_margin)
        self.declare_parameter("prism_blue_g_margin", prism_def.blue_g_margin)
        self.declare_parameter("prism_white_s_max", prism_def.white_s_max)
        self.declare_parameter("prism_white_v_min", prism_def.white_v_min)

        gate_cfg = GateColorConfig(
            v_min=int(self.get_parameter("gate_v_min").value),
            v_max=int(self.get_parameter("gate_v_max").value),
            r_max=float(self.get_parameter("gate_r_max").value),
            b_minus_r_min=float(self.get_parameter("gate_b_minus_r_min").value),
            fill_ratio_max=float(self.get_parameter("gate_fill_ratio_max").value),
        )
        hoop_cfg = HoopColorConfig(
            h_min=int(self.get_parameter("hoop_h_min").value),
            h_max=int(self.get_parameter("hoop_h_max").value),
            s_min=int(self.get_parameter("hoop_s_min").value),
            v_min=int(self.get_parameter("hoop_v_min").value),
            g_minus_r_min=float(self.get_parameter("hoop_g_minus_r_min").value),
            g_minus_b_min=float(self.get_parameter("hoop_g_minus_b_min").value),
            fill_ratio_max=float(self.get_parameter("hoop_fill_ratio_max").value),
        )
        prism_cfg = PrismColorConfig(
            red_h_lo=int(self.get_parameter("prism_red_h_lo").value),
            red_h_hi=int(self.get_parameter("prism_red_h_hi").value),
            red_s_min=int(self.get_parameter("prism_red_s_min").value),
            red_v_min=int(self.get_parameter("prism_red_v_min").value),
            red_margin=float(self.get_parameter("prism_red_margin").value),
            green_h_min=int(self.get_parameter("prism_green_h_min").value),
            green_h_max=int(self.get_parameter("prism_green_h_max").value),
            green_s_min=int(self.get_parameter("prism_green_s_min").value),
            green_v_min=int(self.get_parameter("prism_green_v_min").value),
            green_r_margin=float(self.get_parameter("prism_green_r_margin").value),
            green_b_margin=float(self.get_parameter("prism_green_b_margin").value),
            blue_h_min=int(self.get_parameter("prism_blue_h_min").value),
            blue_h_max=int(self.get_parameter("prism_blue_h_max").value),
            blue_s_min=int(self.get_parameter("prism_blue_s_min").value),
            blue_v_min=int(self.get_parameter("prism_blue_v_min").value),
            blue_r_margin=float(self.get_parameter("prism_blue_r_margin").value),
            blue_g_margin=float(self.get_parameter("prism_blue_g_margin").value),
            white_s_max=int(self.get_parameter("prism_white_s_max").value),
            white_v_min=int(self.get_parameter("prism_white_v_min").value),
        )

        self._out_dir = Path(str(self.get_parameter("output_dir").value)).expanduser()
        self._variant = str(self.get_parameter("mission_variant").value)
        image_topic = str(self.get_parameter("image_topic").value)
        self._gate_det = GateDetector(gate_cfg)
        self._hoop_det = HoopDetector(hoop_cfg)
        self._prism_det = PrismFaceClassifier(prism_cfg)
        self._solver = PrismUnfoldingSolver(
            min_votes_per_face=int(self.get_parameter("min_votes_per_face").value)
        )
        self._compass_deg = 0.0
        self._mission_status = ""
        self._last_hoop_detected = False
        self._saved_unfolding = False

        self._pub_json = self.create_publisher(String, "/perception/gorev2_json", 10)
        self._pub_debug = self.create_publisher(CompressedImage, "/perception/gorev2_debug/compressed", 5)
        self._pub_unfold = self.create_publisher(
            CompressedImage, "/perception/prism_unfolding/compressed", 5
        )

        self.create_subscription(Image, image_topic, self._on_image, 5)
        self.create_subscription(VehicleState, "/auv/state", self._on_state, 10)
        self.create_subscription(String, "/mission/status", self._on_status, 10)
        self.create_timer(1.0, self._pub_unfolding_timer)
        self.get_logger().info(f"gorev2_vision_node hazır (variant={self._variant}, topic={image_topic})")

    def _on_state(self, msg: VehicleState) -> None:
        self._compass_deg = float(msg.yaw_deg)

    def _on_status(self, msg: String) -> None:
        self._mission_status = msg.data

    def _pub_jpeg(self, img: np.ndarray, pub, header=None) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            c = CompressedImage()
            if header is not None:
                c.header = header
            else:
                c.header.stamp = self.get_clock().now().to_msg()
            c.format = "jpeg"
            c.data = buf.tobytes()
            pub.publish(c)

    def _pub_unfolding_timer(self) -> None:
        if self._variant == "2.2":
            st = self._mission_status
            gate_ok = any(k in st for k in ("HALKA_ARA", "HALKA_GECIS", "HALKA_CIKIS", "BITTI"))
            hoop_ok = "BITTI" in st and "70" in st
            board = render_gorev22_scoreboard(gate_ok, hoop_ok, self._last_hoop_detected, st)
            self._pub_jpeg(board, self._pub_unfold)
            return

        unfold_img = self._solver.render_unfolding_image(self._mission_status)
        self._pub_jpeg(unfold_img, self._pub_unfold)
        if self._solver.is_solved() and not self._saved_unfolding:
            self._saved_unfolding = True
            self._out_dir.mkdir(parents=True, exist_ok=True)
            png_path = self._out_dir / "prizma_acilimi.png"
            json_path = self._out_dir / "prizma_acilimi.json"
            cv2.imwrite(str(png_path), unfold_img)
            json_path.write_text(
                json.dumps({"faces_clockwise": self._solver.locked_faces()}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self.get_logger().info(f"[PRİZMA ÇÖZÜLDÜ!] 2B açılım kaydedildi: {png_path}")

    def _on_image(self, msg: Image) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        expected = msg.height * msg.width * 3
        if msg.width == 0 or msg.height == 0 or len(msg.data) < expected:
            return
        frame = np.frombuffer(msg.data[:expected], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else frame.copy()

        gate = self._gate_det.process(frame)
        hoop = self._hoop_det.process(frame) if self._variant == "2.2" else None
        self._last_hoop_detected = bool(hoop and hoop.detected)
        prism = self._prism_det.process(frame) if self._variant != "2.2" else None

        # Prizma yüzü yeterince ortalanmış ve yakınsa oy olarak kaydet (Görev 2.1)
        if prism is not None and prism.detected and prism.letter and abs(prism.dx) < 0.42 and prism.area_ratio >= 0.025:
            prev_n = len(self._solver.locked_faces())
            self._solver.add_observation(self._compass_deg, prism.color, prism.letter, prism.letter_conf)
            now_faces = self._solver.locked_faces()
            if len(now_faces) > prev_n:
                self.get_logger().info(
                    f"[PRİZMA YÜZ KİLİDİ] ({len(now_faces)}/3): {now_faces[-1]}"
                )

        faces = self._solver.locked_faces()
        payload = {
            "variant": self._variant,
            "gate": {
                "detected": gate.detected,
                "dx": round(gate.dx, 3),
                "dy": round(gate.dy, 3),
                "width_norm": round(gate.width_norm, 3),
            },
            "hoop": {
                "detected": bool(hoop and hoop.detected),
                "dx": round(hoop.dx, 3) if hoop else 0.0,
                "dy": round(hoop.dy, 3) if hoop else 0.0,
                "width_norm": round(hoop.width_norm, 3) if hoop else 0.0,
                "height_norm": round(hoop.height_norm, 3) if hoop else 0.0,
            },
            "prism": {
                "detected": bool(prism and prism.detected),
                "color": prism.color if prism else "",
                "letter": prism.letter if prism else "",
                "letter_conf": round(prism.letter_conf, 2) if prism else 0.0,
                "dx": round(prism.dx, 3) if prism else 0.0,
                "dy": round(prism.dy, 3) if prism else 0.0,
                "area_ratio": round(prism.area_ratio, 4) if prism else 0.0,
            },
            "faces_locked": len(faces),
            "solved": self._solver.is_solved(),
            "faces": faces,
        }
        self._pub_json.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        # Foxglove görsel hata ayıklama çizimi
        vis = frame.copy()
        h, w = vis.shape[:2]
        if gate.detected:
            x1, y1, x2, y2 = gate.bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
            gx = int((gate.dx * 0.5 + 0.5) * w)
            gy = int((gate.dy * 0.5 + 0.5) * h)
            cv2.drawMarker(vis, (gx, gy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(
                vis,
                f"KAPI dx={gate.dx:+.2f} dy={gate.dy:+.2f} w={gate.width_norm:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 200, 255),
                2,
            )

        if hoop is not None and hoop.detected:
            hx1, hy1, hx2, hy2 = hoop.bbox
            cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (60, 255, 95), 2)
            cv2.circle(vis, hoop.center_px, max(6, hoop.radius_px), (80, 255, 120), 2)
            cv2.drawMarker(vis, hoop.center_px, (0, 255, 180), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(
                vis,
                f"YESIL HALKA dx={hoop.dx:+.2f} dy={hoop.dy:+.2f} w={hoop.width_norm:.2f}",
                (hx1, max(20, hy1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (80, 255, 120),
                2,
            )

        if prism is not None and prism.detected:
            x1, y1, x2, y2 = prism.bbox
            col_bgr = {"mavi": (255, 175, 40), "kirmizi": (60, 60, 255), "yesil": (60, 240, 80)}.get(
                prism.color, (255, 255, 255)
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), col_bgr, 2)
            if prism.letter:
                lx1, ly1, lx2, ly2 = prism.letter_bbox
                cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (255, 255, 255), 2)
            lbl = (
                f"PRIZMA: {prism.color.upper()} -> {prism.letter} ({prism.letter_conf:.2f})"
                if prism.letter
                else f"PRIZMA: {prism.color.upper()} (harf okunuyor)"
            )
            cv2.putText(vis, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_bgr, 2)

        cv2.rectangle(vis, (0, 0), (w, 30), (14, 22, 34), -1)
        if self._variant == "2.2":
            banner = f"Gorev 2.2 (Secmeli 2) | Kapi={'OK' if gate.detected else '-'} | Yesil Halka={'OK' if (hoop and hoop.detected) else '-'}"
            bcol = (95, 255, 145) if (hoop and hoop.detected) else (120, 230, 255)
        else:
            banner = (
                f"Gorev 2.1 | Yuzler: {len(faces)}/3 | "
                + (" ".join(f"{f['color']}={f['letter']}" for f in faces) or "taranıyor")
            )
            bcol = (95, 255, 145) if self._solver.is_solved() else (120, 230, 255)
        cv2.putText(vis, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, bcol, 1)
        self._pub_jpeg(vis, self._pub_debug, msg.header)


def main(args=None):
    rclpy.init(args=args)
    node = Gorev2VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
