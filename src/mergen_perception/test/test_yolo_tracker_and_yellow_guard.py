import unittest

import cv2
import numpy as np

from mergen_perception.red_black_lane_core import RedBlackLaneDetector
from mergen_perception.yolo_tracker_core import RawDetection, SimpleIoUTracker


class TestYoloTrackerAndYellowGuard(unittest.TestCase):
    def test_iou_tracker_tracks_id_and_catalogs_anomalies(self):
        tr = SimpleIoUTracker()
        dets1 = [RawDetection("anomali_yildiz", 0.85, (100.0, 100.0, 200.0, 200.0))]
        res1, lid1, state1, found1 = tr.update(dets1, 640, 360)
        self.assertEqual(len(res1), 1)
        self.assertEqual(lid1, res1[0].track_id)
        self.assertEqual(state1, "locked")
        self.assertEqual(found1, ["anomali_yildiz"])

        # Biraz kaymış ikinci kare -> aynı track_id korunmalı, yeni keşif boş olmalı
        dets2 = [RawDetection("anomali_yildiz", 0.91, (108.0, 104.0, 208.0, 204.0))]
        res2, lid2, state2, found2 = tr.update(dets2, 640, 360)
        self.assertEqual(res2[0].track_id, lid1)
        self.assertEqual(found2, [])
        self.assertAlmostEqual(tr.discovered_classes["anomali_yildiz"], 0.91)

        # Yeni şekil (yonca) girince kataloğa eklenmeli
        dets3 = [RawDetection("anomali_yonca", 0.88, (400.0, 120.0, 500.0, 220.0))]
        res3, _lid3, _state3, found3 = tr.update(dets3, 640, 360)
        self.assertEqual(found3, ["anomali_yonca"])
        self.assertIn("anomali_yonca", tr.discovered_classes)

    def test_red_black_lane_ignores_nearby_dim_and_bright_yellow(self):
        det = RedBlackLaneDetector()
        for yellow_bgr in ((15, 225, 250), (20, 200, 225)):  # parlak ve hafif loş sarı
            det.reset()
            img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
            cv2.rectangle(img, (290, 0), (350, 360), (30, 30, 225), -1)
            cv2.rectangle(img, (314, 0), (326, 360), (15, 15, 15), -1)
            cv2.circle(img, (465, 210), 55, yellow_bgr, -1)
            for _ in range(3):
                m = det.process(img, draw_debug=False)
            self.assertTrue(m.detected)
            self.assertFalse(m.corner_detected)
            self.assertLess(abs(m.lateral_norm), 0.12)

    def test_red_black_lane_bridges_yellow_anomaly_directly_on_lane(self):
        det = RedBlackLaneDetector()
        for cy in range(110, 345, 15):
            det.reset()
            img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
            cv2.rectangle(img, (290, 0), (350, 360), (30, 30, 225), -1)
            cv2.rectangle(img, (314, 0), (326, 360), (15, 15, 15), -1)
            # Sarı kare doğrudan kırmızı-siyah şeridi ortadan bölsün
            cv2.rectangle(img, (272, cy - 42), (368, cy + 42), (15, 225, 250), -1)
            for _ in range(3):
                m = det.process(img, draw_debug=False)
            self.assertTrue(m.detected, f"cy={cy} konumunda şerit koptu: {m.reason}")
            self.assertFalse(m.corner_detected, f"cy={cy} konumunda sahte köşe tetiklendi")
            self.assertLess(abs(m.lateral_norm), 0.10)

    def test_red_black_lane_ignores_navy_tiles_and_crossing_navy_bands(self):
        det = RedBlackLaneDetector()
        img = np.full((360, 640, 3), (235, 245, 250), dtype=np.uint8)
        # Sol tarafta büyük koyu lacivert + kobalt mavi fayans blokları (kullanıcının havuz senaryosu)
        cv2.rectangle(img, (40, 40), (220, 175), (240, 125, 70), -1)   # kobalt fayans
        cv2.rectangle(img, (40, 185), (220, 355), (114, 37, 18), -1)   # koyu lacivert fayans
        # Şeridi dikine kesen koyu lacivert yüzme havuzu kulvar bandı
        cv2.rectangle(img, (0, 175), (640, 235), (105, 34, 15), -1)
        # Sağda gerçek kırmızı-siyah şerit (x=470 merkezli -> lateral_norm pozitif olmalı!)
        cv2.rectangle(img, (440, 0), (500, 360), (45, 55, 230), -1)
        cv2.rectangle(img, (464, 0), (476, 360), (16, 16, 12), -1)

        for _ in range(3):
            m = det.process(img, draw_debug=False)

        self.assertTrue(m.detected, f"Lacivert fayans/bant varken şerit kaybedildi: {m.reason}")
        self.assertFalse(m.corner_detected, "Enine lacivert bant sahte köşe tetiklememeli")
        # Şerit görüntünün sağında (+0.47 civarı); sol taraftaki lacivert fayanslara (-0.44) atlamamalı!
        self.assertGreater(m.lateral_norm, 0.30)
        self.assertLess(abs(m.angle_deg), 12.0)

    def test_red_black_lane_ignores_pitch_black_tile_away_from_red(self):
        det = RedBlackLaneDetector()
        img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
        # Sol tarafta zifiri siyah gider/gölge karesi (sıfır kırmızı komşuluğu)
        cv2.rectangle(img, (60, 140), (210, 340), (12, 12, 12), -1)
        # Sağda gerçek kırmızı-siyah şerit
        cv2.rectangle(img, (450, 0), (510, 360), (40, 45, 225), -1)
        cv2.rectangle(img, (474, 0), (486, 360), (14, 14, 14), -1)

        for _ in range(3):
            m = det.process(img, draw_debug=False)

        self.assertTrue(m.detected)
        self.assertGreater(m.lateral_norm, 0.30)

    def test_safety_gate_refuses_to_follow_without_red(self):
        """Kırmızı yoksa ne lacivert fayansı ne de zifiri siyah şeridi takip etmemeli."""
        det = RedBlackLaneDetector()
        img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
        # Çok sayıda lacivert/kobalt fayans + enine lacivert bant + ortada kırmızısız zifiri siyah şerit!
        cv2.rectangle(img, (40, 60), (160, 200), (114, 37, 18), -1)
        cv2.rectangle(img, (460, 120), (580, 280), (200, 120, 65), -1)
        cv2.rectangle(img, (0, 160), (640, 215), (105, 34, 15), -1)
        cv2.rectangle(img, (300, 0), (340, 360), (12, 12, 12), -1)  # Kırmızısız siyah çizgi!

        for _ in range(3):
            m = det.process(img, draw_debug=False)

        self.assertFalse(m.detected, "Kırmızı doğrulaması yokken siyah şerit/lacivert fayans takip edildi!")
        self.assertEqual(m.reason, "kirmizi dogrulamasi yok")

    def test_safety_gate_refuses_plain_red_without_black_cable(self):
        """Sadece kırmızı bir nesne (ör. kırmızı şamandıra) varsa siyah kablo olmadan takip etmemeli."""
        det = RedBlackLaneDetector()
        img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
        cv2.rectangle(img, (290, 0), (350, 360), (40, 45, 225), -1)  # Siyah çekirdek yok!

        for _ in range(3):
            m = det.process(img, draw_debug=False)

        self.assertFalse(m.detected, "Siyah kablo olmadan düz kırmızı nesne takip edildi!")
        self.assertEqual(m.reason, "kirmizi var, siyah kablo yok")

    def test_90_deg_corner_detected_amidst_navy_tiles(self):
        """Lacivert fayansların tam ortasındaki 90° kırmızı-siyah köşeyi doğru yönle yakalamalı."""
        det = RedBlackLaneDetector()
        # Önce düz bacak ile _g_ref referans genişliği otursun
        straight = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
        cv2.rectangle(straight, (60, 120), (190, 280), (114, 37, 18), -1)
        cv2.rectangle(straight, (290, 0), (350, 360), (50, 55, 232), -1)
        cv2.rectangle(straight, (314, 0), (326, 360), (15, 15, 15), -1)
        for _ in range(4):
            m0 = det.process(straight, draw_debug=False)
        self.assertTrue(m0.detected)
        self.assertFalse(m0.corner_detected)

        # Şimdi üst bölgede sağa (+1) 90° dönen kırmızı-siyah köşe + etrafında lacivert fayanslar
        corner_img = np.full((360, 640, 3), (215, 195, 145), dtype=np.uint8)
        cv2.rectangle(corner_img, (40, 100), (190, 310), (114, 37, 18), -1)
        cv2.rectangle(corner_img, (290, 130), (350, 360), (50, 55, 232), -1)
        cv2.rectangle(corner_img, (290, 115), (600, 175), (50, 55, 232), -1)
        cv2.rectangle(corner_img, (314, 140), (326, 360), (15, 15, 15), -1)
        cv2.rectangle(corner_img, (314, 140), (600, 152), (15, 15, 15), -1)
        for _ in range(4):
            mc = det.process(corner_img, draw_debug=False)
        self.assertTrue(mc.detected)
        self.assertTrue(mc.corner_detected, "Lacivert fayanslar varken 90° köşe algılanamadı!")
        self.assertEqual(mc.corner_dir, 1)


if __name__ == "__main__":
    unittest.main()
