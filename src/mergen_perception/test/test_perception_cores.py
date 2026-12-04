import unittest

import cv2
import numpy as np

from mergen_perception.dark_lane_core import DarkLaneDetector
from mergen_perception.red_black_lane_core import RedBlackLaneDetector
from mergen_sim.sea_environment import UnderwaterOpticsFilter, sea_config_for_level


class TestPerceptionCores(unittest.TestCase):
    def test_dark_lane_detector_finds_vertical_lane(self):
        img = np.full((360, 640, 3), (180, 150, 80), dtype=np.uint8)
        cv2.line(img, (340, 0), (360, 360), (30, 30, 30), 30)

        det = DarkLaneDetector()
        res = det.process(img, draw_debug=True)
        self.assertTrue(res.detected)
        self.assertEqual(res.state, "tracking")
        self.assertGreater(res.lateral_norm, 0.0)  # şerit merkezin sağında
        self.assertIsNotNone(res.debug_image)

    def test_red_black_lane_detector_finds_stripe(self):
        img = np.full((360, 640, 3), (180, 170, 120), dtype=np.uint8)
        # 15 cm kırmızı tahta + ortada siyah çekirdek (BGR)
        cv2.rectangle(img, (295, 60), (345, 360), (30, 30, 210), -1)
        cv2.rectangle(img, (315, 60), (325, 360), (20, 20, 20), -1)

        det = RedBlackLaneDetector()
        res = det.process(img, draw_debug=True)
        self.assertTrue(res.detected)
        self.assertAlmostEqual(res.lateral_norm, 0.0, delta=0.15)
        self.assertAlmostEqual(res.angle_deg, 0.0, delta=5.0)

    def test_lane_detectors_work_under_harsh_sea_optics_and_reject_navy(self):
        sc = sea_config_for_level("harsh", seed=3)
        opt = UnderwaterOpticsFilter(sc, seed=3)

        # Kırmızı-siyah şerit + koyu lacivert fayans tuzakları (harsh deniz optiği altında)
        img_rb = np.full((360, 640, 3), (185, 165, 118), dtype=np.uint8)
        cv2.rectangle(img_rb, (80, 120), (160, 220), (56, 20, 9), -1)
        cv2.rectangle(img_rb, (285, 60), (355, 359), (26, 26, 195), -1)
        cv2.rectangle(img_rb, (312, 60), (328, 359), (12, 12, 12), -1)
        rb_res = RedBlackLaneDetector().process(opt.apply(img_rb, 2.0), draw_debug=False)
        self.assertTrue(rb_res.detected, f"Harsh denizde kırmızı-siyah şerit koptu: {rb_res.reason}")
        self.assertLess(abs(rb_res.lateral_norm), 0.15)

        # Kırmızısız yalnızca lacivert fayans -> harsh denizde de kesin reddedilmeli!
        img_nv = np.full((360, 640, 3), (185, 165, 118), dtype=np.uint8)
        cv2.rectangle(img_nv, (285, 60), (355, 359), (56, 20, 9), -1)
        self.assertFalse(RedBlackLaneDetector().process(opt.apply(img_nv, 2.0), draw_debug=False).detected)

        # Siyah kulvar şeridi (harsh deniz optiği altında)
        img_dk = np.full((360, 640, 3), (185, 165, 118), dtype=np.uint8)
        cv2.rectangle(img_dk, (295, 40), (345, 359), (14, 14, 18), -1)
        dk_res = DarkLaneDetector().process(opt.apply(img_dk, 2.0), draw_debug=False)
        self.assertTrue(dk_res.detected)


if __name__ == "__main__":
    unittest.main()
