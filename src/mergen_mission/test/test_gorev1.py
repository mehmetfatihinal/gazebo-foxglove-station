import math
import unittest

from mergen_mission.gorev1_fsm import G1State, Gorev1Config, Gorev1MissionFSM, WaypointTask
from mergen_sensors.ping360_core import kare_merkezi_bul, simulate_sonar_targets
from mergen_sim.flight_controller import GzFlightController
from mergen_sim.gorev1_layout import (
    GOREV1_SQUARES,
    ORIGIN_LAT,
    ORIGIN_LON,
    SQUARE_SIDE_M,
    all_buoy_ropes_xy,
    enu_to_latlon,
)


class TestGorev1(unittest.TestCase):
    def test_kare_merkezi_bul_with_4_and_3_ropes(self):
        # 4 köşeli 3m x 3m kare, merkez (0, 6)
        ropes = [(-1.5, 4.5), (1.5, 4.5), (1.5, 7.5), (-1.5, 7.5)]
        t4 = simulate_sonar_targets(0.0, 0.0, 0.0, ropes, max_range_m=15.0, width_deg=360.0)
        res4 = kare_merkezi_bul(t4, 0.0, 6.2)
        self.assertIsNotNone(res4)
        self.assertAlmostEqual(res4[0], 6.0, delta=0.05)
        self.assertAlmostEqual(res4[1], 0.0, delta=1.0)
        self.assertEqual(res4[2], 4)

        # 1 halat kapanmış olsa bile (3 köşe) köşegen orta noktası tam (0, 6) vermeli!
        t3 = simulate_sonar_targets(0.0, 0.0, 0.0, ropes[:3], max_range_m=15.0, width_deg=360.0)
        res3 = kare_merkezi_bul(t3, 0.0, 6.2)
        self.assertIsNotNone(res3)
        self.assertAlmostEqual(res3[0], 6.0, delta=0.05)
        self.assertAlmostEqual(res3[1], 0.0, delta=1.0)
        self.assertEqual(res3[2], 3)

    def test_full_closed_loop_gorev1_dvl_free_with_current_drift(self):
        """DVL olmadan akıntı altında 3/3 karesel alana su altından gidip doğru yerde yüzeye çıkmalı."""
        # Rastgele sıra: B (cam=False) -> C (cam=True) -> A (cam=True)
        order = [
            (1, GOREV1_SQUARES[1], False),
            (2, GOREV1_SQUARES[2], True),
            (3, GOREV1_SQUARES[0], True),
        ]
        wps = []
        centers = {}
        for idx, (_code, label, (cx, cy), _rgba), cam in order:
            lat, lon = enu_to_latlon(cx, cy)
            wps.append(WaypointTask(index=idx, lat=lat, lon=lon, camera_on=cam, label=label))
            centers[idx] = (cx, cy)

        fsm = Gorev1MissionFSM(ORIGIN_LAT, ORIGIN_LON, Gorev1Config(cruise_depth_m=1.8))
        fsm.load_plan(wps)
        fsm.start()

        ctrl = GzFlightController(max_depth_m=4.6)
        ctrl.depth_m = 0.2
        ctrl.yaw_compass_deg = 0.0
        ctrl.set_armed(True)

        buoys = all_buoy_ropes_xy()
        rx, ry, rz = 0.0, 0.0, -0.2
        yaw_enu = math.pi / 2.0  # Kuzey (+Y)
        cur_e, cur_n = 0.06, 0.04  # Gerçekçi DVL'siz deniz akıntısı!
        dt = 0.1
        photos_captured = []
        surfaced_positions = {}

        for step in range(2500):  # maks 250 s
            t = step * dt
            depth = max(0.0, -rz)
            compass = (90.0 - math.degrees(yaw_enu)) % 360.0
            ctrl.depth_m = depth
            ctrl.yaw_compass_deg = compass

            # Yalnızca yüzeydeyken GPS sinyali gelir!
            gps_fix = enu_to_latlon(rx, ry) if depth < 0.35 else None
            sonar = simulate_sonar_targets(rx, ry, compass, buoys, max_range_m=14.0, width_deg=360.0)

            out = fsm.step(dt, compass, depth, sonar, gps_fix)
            if out.target_depth_m is not None:
                ctrl.set_depth(out.target_depth_m)
            if out.capture_photo_wp is not None:
                photos_captured.append(out.capture_photo_wp)

            ctrl.set_cmd(out.surge, out.sway, 0.0, out.yaw_rate, t)
            vx, vy, vz, wz, _ = ctrl.compute(t)

            # Dünya eksenine çevir + deniz akıntısını ekle
            cyaw, syaw = math.cos(yaw_enu), math.sin(yaw_enu)
            rx += (vx * cyaw - vy * syaw + cur_e) * dt
            ry += (vx * syaw + vy * cyaw + cur_n) * dt
            rz = min(0.0, max(-4.8, rz + vz * dt))
            yaw_enu += wz * dt

            if out.state == "YUZEY_ISLEM" and out.active_wp not in surfaced_positions:
                surfaced_positions[out.active_wp] = (rx, ry)

            # Kural kontrolü: SEYIR ve KARE_MERKEZLE sırasında kesinlikle su altında kalmalı!
            if out.state in ("SEYIR", "KARE_MERKEZLE"):
                self.assertGreater(depth, 1.0, f"Geçişte yüzeye çıkıldı: depth={depth:.2f}")

            if fsm.state == G1State.BITTI:
                break

        self.assertEqual(fsm.state, G1State.BITTI, f"Görev bitmedi, durum={fsm.state}")
        # Tam olarak yalnızca camera_on=True olan WP2 ve WP3 fotoğraf çekmiş olmalı!
        self.assertEqual(photos_captured, [2, 3])
        # Her 3 çıkış noktası kendi 3m x 3m karesinin TAM İÇİNDE olmalı!
        half = SQUARE_SIDE_M * 0.5
        for idx, (cx, cy) in centers.items():
            sx, sy = surfaced_positions[idx]
            self.assertLessEqual(abs(sx - cx), half, f"WP{idx} X kare dışında: {sx:.2f} vs {cx:.2f}")
            self.assertLessEqual(abs(sy - cy), half, f"WP{idx} Y kare dışında: {sy:.2f} vs {cy:.2f}")
        score = fsm.score_summary()
        self.assertEqual(score["gorev_puani"], 100)
        self.assertGreater(score["sure_puani"], 50.0)


if __name__ == "__main__":
    unittest.main()
