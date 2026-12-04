import unittest

from mergen_sensors.ping360_core import (
    Hedef,
    OrbitDenetleyici,
    kumele,
    merkez_halati,
    simulate_sonar_targets,
)


class TestPing360Core(unittest.TestCase):
    def test_cluster_and_center_rope(self):
        raw = [
            Hedef(aci_derece=10.0, mesafe_m=5.0, siddet=150),
            Hedef(aci_derece=12.0, mesafe_m=5.2, siddet=220),
            Hedef(aci_derece=-20.0, mesafe_m=8.0, siddet=180),
        ]
        cl = kumele(raw)
        self.assertEqual(len(cl), 2)
        self.assertEqual(max(h.siddet for h in cl), 220)

        # 5 halatlı karede merkez halatı bulunmalı
        square = [
            Hedef(aci_derece=-15, mesafe_m=10.0, siddet=200),
            Hedef(aci_derece=15, mesafe_m=10.0, siddet=200),
            Hedef(aci_derece=-10, mesafe_m=16.0, siddet=200),
            Hedef(aci_derece=10, mesafe_m=16.0, siddet=200),
            Hedef(aci_derece=0, mesafe_m=13.0, siddet=200),
        ]
        mid = merkez_halati(square)
        self.assertEqual(mid.mesafe_m, 13.0)

    def test_orbit_and_sim_scanner(self):
        orbit = OrbitDenetleyici(yaricap_m=3.0)
        turn, fwd = orbit.guncelle(Hedef(aci_derece=90.0, mesafe_m=3.0, siddet=200))
        self.assertAlmostEqual(turn, 0.0)
        self.assertAlmostEqual(fwd, 0.5)

        hits = simulate_sonar_targets(0.0, 0.0, 0.0, [(0.0, 10.0), (0.0, 50.0)], max_range_m=20.0)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].aci_derece, 0.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
