import unittest

from mergen_navigation.dead_reckoning import (
    KonumKestirici,
    aci_farki,
    haversine_mesafe,
    kerteriz_derece,
    konum_geri_hesapla,
    konum_kaydir,
)


class TestDeadReckoning(unittest.TestCase):
    def test_haversine_and_back_calculation(self):
        a = (40.0, 29.0)
        b = konum_kaydir(*a, dogu_m=300.0, kuzey_m=400.0)
        dist = haversine_mesafe(*a, *b)
        brg = kerteriz_derece(*a, *b)
        self.assertAlmostEqual(dist, 500.0, delta=1.0)
        self.assertAlmostEqual(brg, 36.87, delta=0.2)

        back = konum_geri_hesapla(*b, kerteriz=brg, mesafe_m=dist)
        self.assertLess(haversine_mesafe(*a, *back), 1.0)

    def test_dead_reckoning_integration(self):
        k = KonumKestirici(40.0, 29.0, sapma_derece=0.0)
        for _ in range(100):
            k.guncelle(pusula_derece=45.0, ileri_hiz_ms=1.0, dt_s=1.0)
        dist, brg = k.hedefe(40.0, 29.0)
        self.assertAlmostEqual(dist, 100.0, delta=1.0)
        self.assertLess(abs(aci_farki(brg, 225.0)), 1.0)


if __name__ == "__main__":
    unittest.main()
