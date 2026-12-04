import unittest

from mergen_hardware.driver_base import VehicleCommand
from mergen_hardware.fake_rov_driver import FakeRovDriver, allocate_8_thrusters


class TestFakeRovDriver(unittest.TestCase):
    def test_allocate_8_thrusters_surge_and_sway(self):
        # Tam ileri: tüm yatay motorlar +1, dikeyler 0
        eff = allocate_8_thrusters(surge=1.0, sway=0.0, heave=0.0, yaw_cw=0.0)
        self.assertEqual(eff[:4], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(eff[4:], [0.0, 0.0, 0.0, 0.0])

        # Dalış (heave=-1 -> dive=+1): tüm dikeyler +1
        eff_dive = allocate_8_thrusters(surge=0.0, sway=0.0, heave=-1.0, yaw_cw=0.0)
        self.assertEqual(eff_dive[4:], [1.0, 1.0, 1.0, 1.0])

    def test_arm_depth_turn_and_failsafe(self):
        drv = FakeRovDriver(cmd_timeout_s=0.5)
        drv.connect()
        ok, _ = drv.set_armed(True)
        self.assertTrue(ok)

        drv.set_depth(1.5)
        drv.turn_relative(90.0)
        for i in range(60):
            drv.step(0.1, i * 0.1)

        tlm = drv.read_telemetry()
        self.assertAlmostEqual(tlm.depth_m, 1.5, delta=0.15)
        self.assertAlmostEqual(tlm.yaw_deg, 90.0, delta=2.0)

        # Acil durdurma sonrası disarm ve motorlar 0
        drv.emergency_stop()
        tlm2 = drv.read_telemetry()
        self.assertFalse(tlm2.armed)
        self.assertTrue(tlm2.estop_active)
        self.assertEqual(tlm2.thruster_efforts, [0.0] * 8)

    def test_velocity_timeout_zeros_surge(self):
        drv = FakeRovDriver(cmd_timeout_s=0.5)
        drv.set_armed(True)
        drv.set_velocity(VehicleCommand(surge=0.8), now_s=1.0)
        drv.step(0.1, now_s=1.1)
        self.assertGreater(drv.read_telemetry().thruster_efforts[0], 0.5)

        # Zaman aşımından sonra yatay itki sıfırlanır
        drv.step(0.1, now_s=2.0)
        self.assertAlmostEqual(drv.read_telemetry().thruster_efforts[0], 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
