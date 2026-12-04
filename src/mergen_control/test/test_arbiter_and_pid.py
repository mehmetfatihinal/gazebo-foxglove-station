import unittest

from mergen_control.arbiter import CommandArbiter, Twist4
from mergen_control.pid import PID


class TestArbiterAndPID(unittest.TestCase):
    def test_arbiter_priority_estop_over_manual_over_autonomy(self):
        arb = CommandArbiter(manual_timeout_s=0.5, manual_override_hold_s=1.0, autonomy_timeout_s=0.5)

        arb.update_autonomy(Twist4(surge=0.4), now_s=1.0)
        cmd, src = arb.select(now_s=1.1)
        self.assertEqual(src, "autonomy")
        self.assertAlmostEqual(cmd.surge, 0.4)

        # Pilot stick'e dokunur -> manuel hemen baskılar
        arb.update_manual(Twist4(surge=-0.6), now_s=1.2)
        cmd, src = arb.select(now_s=1.3)
        self.assertEqual(src, "manual")
        self.assertAlmostEqual(cmd.surge, -0.6)

        # E-STOP her şeyi sıfırlar
        arb.set_estop(True)
        cmd, src = arb.select(now_s=1.35)
        self.assertEqual(src, "estop")
        self.assertEqual(cmd, Twist4())

        # E-STOP kalkıp manuel zaman aşımına uğrayınca otonoma geri döner
        arb.set_estop(False)
        arb.update_autonomy(Twist4(surge=0.3), now_s=3.0)
        cmd, src = arb.select(now_s=3.1)
        self.assertEqual(src, "autonomy")
        self.assertAlmostEqual(cmd.surge, 0.3)

    def test_pid_clamping_and_anti_windup(self):
        pid = PID(kp=1.0, ki=0.5, kd=0.1, output_limit=1.0, integral_limit=0.5)
        for _ in range(100):
            out = pid.update(2.0, dt=0.1)
        self.assertLessEqual(out, 1.0)
        self.assertLessEqual(pid.i, 0.5001)


if __name__ == "__main__":
    unittest.main()
