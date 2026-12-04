import math
import unittest

from mergen_mission.lane_mission_fsm import (
    LaneMissionConfig,
    LaneMissionFSM,
    LaneObservation,
)
from mergen_mission.open_water_fsm import Durum, GorevPlani, OpenWaterMissionFSM
from mergen_navigation.dead_reckoning import konum_kaydir
from mergen_sensors.ping360_core import simulate_sonar_targets


class _SimOpenWaterVehicle:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 30.0
        self.depth = 0.0
        self.target_depth = 0.0
        self.fwd = 0.0
        self.turn = 0.0
        self.off = False

    def pusula_derece(self):
        return self.yaw

    def derinlik_m(self):
        return self.depth

    def derinlik_ayarla(self, m):
        self.target_depth = m

    def sur(self, ileri, donus_cw):
        self.fwd, self.turn, self.off = ileri, donus_cw, False

    def motor_kes(self):
        self.fwd = self.turn = 0.0
        self.off = True

    def step(self, dt):
        if self.off:
            self.depth = max(0.0, self.depth - 0.25 * dt)
            return
        self.depth += max(-0.3 * dt, min(0.3 * dt, self.target_depth - self.depth))
        self.yaw = (self.yaw + self.turn * 40.0 * dt) % 360.0
        self.x += self.fwd * dt * math.sin(math.radians(self.yaw))
        self.y += self.fwd * dt * math.cos(math.radians(self.yaw))


class TestMissions(unittest.TestCase):
    def test_lane_mission_corner_and_track(self):
        fsm = LaneMissionFSM(LaneMissionConfig(mode="red_black_track", corner_cooldown_s=1.0))
        fsm.start(0.0)
        obs = LaneObservation(detected=True, angle_deg=10.0, lateral_norm=0.2, confidence=0.8)
        out = fsm.step(obs, 0.5)
        self.assertEqual(out.state, "TRACK")
        self.assertLess(out.yaw_rate, 0.0)   # angle > 0 -> sağa dön -> REP-103 angular.z < 0
        self.assertLess(out.sway, 0.0)       # lateral > 0 -> sağa ötele -> REP-103 linear.y < 0

    def test_open_water_full_mission_simulation(self):
        ref = (40.0, 29.0)
        donme_xy = (0.0, 30.0)
        kx, ky = 25.0, 55.0
        buoys = [
            donme_xy,
            (kx - 3.0, ky - 3.0),
            (kx + 3.0, ky - 3.0),
            (kx - 3.0, ky + 3.0),
            (kx + 3.0, ky + 3.0),
            (kx, ky),
        ]
        plan = GorevPlani(
            baslangic=ref,
            donme=konum_kaydir(*ref, *donme_xy),
            bitis=konum_kaydir(*ref, kx, ky),
            pusula_sapmasi=0.0,
        )
        veh = _SimOpenWaterVehicle()
        fsm = OpenWaterMissionFSM(
            veh,
            lambda c, w: simulate_sonar_targets(veh.x, veh.y, veh.yaw, buoys, 20.0, c, w),
            plan,
            log=lambda _m: None,
        )
        for _ in range(700):
            if fsm.durum == Durum.BITTI:
                break
            fsm.adim(0.5)
            veh.step(0.5)

        self.assertEqual(fsm.durum, Durum.BITTI)
        self.assertLessEqual(math.hypot(veh.x - kx, veh.y - ky), 3.0)


if __name__ == "__main__":
    unittest.main()
