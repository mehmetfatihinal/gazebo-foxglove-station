"""Saf Python (rclpy gerektirmez): Gazebo ROV uçuş kontrolcüsü ve açı yardımcıları."""

from __future__ import annotations

import math

from mergen_hardware.fake_rov_driver import allocate_8_thrusters


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def shortest_angle_deg(target_deg: float, current_deg: float) -> float:
    return ((target_deg - current_deg + 180.0) % 360.0) - 180.0


def quat_to_rpy_deg(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Kuaterniyondan (roll_deg, pitch_deg, yaw_enu_deg) üretir."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


class GzFlightController:
    """Gazebo ROV için arm/estop, derinlik tutma ve pusula tutma kontrolcüsü."""

    def __init__(
        self,
        max_surge_ms: float = 1.0,
        max_sway_ms: float = 0.7,
        max_heave_ms: float = 0.5,
        max_yaw_rads: float = 1.0,
        cmd_timeout_s: float = 0.6,
        max_depth_m: float = 2.35,
    ):
        self.max_surge_ms = max_surge_ms
        self.max_sway_ms = max_sway_ms
        self.max_heave_ms = max_heave_ms
        self.max_yaw_rads = max_yaw_rads
        self.cmd_timeout_s = cmd_timeout_s
        self.max_depth_m = max_depth_m

        self.armed = False
        self.estop_active = False
        self.depth_m = 1.2
        self.yaw_compass_deg = 0.0
        self.target_depth_m = 1.2
        self.target_yaw_deg = 0.0

        self._surge = 0.0
        self._sway = 0.0
        self._heave = 0.0
        self._yaw_rate = 0.0
        self._last_cmd_s = -1e9

    def set_cmd(self, surge: float, sway: float, heave: float, yaw_rate: float, now_s: float) -> None:
        self._surge = clamp(surge)
        self._sway = clamp(sway)
        self._heave = clamp(heave)
        self._yaw_rate = clamp(yaw_rate)
        self._last_cmd_s = now_s

    def set_armed(self, armed: bool) -> tuple[bool, str]:
        if armed:
            self.armed = True
            self.estop_active = False
            self.target_depth_m = max(0.0, self.depth_m)
            self.target_yaw_deg = self.yaw_compass_deg
            return True, "Gazebo ROV ARM edildi"
        self.armed = False
        self._surge = self._sway = self._heave = self._yaw_rate = 0.0
        return True, "Gazebo ROV DISARM edildi"

    def estop(self) -> tuple[bool, str]:
        self.armed = False
        self.estop_active = True
        self._surge = self._sway = self._heave = self._yaw_rate = 0.0
        return True, "Gazebo ROV ACİL DURDURMA"

    def stop_motion(self) -> tuple[bool, str]:
        self._surge = self._sway = self._heave = self._yaw_rate = 0.0
        self.target_depth_m = max(0.0, self.depth_m)
        self.target_yaw_deg = self.yaw_compass_deg
        return True, "Hareket durduruldu (derinlik/pusula tutma aktif)"

    def set_depth(self, depth_m: float) -> tuple[bool, str]:
        self.target_depth_m = max(0.0, min(self.max_depth_m, float(depth_m)))
        return True, f"Hedef derinlik {self.target_depth_m:.2f} m"

    def turn_relative(self, delta_deg: float) -> tuple[bool, str]:
        self.target_yaw_deg = (self.target_yaw_deg + float(delta_deg)) % 360.0
        return True, f"Hedef pusula {self.target_yaw_deg:.1f}°"

    def compute(self, now_s: float) -> tuple[float, float, float, float, list[float]]:
        """(vx_ms, vy_ms, vz_ms, wz_rads, thruster_efforts[8]) döndürür."""
        if (now_s - self._last_cmd_s) > self.cmd_timeout_s:
            self._surge = self._sway = self._heave = self._yaw_rate = 0.0

        if not self.armed or self.estop_active:
            return 0.0, 0.0, 0.0, 0.0, [0.0] * 8

        # Dikey (heave): manuel komut varsa hedef derinlik izler; yoksa derinlik tutar
        if abs(self._heave) > 1e-3:
            heave_norm = self._heave
            self.target_depth_m = max(0.0, min(self.max_depth_m, self.depth_m))
        else:
            depth_err = self.target_depth_m - self.depth_m  # + aşağı in (heave negatif)
            heave_norm = clamp(-depth_err * 1.4)

        # Dönüş (yaw): manuel/otonom dönüş varsa hedef pusula izler; yoksa yumuşak pusula tutar (sarsıntısız!)
        if abs(self._yaw_rate) > 1e-3:
            yaw_ccw_norm = self._yaw_rate
            self.target_yaw_deg = self.yaw_compass_deg
        else:
            err_cw = shortest_angle_deg(self.target_yaw_deg, self.yaw_compass_deg)
            yaw_ccw_norm = clamp(-err_cw / 32.0, -0.75, 0.75)

        efforts = allocate_8_thrusters(
            surge=self._surge,
            sway=self._sway,
            heave=heave_norm,
            yaw_cw=-yaw_ccw_norm,
        )
        return (
            self._surge * self.max_surge_ms,
            self._sway * self.max_sway_ms,
            heave_norm * self.max_heave_ms,
            yaw_ccw_norm * self.max_yaw_rads,
            efforts,
        )
