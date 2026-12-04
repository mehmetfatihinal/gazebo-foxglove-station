"""8 motorlu BÜYÜK ROV için donanımsız kinematik + itki dağıtım simülatörü.

Motor yerleşimi (BÜYÜK ROV, 8 motor):
  Yatay 45° vektörlü X düzeni (surge + sway + yaw):
    M1 (0): ön-sağ   M2 (1): ön-sol
    M3 (2): arka-sağ M4 (3): arka-sol
  Dikey batış motorları (heave + roll + pitch):
    M5 (4): ön-sağ   M6 (5): ön-sol
    M7 (6): arka-sağ M8 (7): arka-sol

Yeni firmware hazır olana kadar tüm ROS 2 düğümleri (teleop, şerit takibi,
sonar, görev makineleri, Foxglove 3D görünüm) bu sürücüyle uçtan uca test edilir.
"""

from __future__ import annotations

import math

from .driver_base import VehicleCommand, VehicleDriver, VehicleTelemetry


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def _shortest_angle_deg(target_deg: float, current_deg: float) -> float:
    """En kısa açı farkı (-180..+180). Pozitif = sağa (CW)."""
    return ((target_deg - current_deg + 180.0) % 360.0) - 180.0


def allocate_8_thrusters(
    surge: float,
    sway: float,
    heave: float,
    yaw_cw: float,
    roll: float = 0.0,
    pitch: float = 0.0,
) -> list[float]:
    """6-DOF normalize kuvvet/momentleri 8 motor çıkışına (-1..1) dağıtır.

    Girişler:
      surge  : + ileri
      sway   : + sola (REP-103) -> sağa öteleme = -sway
      heave  : + yukarı -> dalış = -heave
      yaw_cw : + sağa dönüş (CW)
      roll   : + sağa yatış düzeltmesi
      pitch  : + burun yukarı düzeltmesi
    """
    strafe_right = -sway
    dive = -heave

    # Yatay 45° X vektörlü itiş (M1 ön-sağ, M2 ön-sol, M3 arka-sağ, M4 arka-sol)
    m1 = _clamp(surge - strafe_right - yaw_cw)
    m2 = _clamp(surge + strafe_right + yaw_cw)
    m3 = _clamp(surge + strafe_right - yaw_cw)
    m4 = _clamp(surge - strafe_right + yaw_cw)

    # Dikey batış (M5 ön-sağ, M6 ön-sol, M7 arka-sağ, M8 arka-sol)
    m5 = _clamp(dive - roll - pitch)
    m6 = _clamp(dive + roll - pitch)
    m7 = _clamp(dive - roll + pitch)
    m8 = _clamp(dive + roll + pitch)

    return [m1, m2, m3, m4, m5, m6, m7, m8]


class FakeRovDriver(VehicleDriver):
    """6-DOF kinematik, derinlik/pusula tutma ve failsafe içeren sahte BÜYÜK ROV."""

    name = "fake_rov"

    def __init__(
        self,
        cmd_timeout_s: float = 0.6,
        max_yaw_rate_deg_s: float = 60.0,
        max_vertical_speed_m_s: float = 0.5,
        positive_buoyancy_m_s: float = 0.12,
    ):
        self.cmd_timeout_s = cmd_timeout_s
        self.max_yaw_rate_deg_s = max_yaw_rate_deg_s
        self.max_vertical_speed_m_s = max_vertical_speed_m_s
        self.positive_buoyancy_m_s = positive_buoyancy_m_s

        self._tlm = VehicleTelemetry()
        self._cmd = VehicleCommand()
        self._last_cmd_time_s = 0.0
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self.emergency_stop()
        self._connected = False

    def set_armed(self, armed: bool) -> tuple[bool, str]:
        if armed:
            self._tlm.armed = True
            self._tlm.estop_active = False
            self._tlm.target_yaw_deg = self._tlm.yaw_deg
            self._tlm.target_depth_m = max(0.0, self._tlm.depth_m)
            return True, "Araç ARM edildi (fake_rov)"
        self._tlm.armed = False
        self._cmd = VehicleCommand()
        self._tlm.thruster_efforts = [0.0] * 8
        return True, "Araç DISARM edildi (fake_rov)"

    def emergency_stop(self) -> tuple[bool, str]:
        self._tlm.armed = False
        self._tlm.estop_active = True
        self._cmd = VehicleCommand()
        self._tlm.thruster_efforts = [0.0] * 8
        return True, "ACİL DURDURMA uygulandı — tüm motorlar sıfırlandı"

    def stop_motion(self) -> tuple[bool, str]:
        self._cmd = VehicleCommand()
        self._tlm.target_yaw_deg = self._tlm.yaw_deg
        self._tlm.target_depth_m = max(0.0, self._tlm.depth_m)
        return True, "Hareket durduruldu (derinlik/pusula tutma aktif)"

    def set_velocity(self, cmd: VehicleCommand, now_s: float) -> None:
        self._cmd = VehicleCommand(
            surge=_clamp(cmd.surge),
            sway=_clamp(cmd.sway),
            heave=_clamp(cmd.heave),
            yaw_rate=_clamp(cmd.yaw_rate),
        )
        self._last_cmd_time_s = now_s

    def set_depth(self, depth_m: float) -> tuple[bool, str]:
        clamped = max(0.0, float(depth_m))
        self._tlm.target_depth_m = clamped
        return True, f"Hedef derinlik {clamped:.2f} m olarak ayarlandı"

    def turn_relative(self, delta_deg: float) -> tuple[bool, str]:
        self._tlm.target_yaw_deg = (self._tlm.target_yaw_deg + float(delta_deg)) % 360.0
        return True, f"Hedef pusula {self._tlm.target_yaw_deg:.1f}° oldu"

    def calibrate_depth(self) -> tuple[bool, str]:
        self._tlm.depth_m = 0.0
        self._tlm.target_depth_m = 0.0
        return True, "Derinlik sensörü yüzeyde sıfırlandı"

    def step(self, dt_s: float, now_s: float) -> None:
        if dt_s <= 0.0:
            return

        # Failsafe: komut akışı kesilirse eksenleri sıfırla
        if (now_s - self._last_cmd_time_s) > self.cmd_timeout_s:
            self._cmd = VehicleCommand()

        if not self._tlm.armed or self._tlm.estop_active:
            # Disarm: motorlar durur, araç pozitif yüzerlikle yüzeye çıkar
            self._tlm.depth_m = max(0.0, self._tlm.depth_m - self.positive_buoyancy_m_s * dt_s)
            self._tlm.roll_deg *= math.exp(-3.0 * dt_s)
            self._tlm.pitch_deg *= math.exp(-3.0 * dt_s)
            self._tlm.thruster_efforts = [0.0] * 8
            return

        # Manuel/otonom dönüş varsa hedef pusula güncel yönü takip eder (rate -> hold)
        if abs(self._cmd.yaw_rate) > 1e-3:
            yaw_cw_cmd = -self._cmd.yaw_rate  # REP-103 +CCW -> pusula +CW
            self._tlm.yaw_deg = (
                self._tlm.yaw_deg + yaw_cw_cmd * self.max_yaw_rate_deg_s * dt_s
            ) % 360.0
            self._tlm.target_yaw_deg = self._tlm.yaw_deg
        else:
            err_deg = _shortest_angle_deg(self._tlm.target_yaw_deg, self._tlm.yaw_deg)
            yaw_cw_cmd = _clamp(err_deg / 30.0)
            self._tlm.yaw_deg = (
                self._tlm.yaw_deg + yaw_cw_cmd * self.max_yaw_rate_deg_s * dt_s
            ) % 360.0

        # Manuel/otonom dikey komut varsa hedef derinlik izler; yoksa depth-hold
        if abs(self._cmd.heave) > 1e-3:
            heave_cmd = self._cmd.heave
            self._tlm.depth_m = max(
                0.0, self._tlm.depth_m - heave_cmd * self.max_vertical_speed_m_s * dt_s
            )
            self._tlm.target_depth_m = self._tlm.depth_m
        else:
            depth_err = self._tlm.target_depth_m - self._tlm.depth_m  # + aşağı git
            heave_cmd = _clamp(-depth_err * 1.5)
            self._tlm.depth_m = max(
                0.0, self._tlm.depth_m - heave_cmd * self.max_vertical_speed_m_s * dt_s
            )

        # Basit hidrodinamik eğim tepkisi (Foxglove 3D görünümde hareketi hissettirir)
        target_pitch = -4.0 * self._cmd.surge
        target_roll = -5.0 * self._cmd.sway
        alpha = min(1.0, 4.0 * dt_s)
        self._tlm.pitch_deg += alpha * (target_pitch - self._tlm.pitch_deg)
        self._tlm.roll_deg += alpha * (target_roll - self._tlm.roll_deg)

        self._tlm.thruster_efforts = allocate_8_thrusters(
            surge=self._cmd.surge,
            sway=self._cmd.sway,
            heave=heave_cmd,
            yaw_cw=yaw_cw_cmd,
        )

    def read_telemetry(self) -> VehicleTelemetry:
        return VehicleTelemetry(
            armed=self._tlm.armed,
            estop_active=self._tlm.estop_active,
            roll_deg=self._tlm.roll_deg,
            pitch_deg=self._tlm.pitch_deg,
            yaw_deg=self._tlm.yaw_deg,
            depth_m=self._tlm.depth_m,
            target_depth_m=self._tlm.target_depth_m,
            target_yaw_deg=self._tlm.target_yaw_deg,
            thruster_efforts=list(self._tlm.thruster_efforts),
            battery_voltage=self._tlm.battery_voltage,
        )
