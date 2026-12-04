"""Öncelikli komut hakemi (E-STOP > Manuel > Otonom).

Güvenlik kuralı:
  1. E-STOP aktifse çıkış her zaman sıfırdır.
  2. Manuel kumanda son `manual_hold_s` saniye içinde aktif (sıfırdan farklı veya
     taze manuel akış) ise otonom komutlar otomatik bastırılır — pilot stick'e
     dokunduğu anda kontrol doğrudan pilota geçer.
  3. Hiçbir kaynaktan taze komut gelmiyorsa çıkış 0'a düşer (watchdog).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Twist4:
    surge: float = 0.0
    sway: float = 0.0
    heave: float = 0.0
    yaw_rate: float = 0.0

    def is_nonzero(self, eps: float = 1e-3) -> bool:
        return (
            abs(self.surge) > eps
            or abs(self.sway) > eps
            or abs(self.heave) > eps
            or abs(self.yaw_rate) > eps
        )


class CommandArbiter:
    def __init__(
        self,
        manual_timeout_s: float = 0.5,
        manual_override_hold_s: float = 1.0,
        autonomy_timeout_s: float = 0.5,
    ):
        self.manual_timeout_s = manual_timeout_s
        self.manual_override_hold_s = manual_override_hold_s
        self.autonomy_timeout_s = autonomy_timeout_s

        self.estop_active = False
        self._manual_cmd = Twist4()
        self._manual_ts = -1e9
        self._manual_nonzero_ts = -1e9
        self._autonomy_cmd = Twist4()
        self._autonomy_ts = -1e9

    def set_estop(self, active: bool) -> None:
        self.estop_active = bool(active)

    def update_manual(self, cmd: Twist4, now_s: float) -> None:
        self._manual_cmd = cmd
        self._manual_ts = now_s
        if cmd.is_nonzero():
            self._manual_nonzero_ts = now_s

    def update_autonomy(self, cmd: Twist4, now_s: float) -> None:
        self._autonomy_cmd = cmd
        self._autonomy_ts = now_s

    def select(self, now_s: float) -> tuple[Twist4, str]:
        if self.estop_active:
            return Twist4(), "estop"

        manual_fresh = (now_s - self._manual_ts) <= self.manual_timeout_s
        manual_override = (now_s - self._manual_nonzero_ts) <= self.manual_override_hold_s
        if manual_fresh and manual_override:
            return self._manual_cmd, "manual"

        autonomy_fresh = (now_s - self._autonomy_ts) <= self.autonomy_timeout_s
        if autonomy_fresh:
            # Pilot dikeyde (heave) müdahale ediyorsa otonomun yatayına izin verip
            # dikeyi pilota bırakmak yerine manual_override zaten tüm kontrolü alır.
            return self._autonomy_cmd, "autonomy"

        if manual_fresh:
            return self._manual_cmd, "manual"

        return Twist4(), "idle"
