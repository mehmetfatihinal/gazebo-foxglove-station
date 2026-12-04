"""Anti-windup ve türev filtreli sınırlandırılmış PID denetleyici.

Kaynak: dev/auv-telemetri/backend/app/pid.py
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    output_limit: float = 1.0
    integral_limit: float = 0.5
    derivative_alpha: float = 0.3  # 0..1 üstel yumuşatma

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error: float | None = None
        self._derivative = 0.0
        self.p = 0.0
        self.i = 0.0
        self.d = 0.0
        self.output = 0.0

    def update(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            return self.output
        self._integral += error * dt
        if self.ki > 0.0:
            limit = self.integral_limit / self.ki
            self._integral = max(-limit, min(limit, self._integral))
        if self._prev_error is not None:
            raw_d = (error - self._prev_error) / dt
            self._derivative += self.derivative_alpha * (raw_d - self._derivative)
        self._prev_error = error

        self.p = self.kp * error
        self.i = self.ki * self._integral
        self.d = self.kd * self._derivative
        self.output = max(
            -self.output_limit, min(self.output_limit, self.p + self.i + self.d)
        )
        return self.output
