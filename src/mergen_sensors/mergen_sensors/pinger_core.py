"""Saf Python (rclpy gerektirmez): 45 kHz pasif hidrofon TDOA kartı veri ayrıştırıcısı.

Desteklenen satır biçimleri (seri port veya UDP paketi):
  - JSON : {"bearing_deg": -24.5, "intensity": 190}
  - CSV  : -24.5,190
  - Düz  : -24.5
"""

from __future__ import annotations

import json


def normalize_bearing_deg(deg: float) -> float:
    """Açıyı [-180, +180) derece aralığına (+ sağa / CW, - sola / CCW) indirger."""
    return ((float(deg) + 180.0) % 360.0) - 180.0


def parse_pinger_line(raw: str, bearing_offset_deg: float = 0.0) -> tuple[float, int] | None:
    """Hidrofon kartından gelen tek satırdan `(bearing_deg, intensity)` ayrıştırır."""
    text = raw.strip()
    if not text:
        return None

    bearing: float | None = None
    intensity = 180

    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if "bearing_deg" in obj:
                bearing = float(obj["bearing_deg"])
            elif "bearing" in obj:
                bearing = float(obj["bearing"])
            if "intensity" in obj:
                intensity = int(float(obj["intensity"]))
        except Exception:
            return None
    elif "," in text:
        parts = [p.strip() for p in text.split(",")]
        try:
            bearing = float(parts[0])
            if len(parts) >= 2 and parts[1]:
                intensity = int(float(parts[1]))
        except ValueError:
            return None
    else:
        try:
            bearing = float(text)
        except ValueError:
            return None

    if bearing is None:
        return None
    intensity = max(0, min(255, intensity))
    return normalize_bearing_deg(bearing + bearing_offset_deg), intensity
