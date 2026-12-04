"""Saf Python (rclpy gerektirmez): Gerçek deniz şartları simülasyon motoru (Madde 1 & 2).

Üç kademeli deniz zorluk profili (`calm` | `realistic` | `harsh`):
  1) `UnderwaterOpticsFilter` (Madde 1 — Gerçek Deniz Optiği):
     - Beer-Lambert bulanıklık/sis (veiling backscatter) ve kırmızı ışık sönümlemesi
     - Su üstü dalgalarının oluşturduğu hareketli güneş ışığı dalgalanması (caustics)
     - Kamera önünde süzülen askıda parçacıklar (marine snow / plankton)
     - Hafif bulanıklık (turbidity blur) ve sensör gürültüsü
  2) `SeaDisturbanceModel` (Madde 2 — Akıntı, Dalga Salınımı ve Türbülans):
     - Sabit dip akıntısı (dünya ekseninde Doğu/Kuzey m/s)
     - Derinlikle zayıflayan Airy dalga yörünge salınımı (surge/sway/heave sinüs)
     - Yavaş değişen türbülanslı akıntı darbeleri (Ornstein-Uhlenbeck) + hafif yaw torku
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np


@dataclass
class SeaConfig:
    level: str = "calm"                     # "calm" | "realistic" | "harsh"
    # Madde 1: Su altı optik bozulma
    fog_density: float = 0.0                # Gazebo OGRE üstel sis yoğunluğu (0 = kapalı)
    fog_start_m: float = 1.5
    fog_end_m: float = 18.0
    haze_alpha: float = 0.0                 # 0..0.42 kamera bulanıklık/backscatter karışımı
    red_atten: float = 1.0                  # 1.0 = yok, 0.72 = gerçek deniz kırmızı sönümlemesi
    green_boost: float = 1.0                # Kıyı suyu yeşil-petrol ton kayması
    caustics_amp: float = 0.0               # Güneş ışığı dalgalanma genliği (0..0.16)
    marine_snow_count: int = 0              # Kamera önündeki askıda parçacık sayısı
    blur_sigma: float = 0.0                 # Bulanıklık yumuşatma
    sensor_noise_std: float = 0.0           # Kamera sensör gürültüsü (0..6)
    # Madde 2: Deniz akıntısı + dalga + türbülans
    current_speed_ms: float = 0.0           # Sabit dip akıntısı (m/s)
    current_dir_deg: float = 0.0            # Akıntı yönü ENU derece (0=+X, 90=+Y)
    wave_horiz_ms: float = 0.0              # Dalga yatay salınım genliği (m/s)
    wave_heave_ms: float = 0.0              # Dalga dikey salınım genliği (m/s)
    wave_period_s: float = 5.4              # Dalga periyodu (s)
    gust_std_ms: float = 0.0                # Türbülanslı akıntı darbesi (m/s)
    yaw_disturb_rads: float = 0.0           # Akıntı / halat çekme yaw bozucusu (rad/s)
    # Madde 4: Taban engebesi, kayalar ve yeşil deniz yosunları
    num_rocks: int = 0
    num_seaweed: int = 0
    seabed_mounds: int = 0


def sea_config_for_level(level: str, seed: int = 0) -> SeaConfig:
    """Seçilen zorluk kademesi ('calm' | 'realistic' | 'harsh') için gerçekçi deniz parametreleri üretir."""
    lv = (level or "calm").strip().lower()
    rng = random.Random(seed * 1009 + 37)
    cur_dir = rng.uniform(0.0, 360.0) if seed != 0 else 115.0  # çapraz yan-karşı akıntı

    if lv == "realistic":
        return SeaConfig(
            level="realistic",
            fog_density=0.065,
            fog_start_m=1.8,
            fog_end_m=11.5,
            haze_alpha=0.20,
            red_atten=0.80,
            green_boost=1.06,
            caustics_amp=0.09,
            marine_snow_count=48,
            blur_sigma=0.55,
            sensor_noise_std=2.8,
            current_speed_ms=0.07,
            current_dir_deg=cur_dir,
            wave_horiz_ms=0.04,
            wave_heave_ms=0.035,
            wave_period_s=5.4,
            gust_std_ms=0.02,
            yaw_disturb_rads=0.015,
            num_rocks=14,
            num_seaweed=16,
            seabed_mounds=6,
        )
    if lv == "harsh":
        return SeaConfig(
            level="harsh",
            fog_density=0.105,
            fog_start_m=1.2,
            fog_end_m=8.5,
            haze_alpha=0.32,
            red_atten=0.68,
            green_boost=1.10,
            caustics_amp=0.14,
            marine_snow_count=95,
            blur_sigma=0.85,
            sensor_noise_std=4.5,
            current_speed_ms=0.13,
            current_dir_deg=cur_dir,
            wave_horiz_ms=0.07,
            wave_heave_ms=0.055,
            wave_period_s=4.6,
            gust_std_ms=0.035,
            yaw_disturb_rads=0.025,
            num_rocks=22,
            num_seaweed=26,
            seabed_mounds=10,
        )
    return SeaConfig(level="calm")


class UnderwaterOpticsFilter:
    """Gazebo ön kamera karesine gerçek deniz optik bozulmaları uygular (BGR görüntü)."""

    def __init__(self, cfg: SeaConfig, seed: int = 0):
        self.cfg = cfg
        self._rng = np.random.default_rng(seed * 7919 + 13)
        # Sabit parçacık havuzu: (x_norm, y_norm, radius, brightness, vx, vy)
        n = max(0, cfg.marine_snow_count)
        if n > 0:
            self._snow_x = self._rng.uniform(0.0, 1.0, size=n)
            self._snow_y = self._rng.uniform(0.0, 1.0, size=n)
            self._snow_r = self._rng.integers(1, 3, size=n)
            self._snow_v = self._rng.uniform(0.65, 1.0, size=n)
            self._snow_vx = self._rng.uniform(-0.025, 0.025, size=n)
            self._snow_vy = self._rng.uniform(-0.015, 0.030, size=n)
        else:
            self._snow_x = np.empty(0)
        self._caustic_grid: tuple[np.ndarray, np.ndarray, int, int] | None = None
        self._noise_pool: np.ndarray | None = None

    def _get_grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        gh, gw = max(16, h // 4), max(16, w // 4)
        if self._caustic_grid is None or self._caustic_grid[2] != gh or self._caustic_grid[3] != gw:
            yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
            self._caustic_grid = (xx / max(1.0, float(gw)), yy / max(1.0, float(gh)), gh, gw)
        return self._caustic_grid[0], self._caustic_grid[1]

    def _get_noise_slice(self, h: int, w: int, std: float) -> np.ndarray:
        pad = 32
        if self._noise_pool is None or self._noise_pool.shape[0] < h + pad or self._noise_pool.shape[1] < w + pad:
            self._noise_pool = self._rng.normal(0.0, std, size=(h + pad, w + pad, 3)).astype(np.float32)
        oy = int(self._rng.integers(0, pad))
        ox = int(self._rng.integers(0, pad))
        return self._noise_pool[oy : oy + h, ox : ox + w]

    def apply(self, frame_bgr: np.ndarray, time_s: float) -> np.ndarray:
        c = self.cfg
        if c.level == "calm" and c.haze_alpha <= 0.0 and c.marine_snow_count <= 0:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        img = frame_bgr.astype(np.float32)

        # 1) Kıyı denizi renk kayması: kırmızı ışık sönümlemesi + yeşil-petrol ton kayması
        img[:, :, 2] *= c.red_atten
        img[:, :, 1] *= c.green_boost

        # 2) Bulanıklık / su altı saçılım örtüsü (veiling backscatter) + hafif optik yumuşatma
        if c.blur_sigma > 0.1:
            img = cv2.GaussianBlur(img, (3, 3), c.blur_sigma)
        if c.haze_alpha > 0.0:
            # Türkiye kıyı suyu tipik bulanık yeşil-petrol arka saçılım rengi (BGR)
            veil = np.array([138.0, 132.0, 52.0], dtype=np.float32)
            img = img * (1.0 - c.haze_alpha) + veil * c.haze_alpha

        # 3) Su üstü dalgalarının oluşturduğu hareketli güneş ışığı dalgalanması (caustics, 1/4 ölçekte hızlı)
        if c.caustics_amp > 0.0:
            xn, yn = self._get_grid(h, w)
            wave1 = np.sin(xn * 15.0 + yn * 8.0 + time_s * 1.9)
            wave2 = np.cos(xn * 10.0 - yn * 14.0 - time_s * 1.4)
            caustic_lo = (1.0 + c.caustics_amp * (0.55 * wave1 * wave2 + 0.45 * math.sin(time_s * 0.9))).astype(
                np.float32
            )
            caustic = cv2.resize(caustic_lo, (w, h), interpolation=cv2.INTER_LINEAR)
            img *= caustic[:, :, None]

        # 4) Kamera sensör gürültüsü (ön-üretilmiş gürültü havuzundan hızlı kaydırmalı dilim)
        if c.sensor_noise_std > 0.0:
            img += self._get_noise_slice(h, w, c.sensor_noise_std)

        out = np.clip(img, 0.0, 255.0).astype(np.uint8)

        # 5) Askıda parçacıklar (Marine Snow / plankton)
        if len(self._snow_x) > 0:
            sx = (self._snow_x + self._snow_vx * time_s) % 1.0
            sy = (self._snow_y + self._snow_vy * time_s) % 1.0
            px = (sx * (w - 1)).astype(np.int32)
            py = (sy * (h - 1)).astype(np.int32)
            for x0, y0, rad, bright in zip(px, py, self._snow_r, self._snow_v):
                col = (int(195 * bright), int(215 * bright), int(185 * bright))
                cv2.circle(out, (int(x0), int(y0)), int(rad), col, -1)

        return out


class SeaDisturbanceModel:
    """Dünya eksenli deniz akıntısı + Airy dalga salınımı + türbülanslı rüzgâr/akıntı darbeleri."""

    def __init__(self, cfg: SeaConfig, seed: int = 0):
        self.cfg = cfg
        self._rng = random.Random(seed * 3571 + 91)
        self._gust_e = 0.0
        self._gust_n = 0.0
        self._gust_z = 0.0
        self._gust_yaw = 0.0

    def sample_world_disturbance(self, time_s: float, dt: float, depth_m: float) -> tuple[float, float, float, float]:
        """(ve_ms, vn_ms, vz_ms, wz_rads) dünya ekseninde akıntı + dalga bozucu hızlarını döndürür."""
        c = self.cfg
        if c.level == "calm" and c.current_speed_ms == 0.0 and c.wave_horiz_ms == 0.0:
            return 0.0, 0.0, 0.0, 0.0

        # 1) Sabit dip akıntısı
        rad = math.radians(c.current_dir_deg)
        base_e = c.current_speed_ms * math.cos(rad)
        base_n = c.current_speed_ms * math.sin(rad)

        # 2) Derinlikle üstel zayıflayan Airy dalga yörünge salınımı
        omega = 2.0 * math.pi / max(1.0, c.wave_period_s)
        depth_atten = math.exp(-0.22 * max(0.0, depth_m))
        wave_h = c.wave_horiz_ms * depth_atten * math.sin(omega * time_s)
        wave_e = wave_h * math.cos(rad + 0.35)
        wave_n = wave_h * math.sin(rad + 0.35)
        wave_z = c.wave_heave_ms * depth_atten * math.cos(omega * time_s)

        # 3) Ornstein-Uhlenbeck yavaş türbülans darbeleri
        alpha = min(1.0, dt / 3.5)
        s = math.sqrt(max(0.0, 2.0 * alpha))
        if c.gust_std_ms > 0.0:
            self._gust_e += -alpha * self._gust_e + s * self._rng.gauss(0.0, c.gust_std_ms)
            self._gust_n += -alpha * self._gust_n + s * self._rng.gauss(0.0, c.gust_std_ms)
            self._gust_z += -alpha * self._gust_z + s * self._rng.gauss(0.0, c.gust_std_ms * 0.4)
        if c.yaw_disturb_rads > 0.0:
            self._gust_yaw += -alpha * self._gust_yaw + s * self._rng.gauss(0.0, c.yaw_disturb_rads)

        return (
            base_e + wave_e + self._gust_e,
            base_n + wave_n + self._gust_n,
            wave_z + self._gust_z,
            self._gust_yaw,
        )

    def world_to_body(
        self, ve: float, vn: float, vz: float, wz: float, yaw_enu_rad: float
    ) -> tuple[float, float, float, float]:
        """Dünya ENU akıntı hızlarını ROV gövde eksenine (vx, vy, vz, wz) yansıtır."""
        cy, sy = math.cos(yaw_enu_rad), math.sin(yaw_enu_rad)
        vx = ve * cy + vn * sy
        vy = -ve * sy + vn * cy
        return vx, vy, vz, wz
