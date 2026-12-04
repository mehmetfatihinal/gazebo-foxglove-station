"""TEKNOFEST 2026 Yıldızlar — Görev 1 (3 Karesel Waypoint + Koşullu Kamera) durum makinesi.

Şartname kuralları (Sayfa 13-16):
  - Hakem arayüzünden 3 waypoint (enlem, boylam) ve her biri için `Kamera: Açık/Kapalı` yüklenir.
  - Başlangıçta su altına dalınır; geçiş yollarının TAMAMI su altından yapılır (yüzey geçişi yasak).
  - Her waypoint'in karesel alanına ulaşınca (DVL'siz ölü hesap + Ping360 4-halat merkezleme):
      1. Yalnızca karenin içinde su üstüne çıkılır.
      2. `camera_on == True` ise tam 1 fotoğraf çekilir; `False` ise fotoğraf çekilmez.
      3. Yüzeyde GPS kilidiyle konum kayması sıfırlanır.
      4. Kalan waypoint varsa tekrar dalıp devam edilir.
  - Süre limiti: 600 sn (10 dk). Puan: WP1(30) + WP2(30) + WP3(40) + Süre Bonusu.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from mergen_navigation.dead_reckoning import KonumKestirici, aci_farki
from mergen_sensors.ping360_core import Hedef, kare_merkezi_bul, kumele


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


class G1State(Enum):
    BEKLEME = auto()
    GPS_KILIT = auto()
    DAL = auto()
    SEYIR = auto()
    KARE_MERKEZLE = auto()
    YUZEYE_CIK = auto()
    YUZEY_ISLEM = auto()
    BITTI = auto()


@dataclass
class WaypointTask:
    index: int        # 1, 2, 3
    lat: float
    lon: float
    camera_on: bool
    label: str = ""


@dataclass
class Gorev1Config:
    cruise_depth_m: float = 1.8
    surface_depth_m: float = 0.28
    depth_tol_m: float = 0.25
    cruise_speed_ms: float = 1.0      # tam gazda kalibreli hız (m/s)
    cruise_surge: float = 0.80        # 0..1
    align_surge: float = 0.35
    sonar_switch_m: float = 8.5       # bu mesafede Ping360 4-halat merkezlemeye geç
    square_arrive_m: float = 0.70     # kare merkezine kabul yarıçapı
    surface_hold_s: float = 3.5       # yüzeyde fotoğraf + GPS sıfırlama beklemesi
    max_duration_s: float = 600.0
    kp_yaw: float = 0.028
    kp_sway: float = 0.35


@dataclass
class Gorev1StepOutput:
    surge: float = 0.0                # REP-103: + ileri
    sway: float = 0.0                 # REP-103: + sola
    yaw_rate: float = 0.0             # REP-103: + sola (CCW)
    target_depth_m: float | None = None
    capture_photo_wp: int | None = None  # sadece camera_on=True olan WP için tek sefer tetiklenir!
    state: str = "BEKLEME"
    active_wp: int = 0
    note: str = ""


@dataclass
class WaypointResult:
    index: int
    reached: bool = False
    camera_on: bool = False
    photo_taken: bool = False
    photo_path: str = ""
    arrived_s: float = 0.0
    gps_reset_done: bool = False


class Gorev1MissionFSM:
    """Saf Python: DVL olmadan Ölü Hesap + Ping360 4-Halat + Yüzey GPS ile Görev 1 kontrolcüsü."""

    def __init__(self, origin_lat: float, origin_lon: float, cfg: Gorev1Config | None = None):
        self.cfg = cfg or Gorev1Config()
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.kestirici = KonumKestirici(origin_lat, origin_lon, sapma_derece=0.0)
        self.waypoints: list[WaypointTask] = []
        self.results: list[WaypointResult] = []
        self.state = G1State.BEKLEME
        self.active_idx = 0
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self._photo_done_for_current = False
        self._gps_reset_for_current = False
        self._sonar_locked = False
        self._sonar_ropes = 0
        self._last_dist_m = 0.0

    def load_plan(self, waypoints: list[WaypointTask]) -> None:
        if len(waypoints) != 3:
            raise ValueError("Görev 1 tam olarak 3 waypoint gerektirir.")
        self.waypoints = list(waypoints)
        self.results = [
            WaypointResult(index=w.index, camera_on=w.camera_on) for w in self.waypoints
        ]
        self.active_idx = 0
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self._photo_done_for_current = False
        self._gps_reset_for_current = False
        self._sonar_locked = False
        self._sonar_ropes = 0
        self.kestirici = KonumKestirici(self.origin_lat, self.origin_lon, sapma_derece=0.0)
        self.state = G1State.BEKLEME

    def start(self) -> None:
        if not self.waypoints:
            raise ValueError("Önce 3 waypoint yüklenmelidir.")
        self.active_idx = 0
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self._photo_done_for_current = False
        self._gps_reset_for_current = False
        self.state = G1State.GPS_KILIT

    def _enter(self, new_state: G1State) -> None:
        self.state = new_state
        self.state_s = 0.0
        if new_state == G1State.YUZEY_ISLEM:
            self._photo_done_for_current = False
            self._gps_reset_for_current = False
        if new_state == G1State.KARE_MERKEZLE:
            self._sonar_locked = False
            self._sonar_ropes = 0

    def score_summary(self) -> dict:
        pts_map = {0: 30, 1: 30, 2: 40}
        gp = 0
        all_ok = len(self.results) == 3
        for idx, r in enumerate(self.results):
            cam_ok = (r.photo_taken == r.camera_on)
            if r.reached and cam_ok:
                gp += pts_map.get(idx, 30)
            else:
                all_ok = False
        rem_s = max(0.0, self.cfg.max_duration_s - self.elapsed_s)
        sp = (gp * (rem_s / self.cfg.max_duration_s)) if (all_ok and self.state == G1State.BITTI) else 0.0
        return {
            "gorev_puani": gp,
            "sure_puani": round(sp, 1),
            "toplam_puan": round(gp + sp, 1),
            "kalan_sure_s": round(rem_s, 1),
        }

    def step(
        self,
        dt: float,
        compass_deg: float,
        depth_m: float,
        sonar_targets: list[Hedef],
        gps_fix: tuple[float, float] | None,
    ) -> Gorev1StepOutput:
        c = self.cfg
        if self.state in (G1State.BEKLEME, G1State.BITTI):
            return Gorev1StepOutput(
                state=self.state.name,
                active_wp=min(self.active_idx + 1, len(self.waypoints)) if self.waypoints else 0,
                note="Hakem planı bekleniyor" if self.state == G1State.BEKLEME else "Görev 1 tamamlandı",
            )

        self.elapsed_s += dt
        self.state_s += dt
        if self.elapsed_s >= c.max_duration_s:
            self._enter(G1State.BITTI)
            return Gorev1StepOutput(target_depth_m=0.0, state=self.state.name, note="10 dk süre doldu")

        wp = self.waypoints[self.active_idx]
        res = self.results[self.active_idx]

        # 1) Başlangıçta yüzey GPS kilidi
        if self.state == G1State.GPS_KILIT:
            if gps_fix is not None:
                self.kestirici.sabitle(*gps_fix)
                self._enter(G1State.DAL)
                return Gorev1StepOutput(
                    target_depth_m=c.cruise_depth_m,
                    state=self.state.name,
                    active_wp=wp.index,
                    note="Başlangıç GPS kilitlendi -> dalış",
                )
            if self.state_s >= 3.0:
                self._enter(G1State.DAL)
            return Gorev1StepOutput(
                target_depth_m=0.2,
                state=self.state.name,
                active_wp=wp.index,
                note="Başlangıç GPS bekleniyor",
            )

        # 2) Dalış: yatay harekete geçmeden önce tamamen su altına in!
        if self.state == G1State.DAL:
            if depth_m >= (c.cruise_depth_m - c.depth_tol_m):
                self._enter(G1State.SEYIR)
                return Gorev1StepOutput(
                    target_depth_m=c.cruise_depth_m,
                    state=self.state.name,
                    active_wp=wp.index,
                    note=f"WP{wp.index} su altı seyir başladı",
                )
            return Gorev1StepOutput(
                target_depth_m=c.cruise_depth_m,
                state=self.state.name,
                active_wp=wp.index,
                note=f"Dalış ({depth_m:.2f}/{c.cruise_depth_m:.2f} m)",
            )

        # 3) Su altı ölü hesap seyri (DVL yok -> pusula + kalibreli itki hızı)
        if self.state == G1State.SEYIR:
            dist, bearing = self.kestirici.hedefe(wp.lat, wp.lon)
            self._last_dist_m = dist
            err_cw = aci_farki(bearing, compass_deg)
            surge = c.cruise_surge if abs(err_cw) < 35.0 else 0.25
            yaw_ccw = _clamp(-err_cw * c.kp_yaw, -0.75, 0.75)
            self.kestirici.guncelle(compass_deg, c.cruise_speed_ms * surge, dt)
            if dist <= c.sonar_switch_m:
                self._enter(G1State.KARE_MERKEZLE)
            return Gorev1StepOutput(
                surge=surge,
                yaw_rate=yaw_ccw,
                target_depth_m=c.cruise_depth_m,
                state=self.state.name,
                active_wp=wp.index,
                note=f"WP{wp.index} ölü hesap: {dist:.1f} m, kerteriz {bearing:.0f}°",
            )

        # 4) Ping360 4-halat geometrik merkez kilidi (DVL'siz kaymayı düzeltir!)
        if self.state == G1State.KARE_MERKEZLE:
            dr_dist, dr_bearing = self.kestirici.hedefe(wp.lat, wp.lon)
            dr_rel = aci_farki(dr_bearing, compass_deg)
            clustered = kumele(sonar_targets, aci_tol=8.0, mesafe_tol=0.9)
            sq = kare_merkezi_bul(clustered, dr_rel, dr_dist, arama_yaricap_m=5.5)

            if sq is not None:
                c_dist, c_rel_deg, n_ropes = sq
                self._sonar_locked = True
                self._sonar_ropes = n_ropes
                self._last_dist_m = c_dist
                # Sonar kilidiyle ölü hesap konumunu da hedef merkeze göre geri-düzelt
                abs_bearing = (compass_deg + c_rel_deg) % 360.0
                from mergen_navigation.dead_reckoning import konum_geri_hesapla

                self.kestirici.sabitle(*konum_geri_hesapla(wp.lat, wp.lon, abs_bearing, c_dist))

                if c_dist <= c.square_arrive_m:
                    self._enter(G1State.YUZEYE_CIK)
                    return Gorev1StepOutput(
                        target_depth_m=0.0,
                        state=self.state.name,
                        active_wp=wp.index,
                        note=f"WP{wp.index} kare merkezi ({n_ropes} halat) -> yüzeye çıkış",
                    )

                surge = c.align_surge if abs(c_rel_deg) < 40.0 else 0.12
                yaw_ccw = _clamp(-c_rel_deg * 0.032, -0.75, 0.75)
                self.kestirici.guncelle(compass_deg, c.cruise_speed_ms * surge, dt)
                return Gorev1StepOutput(
                    surge=surge,
                    yaw_rate=yaw_ccw,
                    target_depth_m=c.cruise_depth_m,
                    state=self.state.name,
                    active_wp=wp.index,
                    note=f"WP{wp.index} Ping360 KİLİT ({n_ropes} halat): {c_dist:.2f} m",
                )

            # Sonar geçici olarak <3 halat görüyorsa ölü hesapla yaklaşmaya devam et
            self._sonar_locked = False
            self._last_dist_m = dr_dist
            if dr_dist <= c.square_arrive_m:
                self._enter(G1State.YUZEYE_CIK)
                return Gorev1StepOutput(
                    target_depth_m=0.0,
                    state=self.state.name,
                    active_wp=wp.index,
                    note=f"WP{wp.index} hedef mesafesi -> yüzeye çıkış",
                )
            surge = c.align_surge if abs(dr_rel) < 40.0 else 0.15
            yaw_ccw = _clamp(-dr_rel * c.kp_yaw, -0.70, 0.70)
            self.kestirici.guncelle(compass_deg, c.cruise_speed_ms * surge, dt)
            return Gorev1StepOutput(
                surge=surge,
                yaw_rate=yaw_ccw,
                target_depth_m=c.cruise_depth_m,
                state=self.state.name,
                active_wp=wp.index,
                note=f"WP{wp.index} halat aranıyor ({len(clustered)} yankı, {dr_dist:.1f} m)",
            )

        # 5) Yalnızca karesel alanın içinde yüzeye çık!
        if self.state == G1State.YUZEYE_CIK:
            if depth_m <= c.surface_depth_m or self.state_s >= 12.0:
                res.reached = True
                res.arrived_s = round(self.elapsed_s, 1)
                self._enter(G1State.YUZEY_ISLEM)
                return Gorev1StepOutput(
                    target_depth_m=0.0,
                    state=self.state.name,
                    active_wp=wp.index,
                    note=f"WP{wp.index} yüzeye çıkıldı",
                )
            return Gorev1StepOutput(
                target_depth_m=0.0,
                state=self.state.name,
                active_wp=wp.index,
                note=f"WP{wp.index} yüzeye çıkış ({depth_m:.2f} m)",
            )

        # 6) Yüzeyde koşullu fotoğraf + GPS sıfırlama
        if self.state == G1State.YUZEY_ISLEM:
            photo_trigger: int | None = None
            if gps_fix is not None:
                self.kestirici.sabitle(*gps_fix)
                self._gps_reset_for_current = True
                res.gps_reset_done = True

            if self.state_s >= 0.8 and not self._photo_done_for_current:
                self._photo_done_for_current = True
                if wp.camera_on:
                    photo_trigger = wp.index
                    res.photo_taken = True

            if self.state_s >= c.surface_hold_s:
                if self.active_idx + 1 < len(self.waypoints):
                    self.active_idx += 1
                    self._enter(G1State.DAL)
                    nxt = self.waypoints[self.active_idx]
                    return Gorev1StepOutput(
                        target_depth_m=c.cruise_depth_m,
                        capture_photo_wp=photo_trigger,
                        state=self.state.name,
                        active_wp=nxt.index,
                        note=f"WP{wp.index} tamam -> WP{nxt.index} için dalış",
                    )
                self._enter(G1State.BITTI)
                return Gorev1StepOutput(
                    target_depth_m=0.0,
                    capture_photo_wp=photo_trigger,
                    state=self.state.name,
                    active_wp=wp.index,
                    note="3/3 Waypoint tamamlandı!",
                )

            cam_txt = "FOTOĞRAF ÇEKİLDİ" if (wp.camera_on and self._photo_done_for_current) else (
                "Kamera AÇIK (hazır)" if wp.camera_on else "Kamera KAPALI (çekilmeyecek)"
            )
            gps_txt = "GPS SIFIRLANDI" if self._gps_reset_for_current else "GPS aranıyor"
            return Gorev1StepOutput(
                target_depth_m=0.0,
                capture_photo_wp=photo_trigger,
                state=self.state.name,
                active_wp=wp.index,
                note=f"WP{wp.index} yüzey: {cam_txt} | {gps_txt}",
            )

        return Gorev1StepOutput(state=self.state.name)
