"""Saf Python (rclpy gerektirmez): TEKNOFEST 2026 Yıldızlar Görev 2.1 otonom durum makinesi.

Akış:
  DAL -> PINGER_GUDUM -> KAPI_GECIS -> KAPI_CIKIS -> PRIZMA_ARA -> PRIZMA_ORBIT -> BITTI

Gerçekçi kısıtlar:
  - Pasif 45 kHz pingerden YALNIZCA yön açısı (bearing_deg) okunur (mesafe kullanılmaz).
  - Konum hilesi (ground-truth /odom) YOKTUR: kapı geçişi ve prizma 360° yörüngesi
    tamamen ön kameradan gelen görsel geri besleme + pusula + derinlik ile yürütülür!
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from mergen_navigation.dead_reckoning import aci_farki


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


class G2State(Enum):
    IDLE = auto()
    DAL = auto()
    PINGER_GUDUM = auto()
    KAPI_GECIS = auto()
    KAPI_CIKIS = auto()
    PRIZMA_ARA = auto()
    PRIZMA_ORBIT = auto()
    BITTI = auto()


@dataclass
class Gorev2Config:
    gate_depth_m: float = 2.90        # Tabana oturan 2.2 m yüksek kapının tam ortası (z=-2.90 m)
    prism_depth_m: float = 3.42       # 4.0 m tabandaki prizmaya tam karşıdan bakış (harf ekranın tam ortasında!)
    depth_tol_m: float = 0.22
    pinger_surge: float = 0.58
    gate_surge: float = 0.52
    gate_clear_surge: float = 0.58
    gate_clear_s: float = 6.2         # kapıdan ~1.5 m ileri temiz çıkış (~3.4 m -> doğrudan prizma yörünge yarıçapı!)
    gate_pass_width_norm: float = 0.48
    prism_search_surge: float = 0.22
    prism_target_area: float = 0.12   # prizma etrafında ~2.5 m ideal mesafe (A/B/C ekranın tam ortasında!)
    prism_orbit_sway: float = 0.28    # pürüzsüz yanal kayma ile her yüze net okuma süresi
    prism_orbit_timeout_s: float = 95.0
    max_duration_s: float = 600.0


@dataclass
class Gorev2Observation:
    compass_deg: float = 0.0
    depth_m: float = 0.4
    pinger_valid: bool = False
    pinger_bearing_deg: float = 0.0   # + sağ (CW), - sol (CCW)
    gate_detected: bool = False
    gate_dx: float = 0.0              # + kapı sağda
    gate_dy: float = 0.0              # + kapı aşağıda
    gate_width_norm: float = 0.0
    prism_detected: bool = False
    prism_dx: float = 0.0             # + prizma sağda
    prism_area_ratio: float = 0.0
    prism_faces_locked: int = 0
    prism_solved: bool = False


@dataclass
class Gorev2StepOutput:
    surge: float = 0.0                # REP-103: + ileri
    sway: float = 0.0                 # REP-103: + sola
    yaw_rate: float = 0.0             # REP-103: + sola (CCW)
    target_depth_m: float | None = None
    state: str = "IDLE"
    gate_passed: bool = False
    prism_solved: bool = False
    note: str = ""


class Gorev2MissionFSM:
    def __init__(self, cfg: Gorev2Config | None = None):
        self.cfg = cfg or Gorev2Config()
        self.state = G2State.IDLE
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self.gate_passed = False
        self.prism_solved = False
        self._gate_seen_s = 0.0
        self._gate_close = False
        self._gate_max_w = 0.0
        self._gate_lost_s = 0.0
        self._pinger_passed = False
        self._post_pinger_s = 0.0
        self._orbit_cum_deg = 0.0
        self._prev_compass: float | None = None
        self._prism_lost_s = 0.0
        self._sway_trim = 0.0
        self._orbit_sway_boost = 0.0
        self._target_depth = self.cfg.gate_depth_m

    def start(self) -> None:
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self.gate_passed = False
        self.prism_solved = False
        self._gate_seen_s = 0.0
        self._gate_close = False
        self._gate_max_w = 0.0
        self._gate_lost_s = 0.0
        self._pinger_passed = False
        self._post_pinger_s = 0.0
        self._orbit_cum_deg = 0.0
        self._prev_compass = None
        self._prism_lost_s = 0.0
        self._sway_trim = 0.0
        self._orbit_sway_boost = 0.0
        self._target_depth = self.cfg.gate_depth_m
        self.state = G2State.DAL

    def _enter(self, new_state: G2State) -> None:
        self.state = new_state
        self.state_s = 0.0
        if new_state == G2State.KAPI_GECIS:
            self._sway_trim = 0.0
            self._gate_max_w = 0.0
        if new_state == G2State.KAPI_CIKIS:
            self._pinger_passed = False
            self._post_pinger_s = 0.0
        if new_state == G2State.PRIZMA_ORBIT:
            self._orbit_cum_deg = 0.0
            self._prev_compass = None
            self._prism_lost_s = 0.0
            self._orbit_sway_boost = 0.0

    def step(self, dt: float, obs: Gorev2Observation) -> Gorev2StepOutput:
        c = self.cfg
        if self.state in (G2State.IDLE, G2State.BITTI):
            return Gorev2StepOutput(
                state=self.state.name,
                gate_passed=self.gate_passed,
                prism_solved=self.prism_solved,
                note="Görev 2.1 tamamlandı!" if self.state == G2State.BITTI else "Beklemede",
            )

        self.elapsed_s += dt
        self.state_s += dt
        if self.elapsed_s >= c.max_duration_s:
            self._enter(G2State.BITTI)
            return Gorev2StepOutput(state=self.state.name, gate_passed=self.gate_passed, note="Süre doldu")

        # 1) Dalış: kapı hizasına (2.0 m) in
        if self.state == G2State.DAL:
            self._target_depth = c.gate_depth_m
            if abs(obs.depth_m - c.gate_depth_m) <= c.depth_tol_m or self.state_s >= 8.0:
                self._enter(G2State.PINGER_GUDUM)
            return Gorev2StepOutput(
                target_depth_m=c.gate_depth_m,
                state=self.state.name,
                note=f"Kapı derinliğine dalış ({obs.depth_m:.2f}/{c.gate_depth_m:.2f} m)",
            )

        # 2) 45 kHz Pinger yönüne güdüm (yalnızca pasif kerteriz açısı!) -> kapı görülünce anında frenleyip görsel servoya geç
        if self.state == G2State.PINGER_GUDUM:
            if obs.gate_detected:
                self._gate_seen_s += dt
                if self._gate_seen_s >= 0.2:
                    self._gate_close = False
                    self._enter(G2State.KAPI_GECIS)
                    return Gorev2StepOutput(
                        surge=c.gate_surge,
                        yaw_rate=_clamp(-obs.gate_dx * 0.45, -0.30, 0.30),
                        target_depth_m=c.gate_depth_m,
                        state=self.state.name,
                        note="Ön kamerada kapı tespit edildi -> görsel hizalama!",
                    )
                # Kapı ilk kez görüldüğü anda pinger dönüşünü ANINDA frenle ve kapıya kilitle (asla geçip gitme!)
                return Gorev2StepOutput(
                    surge=0.12,
                    yaw_rate=_clamp(-obs.gate_dx * 0.30, -0.20, 0.20),
                    target_depth_m=c.gate_depth_m,
                    state=self.state.name,
                    note=f"Kapı doğrulama freni (dx={obs.gate_dx:+.2f})",
                )
            else:
                self._gate_seen_s = 0.0

            if obs.pinger_valid:
                # 1 PPS pinger ile asla hedefi atlamamak için yumuşak ve yavaş dönüş (maks ~18°/sn!)
                max_yaw = 0.20 if abs(obs.pinger_bearing_deg) < 28.0 else 0.32
                yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.012, -max_yaw, max_yaw)
                if abs(obs.pinger_bearing_deg) > 40.0:
                    surge = 0.0  # kapıya ters başlıyorsak önce yerinde yavaşça pinger yönüne dön!
                elif abs(obs.pinger_bearing_deg) > 22.0:
                    surge = 0.16
                else:
                    surge = c.pinger_surge
                return Gorev2StepOutput(
                    surge=surge,
                    yaw_rate=yaw_ccw,
                    target_depth_m=c.gate_depth_m,
                    state=self.state.name,
                    note=f"45 kHz Pinger takibi: kerteriz {obs.pinger_bearing_deg:+.1f}°",
                )
            return Gorev2StepOutput(
                yaw_rate=0.16,
                target_depth_m=c.gate_depth_m,
                state=self.state.name,
                note="45 kHz Pinger darbesi bekleniyor...",
            )

        # 3) Ön kamera ile dikdörtgen kapı merkezine görsel servo + sönümlü akıntı telafisi
        if self.state == G2State.KAPI_GECIS:
            if obs.gate_detected:
                self._gate_lost_s = 0.0
                self._gate_max_w = max(self._gate_max_w, obs.gate_width_norm)
                if obs.gate_width_norm >= c.gate_pass_width_norm:
                    self._gate_close = True
                # Yalnızca kapıya neredeyse hizalıyken (_sway_trim sönümlü) yan akıntıyı öğren -> çift integratör salınımı yok!
                if abs(obs.gate_dx) < 0.30:
                    self._sway_trim = _clamp(
                        self._sway_trim * (1.0 - 0.15 * dt) - obs.gate_dx * 0.16 * dt, -0.25, 0.25
                    )
                # Kapı sağdaysa (gate_dx > 0) -> sağa dön (yaw_ccw < 0) ve sağa ötele (sway < 0)
                yaw_ccw = _clamp(-obs.gate_dx * 0.45, -0.35, 0.35)
                sway = _clamp(-obs.gate_dx * 0.50 + self._sway_trim, -0.48, 0.48)
                # Tabana oturan kapı açıklığı 1.8..4.0 m -> derinliği daima güvenli [2.35..3.25] m aralığında tut!
                self._target_depth = _clamp(self._target_depth + obs.gate_dy * 0.25 * dt, 2.35, 3.25)
                # Karşı akıntıya rağmen daima geçide yaklaş (asla geri sürüklenme!)
                if abs(obs.gate_dx) < 0.30:
                    surge = c.gate_surge
                elif abs(obs.gate_dx) < 0.60:
                    surge = 0.32
                else:
                    surge = 0.18
                if obs.gate_width_norm >= 0.86:
                    self._enter(G2State.KAPI_CIKIS)
                return Gorev2StepOutput(
                    surge=surge,
                    sway=sway,
                    yaw_rate=yaw_ccw,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    note=f"Kapı görsel servo: dx={obs.gate_dx:+.2f}, dy={obs.gate_dy:+.2f}, w={obs.gate_width_norm:.2f}",
                )
            self._gate_lost_s += dt
            # Fiziksel akustik doğrulama: 45 kHz pinger arkamızda kaldıysa (>105°) veya kapının tam ağzındayken kaybolduysa
            # -> geçidin içinden geçiyoruz; kısa parazitlerde (pinger hâlâ öndeyken) erken KAPI_CIKIS'a atlama!
            pinger_behind = obs.pinger_valid and abs(obs.pinger_bearing_deg) > 105.0
            very_close_exit = self._gate_max_w >= 0.72 and self._gate_lost_s >= 0.35
            long_close_exit = self._gate_close and self._gate_lost_s >= 1.2
            if pinger_behind or very_close_exit or long_close_exit:
                self._enter(G2State.KAPI_CIKIS)
                if pinger_behind:
                    self._pinger_passed = True
                return Gorev2StepOutput(
                    surge=c.gate_clear_surge,
                    sway=self._sway_trim,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    note="Kapı içinden geçiliyor (pinger doğrulamalı / derinlik sabit!)",
                )
            yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.016, -0.32, 0.32) if obs.pinger_valid else 0.0
            return Gorev2StepOutput(
                surge=0.38,
                sway=self._sway_trim,
                yaw_rate=yaw_ccw,
                target_depth_m=self._target_depth,
                state=self.state.name,
                note="Kapı yeniden hizalanıyor...",
            )

        # 4) Kapıdan TAMAMEN çıkana kadar (45 kHz pinger arkamızda kalana dek + temiz çıkış payı) derinliği KORU!
        if self.state == G2State.KAPI_CIKIS:
            if obs.pinger_valid and abs(obs.pinger_bearing_deg) > 105.0:
                self._pinger_passed = True
            if self._pinger_passed:
                self._post_pinger_s += dt
            # Karşı akıntıda asla kapıdan önce bitirme: pinger geçerliyse önce pingerin geride kalmasını bekle!
            if obs.pinger_valid:
                prism_close_ahead = self._post_pinger_s >= 1.8 and obs.prism_detected and obs.prism_area_ratio >= 0.09
                done_clear = (self._post_pinger_s >= 3.6) or prism_close_ahead or (self.state_s >= 14.0)
            else:
                prism_close_ahead = self.state_s >= 3.5 and obs.prism_detected and obs.prism_area_ratio >= 0.09
                done_clear = (self.state_s >= c.gate_clear_s) or prism_close_ahead

            if done_clear:
                self.gate_passed = True
                self._enter(G2State.PRIZMA_ARA)
                return Gorev2StepOutput(
                    surge=0.0,
                    target_depth_m=c.prism_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    note="Kapı geçişi TAMAM (+40 Puan) -> Prizma derinliğine dalış",
                )

            # Pinger hâlâ öndeyse geçidin tam ortasını tutmaya devam et; arkaya geçtiyse dümdüz temiz çık!
            yaw_ccw = 0.0
            sway = self._sway_trim
            if not self._pinger_passed:
                if obs.gate_detected:
                    self._sway_trim = _clamp(self._sway_trim - obs.gate_dx * 0.25 * dt, -0.35, 0.35)
                    sway = _clamp(-obs.gate_dx * 0.45 + self._sway_trim, -0.55, 0.55)
                    yaw_ccw = _clamp(-obs.gate_dx * 0.40, -0.35, 0.35)
                elif obs.pinger_valid and abs(obs.pinger_bearing_deg) < 55.0:
                    yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.018, -0.25, 0.25)
            return Gorev2StepOutput(
                surge=0.65 if not self._pinger_passed else c.gate_clear_surge,
                sway=sway,
                yaw_rate=yaw_ccw,
                target_depth_m=self._target_depth,
                state=self.state.name,
                note=f"Kapı içinden geçiş (pinger={'GECILDI' if self._pinger_passed else 'ONDE'}, t={self._post_pinger_s:.1f}s)",
            )

        # 5) Kapının hemen arkasındaki eşkenar üçgen prizma derinliğine inip ön kamerayla bul
        if self.state == G2State.PRIZMA_ARA:
            # Önce prizma derinliğine (3.42 m) yaklaş ki prizma kadrajın tam ortasına otursun
            if abs(obs.depth_m - c.prism_depth_m) > 0.35 and self.state_s < 4.0:
                return Gorev2StepOutput(
                    surge=0.05,
                    target_depth_m=c.prism_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    note=f"Prizma derinliğine iniliyor ({obs.depth_m:.2f}/{c.prism_depth_m:.2f} m)",
                )
            if obs.prism_detected and obs.prism_area_ratio >= 0.015:
                self._enter(G2State.PRIZMA_ORBIT)
                return Gorev2StepOutput(
                    target_depth_m=c.prism_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    note="Üçgen prizma bulundu -> 360° inceleme turu başlıyor!",
                )
            # Kapıdan çapraz çıkıldıysa yavaş ve kararlı tarayarak prizmayı bul
            if self.state_s < 6.0:
                surge, yaw = c.prism_search_surge, -0.14
            else:
                surge, yaw = 0.0, 0.18
            return Gorev2StepOutput(
                surge=surge,
                yaw_rate=yaw,
                target_depth_m=c.prism_depth_m,
                state=self.state.name,
                gate_passed=True,
                note=f"Prizma aranıyor (derinlik={obs.depth_m:.2f} m)",
            )

        # 6) Prizma etrafında görsel 360° yörünge (sway + prizmaya kilitli yaw + akıntıya uyarlı mesafe tutma)
        if self.state == G2State.PRIZMA_ORBIT:
            d_comp = 0.0
            if self._prev_compass is not None:
                d_comp = abs(aci_farki(obs.compass_deg, self._prev_compass))
                self._orbit_cum_deg += d_comp
            self._prev_compass = obs.compass_deg

            if obs.prism_solved or self._orbit_cum_deg >= 380.0 or self.state_s >= c.prism_orbit_timeout_s:
                self.prism_solved = obs.prism_solved
                self._enter(G2State.BITTI)
                return Gorev2StepOutput(
                    target_depth_m=c.prism_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    prism_solved=self.prism_solved,
                    note=f"Prizma turu tamam ({obs.prism_faces_locked}/3 yüz, {self._orbit_cum_deg:.0f}°)",
                )

            if obs.prism_detected:
                self._prism_lost_s = 0.0
                # Prizmayı ön kameranın tam ortasında tut (prism_dx > 0 -> sağa dön yaw_ccw < 0)
                yaw_ccw = _clamp(-obs.prism_dx * 1.25, -0.60, 0.60)
                # Akıntıya karşı yörünge mesafesini (alan oranı ~0.12) koru
                if obs.prism_area_ratio > 0.42:
                    surge = -0.14 if self.state_s > 2.5 else 0.0
                else:
                    area_err = c.prism_target_area - obs.prism_area_ratio
                    if abs(area_err) < 0.018:
                        surge = 0.0
                    else:
                        surge = _clamp(area_err * 4.2, -0.22, 0.45)
                # Güçlü ters akıntıda yörünge duraklamasın: açısal ilerleme düşükse yanal gücü kademeli artır!
                if abs(obs.prism_dx) < 0.35 and dt > 0.0:
                    ang_rate = d_comp / dt
                    if ang_rate < 4.5:
                        self._orbit_sway_boost = _clamp(self._orbit_sway_boost + 0.08 * dt, 0.0, 0.32)
                    elif ang_rate > 9.0:
                        self._orbit_sway_boost = _clamp(self._orbit_sway_boost - 0.10 * dt, 0.0, 0.32)
                sway = (
                    _clamp(c.prism_orbit_sway + self._orbit_sway_boost, 0.0, 0.62)
                    if abs(obs.prism_dx) < 0.38
                    else 0.14
                )
                return Gorev2StepOutput(
                    surge=surge,
                    sway=sway,
                    yaw_rate=yaw_ccw,
                    target_depth_m=c.prism_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    note=f"Prizma 360° tur ({obs.prism_faces_locked}/3 yüz, {self._orbit_cum_deg:.0f}°)",
                )

            # Prizma kısa süre kadrajdan çıkarsa sola doğru dönüp geri yakala
            self._prism_lost_s += dt
            return Gorev2StepOutput(
                surge=0.05,
                sway=0.0,
                yaw_rate=-0.38,  # sola kayarken prizma sağa kaçar -> sağa dönerek geri yakala!
                target_depth_m=c.prism_depth_m,
                state=self.state.name,
                gate_passed=True,
                note=f"Prizma kadraj düzeltiliyor ({obs.prism_faces_locked}/3 yüz)",
            )

        return Gorev2StepOutput(state=self.state.name)


# =============================================================================
# TEKNOFEST 2026 Yıldızlar — Görev 2.2 (Seçmeli 2: Pingerli Geçit + Yeşil Halka)
# =============================================================================


class G22State(Enum):
    IDLE = auto()
    DAL = auto()
    PINGER_GUDUM = auto()
    KAPI_GECIS = auto()
    KAPI_CIKIS = auto()
    HALKA_ARA = auto()
    HALKA_GECIS = auto()
    HALKA_CIKIS = auto()
    BITTI = auto()


@dataclass
class Gorev22Config:
    gate_depth_m: float = 2.90        # Tabana oturan pingerli kapının ortası
    hoop_search_depth_m: float = 2.20 # Kapı sonrası yeşil halkayı aramak için başlangıç derinliği
    depth_tol_m: float = 0.22
    pinger_surge: float = 0.58
    gate_surge: float = 0.52
    gate_clear_surge: float = 0.58
    gate_clear_s: float = 5.6         # Kapıdan temiz çıkış (~1.2 m ileri, halka tam görüş alanında)
    gate_pass_width_norm: float = 0.48
    hoop_surge: float = 0.45
    hoop_clear_surge: float = 0.58
    hoop_clear_s: float = 5.5         # Hizalı derinliği koruyarak yeşil halkadan tam çıkış (~3.0 m)
    hoop_pass_width_norm: float = 0.44
    hoop_enter_width_norm: float = 0.74
    max_duration_s: float = 600.0


@dataclass
class Gorev22Observation:
    compass_deg: float = 0.0
    depth_m: float = 0.4
    pinger_valid: bool = False
    pinger_bearing_deg: float = 0.0
    gate_detected: bool = False
    gate_dx: float = 0.0
    gate_dy: float = 0.0
    gate_width_norm: float = 0.0
    hoop_detected: bool = False
    hoop_dx: float = 0.0
    hoop_dy: float = 0.0
    hoop_width_norm: float = 0.0


@dataclass
class Gorev22StepOutput:
    surge: float = 0.0
    sway: float = 0.0
    yaw_rate: float = 0.0
    target_depth_m: float | None = None
    state: str = "IDLE"
    gate_passed: bool = False
    hoop_passed: bool = False
    score: int = 0
    note: str = ""


class Gorev22MissionFSM:
    """Görev 2.2 (Seçmeli 2 — 70 Puan): 45 kHz Pingerli Geçit (+40) -> Yeşil Dairesel Halka (+30)."""

    def __init__(self, cfg: Gorev22Config | None = None):
        self.cfg = cfg or Gorev22Config()
        self.state = G22State.IDLE
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self.gate_passed = False
        self.hoop_passed = False
        self._gate_seen_s = 0.0
        self._gate_close = False
        self._gate_max_w = 0.0
        self._gate_lost_s = 0.0
        self._pinger_passed = False
        self._post_pinger_s = 0.0
        self._hoop_seen_s = 0.0
        self._hoop_close = False
        self._hoop_lost_s = 0.0
        self._sway_trim = 0.0
        self._target_depth = self.cfg.gate_depth_m

    def start(self) -> None:
        self.elapsed_s = 0.0
        self.state_s = 0.0
        self.gate_passed = False
        self.hoop_passed = False
        self._gate_seen_s = 0.0
        self._gate_close = False
        self._gate_max_w = 0.0
        self._gate_lost_s = 0.0
        self._pinger_passed = False
        self._post_pinger_s = 0.0
        self._hoop_seen_s = 0.0
        self._hoop_close = False
        self._hoop_lost_s = 0.0
        self._sway_trim = 0.0
        self._target_depth = self.cfg.gate_depth_m
        self.state = G22State.DAL

    def _enter(self, new_state: G22State) -> None:
        self.state = new_state
        self.state_s = 0.0
        if new_state in (G22State.KAPI_GECIS, G22State.HALKA_GECIS):
            self._sway_trim = 0.0
        if new_state == G22State.KAPI_GECIS:
            self._gate_max_w = 0.0
        if new_state == G22State.KAPI_CIKIS:
            self._pinger_passed = False
            self._post_pinger_s = 0.0

    def _score(self) -> int:
        return (40 if self.gate_passed else 0) + (30 if self.hoop_passed else 0)

    def step(self, dt: float, obs: Gorev22Observation) -> Gorev22StepOutput:
        c = self.cfg
        if self.state in (G22State.IDLE, G22State.BITTI):
            return Gorev22StepOutput(
                state=self.state.name,
                gate_passed=self.gate_passed,
                hoop_passed=self.hoop_passed,
                score=self._score(),
                note=f"Görev 2.2 tamamlandı ({self._score()}/70 Puan)!" if self.state == G22State.BITTI else "Beklemede",
            )

        self.elapsed_s += dt
        self.state_s += dt
        if self.elapsed_s >= c.max_duration_s:
            self._enter(G22State.BITTI)
            return Gorev22StepOutput(
                state=self.state.name,
                gate_passed=self.gate_passed,
                hoop_passed=self.hoop_passed,
                score=self._score(),
                note="Süre doldu",
            )

        # 1) Dalış: kapı derinliğine (2.90 m) in
        if self.state == G22State.DAL:
            self._target_depth = c.gate_depth_m
            if abs(obs.depth_m - c.gate_depth_m) <= c.depth_tol_m or self.state_s >= 8.0:
                self._enter(G22State.PINGER_GUDUM)
            return Gorev22StepOutput(
                target_depth_m=c.gate_depth_m,
                state=self.state.name,
                note=f"Kapı derinliğine dalış ({obs.depth_m:.2f}/{c.gate_depth_m:.2f} m)",
            )

        # 2) 45 kHz Pinger kerterizi -> kapı görülünce anında frenleyip görsel servoya geç
        if self.state == G22State.PINGER_GUDUM:
            if obs.gate_detected:
                self._gate_seen_s += dt
                if self._gate_seen_s >= 0.2:
                    self._gate_close = False
                    self._enter(G22State.KAPI_GECIS)
                    return Gorev22StepOutput(
                        surge=c.gate_surge,
                        yaw_rate=_clamp(-obs.gate_dx * 0.45, -0.30, 0.30),
                        target_depth_m=c.gate_depth_m,
                        state=self.state.name,
                        note="Pingerli geçit tespit edildi -> görsel hizalama!",
                    )
                # Kapı ilk kez görüldüğü anda pinger dönüşünü ANINDA frenle (asla dönüp geçme!)
                return Gorev22StepOutput(
                    surge=0.12,
                    yaw_rate=_clamp(-obs.gate_dx * 0.30, -0.20, 0.20),
                    target_depth_m=c.gate_depth_m,
                    state=self.state.name,
                    note=f"Geçit doğrulama freni (dx={obs.gate_dx:+.2f})",
                )
            else:
                self._gate_seen_s = 0.0

            if obs.pinger_valid:
                # 1 PPS pinger ile asla hedefi atlamamak için yumuşak ve yavaş dönüş (maks ~18°/sn!)
                max_yaw = 0.20 if abs(obs.pinger_bearing_deg) < 28.0 else 0.32
                yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.012, -max_yaw, max_yaw)
                if abs(obs.pinger_bearing_deg) > 40.0:
                    surge = 0.0  # kapıya ters başlıyorsak önce yerinde yavaşça pinger yönüne dön!
                elif abs(obs.pinger_bearing_deg) > 22.0:
                    surge = 0.16
                else:
                    surge = c.pinger_surge
                return Gorev22StepOutput(
                    surge=surge,
                    yaw_rate=yaw_ccw,
                    target_depth_m=c.gate_depth_m,
                    state=self.state.name,
                    note=f"45 kHz Pinger takibi: kerteriz {obs.pinger_bearing_deg:+.1f}°",
                )
            return Gorev22StepOutput(
                yaw_rate=0.16,
                target_depth_m=c.gate_depth_m,
                state=self.state.name,
                note="45 kHz Pinger darbesi bekleniyor...",
            )

        # 3) 1. Hedef: Pingerli geçit görsel servo + sönümlü akıntı telafisi
        if self.state == G22State.KAPI_GECIS:
            if obs.gate_detected:
                self._gate_lost_s = 0.0
                self._gate_max_w = max(self._gate_max_w, obs.gate_width_norm)
                if obs.gate_width_norm >= c.gate_pass_width_norm:
                    self._gate_close = True
                if abs(obs.gate_dx) < 0.30:
                    self._sway_trim = _clamp(
                        self._sway_trim * (1.0 - 0.15 * dt) - obs.gate_dx * 0.16 * dt, -0.25, 0.25
                    )
                yaw_ccw = _clamp(-obs.gate_dx * 0.45, -0.35, 0.35)
                sway = _clamp(-obs.gate_dx * 0.50 + self._sway_trim, -0.48, 0.48)
                self._target_depth = _clamp(self._target_depth + obs.gate_dy * 0.25 * dt, 2.35, 3.25)
                if abs(obs.gate_dx) < 0.30:
                    surge = c.gate_surge
                elif abs(obs.gate_dx) < 0.60:
                    surge = 0.32
                else:
                    surge = 0.18
                if obs.gate_width_norm >= 0.86:
                    self._enter(G22State.KAPI_CIKIS)
                return Gorev22StepOutput(
                    surge=surge,
                    sway=sway,
                    yaw_rate=yaw_ccw,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    note=f"Geçit hizalama: dx={obs.gate_dx:+.2f}, w={obs.gate_width_norm:.2f}",
                )
            self._gate_lost_s += dt
            pinger_behind = obs.pinger_valid and abs(obs.pinger_bearing_deg) > 105.0
            very_close_exit = self._gate_max_w >= 0.72 and self._gate_lost_s >= 0.35
            long_close_exit = self._gate_close and self._gate_lost_s >= 1.2
            if pinger_behind or very_close_exit or long_close_exit:
                self._enter(G22State.KAPI_CIKIS)
                if pinger_behind:
                    self._pinger_passed = True
                return Gorev22StepOutput(
                    surge=c.gate_clear_surge,
                    sway=self._sway_trim,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    note="Pingerli geçitten çıkılıyor (pinger doğrulamalı / derinlik sabit!)",
                )
            yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.016, -0.32, 0.32) if obs.pinger_valid else 0.0
            return Gorev22StepOutput(
                surge=0.38,
                sway=self._sway_trim,
                yaw_rate=yaw_ccw,
                target_depth_m=self._target_depth,
                state=self.state.name,
                note="Geçit yeniden hizalanıyor...",
            )

        # 4) Pingerli geçitten tamamen çıkış (+40 Puan; karşı akıntıda 45 kHz pinger arkada kalmadan bitmez!)
        if self.state == G22State.KAPI_CIKIS:
            if obs.pinger_valid and abs(obs.pinger_bearing_deg) > 105.0:
                self._pinger_passed = True
            if self._pinger_passed:
                self._post_pinger_s += dt
            done_clear = (
                (self._post_pinger_s >= 3.2) or (self.state_s >= 14.0)
                if obs.pinger_valid
                else (self.state_s >= c.gate_clear_s)
            )
            if done_clear:
                self.gate_passed = True
                self._target_depth = c.hoop_search_depth_m
                self._hoop_seen_s = 0.0
                self._hoop_close = False
                self._enter(G22State.HALKA_ARA)
                return Gorev22StepOutput(
                    surge=0.0,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    gate_passed=True,
                    score=self._score(),
                    note="1. Hedef TAMAM (+40 Puan) -> Yeşil dairesel halka aranıyor",
                )
            yaw_ccw = 0.0
            sway = self._sway_trim
            if not self._pinger_passed:
                if obs.gate_detected:
                    self._sway_trim = _clamp(self._sway_trim - obs.gate_dx * 0.25 * dt, -0.35, 0.35)
                    sway = _clamp(-obs.gate_dx * 0.45 + self._sway_trim, -0.55, 0.55)
                    yaw_ccw = _clamp(-obs.gate_dx * 0.40, -0.35, 0.35)
                elif obs.pinger_valid and abs(obs.pinger_bearing_deg) < 55.0:
                    yaw_ccw = _clamp(-obs.pinger_bearing_deg * 0.018, -0.25, 0.25)
            return Gorev22StepOutput(
                surge=0.65 if not self._pinger_passed else c.gate_clear_surge,
                sway=sway,
                yaw_rate=yaw_ccw,
                target_depth_m=self._target_depth,
                state=self.state.name,
                note=f"Geçit içinden geçiş (pinger={'GECILDI' if self._pinger_passed else 'ONDE'}, t={self._post_pinger_s:.1f}s)",
            )

        # 5) 2. Hedef: Kapı arkasındaki yeşil dairesel halkayı ön kamerayla bul (yavaş tarama + anında fren!)
        if self.state == G22State.HALKA_ARA:
            if obs.hoop_detected:
                self._hoop_seen_s += dt
                if self._hoop_seen_s >= 0.2:
                    self._hoop_close = False
                    self._hoop_lost_s = 0.0
                    self._target_depth = obs.depth_m
                    self._enter(G22State.HALKA_GECIS)
                    return Gorev22StepOutput(
                        surge=0.10,
                        yaw_rate=_clamp(-obs.hoop_dx * 0.45, -0.30, 0.30),
                        target_depth_m=self._target_depth,
                        state=self.state.name,
                        gate_passed=True,
                        score=self._score(),
                        note="Yeşil dairesel halka tespit edildi -> 3B hizalama!",
                    )
                # Halka ilk görüldüğü anda tarama dönüşünü ANINDA frenle!
                return Gorev22StepOutput(
                    surge=0.0,
                    yaw_rate=_clamp(-obs.hoop_dx * 0.30, -0.18, 0.18),
                    target_depth_m=c.hoop_search_depth_m,
                    state=self.state.name,
                    gate_passed=True,
                    score=self._score(),
                    note=f"Halka doğrulama freni (dx={obs.hoop_dx:+.2f})",
                )
            else:
                self._hoop_seen_s = 0.0

            # Yavaş ve kararlı tarama (~14°/sn): önce sola (+60°), sonra sağa (360°), ardından hafifçe ileri yaklaş!
            cycle_t = self.state_s % 32.0
            if cycle_t < 4.4:
                yaw_scan, surge_scan = 0.24, 0.0
            elif cycle_t < 28.5:
                yaw_scan, surge_scan = -0.24, 0.0
            else:
                yaw_scan, surge_scan = 0.0, 0.32
            return Gorev22StepOutput(
                surge=surge_scan,
                yaw_rate=yaw_scan,
                target_depth_m=c.hoop_search_depth_m,
                state=self.state.name,
                gate_passed=True,
                score=self._score(),
                note=f"Çapraz yeşil halka taranıyor (d={obs.depth_m:.2f} m)",
            )

        # 6) 2. Hedef: Yeşil dairesel halka 3B görsel servo (yatay dx + dikey dy + sönümlü akıntı trim!)
        if self.state == G22State.HALKA_GECIS:
            if obs.hoop_detected:
                self._hoop_lost_s = 0.0
                if obs.hoop_width_norm >= c.hoop_pass_width_norm:
                    self._hoop_close = True
                # Yatay + dikey merkezleme + salınımsız sönümlü akıntı trimi
                if abs(obs.hoop_dx) < 0.30:
                    self._sway_trim = _clamp(
                        self._sway_trim * (1.0 - 0.15 * dt) - obs.hoop_dx * 0.18 * dt, -0.25, 0.25
                    )
                yaw_ccw = _clamp(-obs.hoop_dx * 0.60, -0.45, 0.45)
                sway = _clamp(-obs.hoop_dx * 0.52 + self._sway_trim, -0.48, 0.48)
                # hoop_dy > 0 (halka aşağıda -> derinliği artır), hoop_dy < 0 (halka yukarıda -> yüksel)
                self._target_depth = _clamp(self._target_depth + obs.hoop_dy * 0.85 * dt, 0.85, 3.45)
                if abs(obs.hoop_dx) < 0.25 and abs(obs.hoop_dy) < 0.25:
                    surge = c.hoop_surge
                elif abs(obs.hoop_dx) < 0.50 and abs(obs.hoop_dy) < 0.45:
                    surge = 0.24
                else:
                    surge = 0.10
                if obs.hoop_width_norm >= c.hoop_enter_width_norm and abs(obs.hoop_dx) < 0.32 and abs(obs.hoop_dy) < 0.32:
                    self._enter(G22State.HALKA_CIKIS)
                return Gorev22StepOutput(
                    surge=surge,
                    sway=sway,
                    yaw_rate=yaw_ccw,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    gate_passed=True,
                    score=self._score(),
                    note=f"Halka 3B servo: dx={obs.hoop_dx:+.2f}, dy={obs.hoop_dy:+.2f}, w={obs.hoop_width_norm:.2f}",
                )

            self._hoop_lost_s += dt
            if self._hoop_close and self._hoop_lost_s >= 0.25:
                self._enter(G22State.HALKA_CIKIS)
                return Gorev22StepOutput(
                    surge=c.hoop_clear_surge,
                    sway=self._sway_trim,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    gate_passed=True,
                    score=self._score(),
                    note="Yeşil halkanın içinden geçiliyor (derinlik kilitli!)",
                )
            # Yaklaşmadan kaybolduysa aramaya geri dön
            if self._hoop_lost_s >= 2.0:
                self._enter(G22State.HALKA_ARA)
            return Gorev22StepOutput(
                surge=0.05,
                sway=self._sway_trim,
                yaw_rate=0.14,
                target_depth_m=self._target_depth,
                state=self.state.name,
                gate_passed=True,
                score=self._score(),
                note="Yeşil halka yeniden aranıyor...",
            )

        # 7) Yeşil dairesel halkadan tamamen çıkış (+30 Puan -> Toplam 70/70 Puan)
        if self.state == G22State.HALKA_CIKIS:
            if self.state_s >= c.hoop_clear_s:
                self.hoop_passed = True
                self._enter(G22State.BITTI)
                return Gorev22StepOutput(
                    surge=0.0,
                    target_depth_m=self._target_depth,
                    state=self.state.name,
                    gate_passed=True,
                    hoop_passed=True,
                    score=self._score(),
                    note="Görev 2.2 TAMAMLANDI (70/70 Puan)!",
                )
            return Gorev22StepOutput(
                surge=c.hoop_clear_surge,
                sway=self._sway_trim,
                target_depth_m=self._target_depth,
                state=self.state.name,
                gate_passed=True,
                score=self._score(),
                note=f"Yeşil halkadan geçiş ({self.state_s:.1f}/{c.hoop_clear_s:.1f}s, d={self._target_depth:.2f}m)",
            )

        return Gorev22StepOutput(state=self.state.name, gate_passed=self.gate_passed, hoop_passed=self.hoop_passed, score=self._score())
