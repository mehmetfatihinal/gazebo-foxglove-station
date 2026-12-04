"""Firmware-bağımsız şerit parkuru ve devriye görev durum makinesi.

Kaynak: ~/Desktop/line_follower/mergen/takipci.py
ALACAKART'a özel "T 90" / "D 0" metin komutları yerine yapılandırılmış ROS 2
eylemleri (`turn_delta_deg`, `target_depth_m`, `stop_motion`) ve normalize
REP-103 hızları (`surge`, `sway`, `yaw_rate` in -1..1) üretir.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LaneMissionConfig:
    mode: str = "red_black_track"     # "lane_patrol" | "red_black_track"
    expected_corners: int = 2
    expected_corner_dirs: tuple[int, ...] = (1, -1)
    kp_angle: float = 0.015           # derece -> yaw_rate (-1..1)
    kd_angle: float = 0.0020
    kp_lateral: float = 0.60          # lateral_norm -> sway (-1..1) (yan akıntıya karşı sıkı merkezleme)
    ema: float = 0.25
    deadzone_angle_deg: float = 2.0
    deadzone_lateral: float = 0.04
    max_yaw_rate: float = 0.42
    max_sway: float = 0.52
    cruise_surge: float = 0.30
    search_surge: float = 0.24
    approach_surge: float = 0.20
    conf_threshold: float = 0.30
    corner_conf_threshold: float = 0.45
    corner_confirm_s: float = 0.30
    corner_trigger_prox: float = 0.84
    corner_advance_s: float = 0.0     # Gazebo kamera gecikmesinde köşeyi taşmamak için anında dön!
    corner_advance_surge: float = 0.32
    corner_turn_deg: float = 90.0
    corner_turn_min_s: float = 1.6
    corner_turn_timeout_s: float = 4.2
    corner_align_angle_deg: float = 22.0
    corner_cooldown_s: float = 3.0
    lost_timeout_s: float = 3.0
    search_timeout_s: float = 14.0
    patrol_turn_s: float = 8.0
    max_empty_turns: int = 3


@dataclass
class LaneObservation:
    detected: bool = False
    angle_deg: float = 0.0            # + = şerit sağa yatık -> sağa dönmeli
    lateral_norm: float = 0.0         # + = şerit sağda -> sağa ötelemeli
    confidence: float = 0.0
    corner_detected: bool = False
    corner_dir: int = 0               # +1 sağ, -1 sol
    corner_proximity: float = 0.0
    corner_confidence: float = 0.0


@dataclass
class MissionStepOutput:
    surge: float = 0.0                # REP-103: + ileri
    sway: float = 0.0                 # REP-103: + sola
    yaw_rate: float = 0.0             # REP-103: + sola (CCW)
    turn_delta_deg: float | None = None   # + sağa (CW)
    target_depth_m: float | None = None
    stop_motion: bool = False
    state: str = "IDLE"
    note: str = ""


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


class LaneMissionFSM:
    def __init__(self, cfg: LaneMissionConfig | None = None):
        self.cfg = cfg or LaneMissionConfig()
        self.state = "IDLE"
        self._state_t0 = 0.0
        self._corner_count = 0
        self._empty_turns = 0
        self._straight_ok = False
        self._corner_cooldown_until = 0.0
        self._last_corner_dir = 0
        self._last_corner_t = -1e9
        self._yaw_ema = 0.0
        self._sway_ema = 0.0
        self._sway_trim = 0.0
        self._last_seen_lat = 0.0
        self._pending_turn_dir = 0
        self._post_corner_search = False
        self._search_pref = 0.0
        self._prev_t: float | None = None
        self._prev_angle = 0.0
        self._holds: dict[str, float] = {}

    def start(self, now_s: float) -> None:
        self.state = "SEARCH"
        self._state_t0 = now_s
        self._corner_count = 0
        self._empty_turns = 0
        self._straight_ok = False
        self._corner_cooldown_until = 0.0
        self._last_corner_dir = 0
        self._last_corner_t = -1e9
        self._yaw_ema = 0.0
        self._sway_ema = 0.0
        self._sway_trim = 0.0
        self._last_seen_lat = 0.0
        self._pending_turn_dir = 0
        self._post_corner_search = False
        self._search_pref = 0.0
        self._prev_t = None
        self._holds.clear()

    def stop(self) -> None:
        self.state = "IDLE"
        self._holds.clear()

    def _enter(self, new_state: str, now_s: float) -> None:
        self.state = new_state
        self._state_t0 = now_s
        self._holds.clear()

    def _held(self, name: str, cond: bool, now_s: float, dur_s: float) -> bool:
        if not cond:
            self._holds.pop(name, None)
            return False
        t0 = self._holds.setdefault(name, now_s)
        return (now_s - t0) >= dur_s

    def _track_cmd(self, obs: LaneObservation, now_s: float, surge: float, state: str) -> MissionStepOutput:
        c = self.cfg
        ang = obs.angle_deg if abs(obs.angle_deg) > c.deadzone_angle_deg else 0.0
        lat = obs.lateral_norm if abs(obs.lateral_norm) > c.deadzone_lateral else 0.0

        d_ang = 0.0
        dt_step = 0.0
        if self._prev_t is not None and (now_s - self._prev_t) > 1e-3:
            dt_step = min(0.5, now_s - self._prev_t)
            # Bulanık/dalgalı karelerde türev sıçramasını sınırla (sarsıntıyı önler)
            d_ang = _clamp((obs.angle_deg - self._prev_angle) / (now_s - self._prev_t), 55.0)
        self._prev_t = now_s
        self._prev_angle = obs.angle_deg

        # Yanal akıntı telafisi: şeride yakınken sönümlü trim öğren (güçlü yan akıntıyı salınımsız yener)
        if dt_step > 0.0 and abs(obs.lateral_norm) < 0.55:
            self._sway_trim = _clamp(
                self._sway_trim * (1.0 - 0.14 * dt_step) - lat * 0.24 * dt_step, 0.28
            )

        # angle_deg > 0 -> sağa dön -> REP-103 yaw_rate negatif
        raw_yaw = -(c.kp_angle * ang + c.kd_angle * d_ang)
        # lateral_norm > 0 -> şerit sağda -> sağa ötele -> REP-103 sway negatif
        raw_sway = -(c.kp_lateral * lat) + self._sway_trim

        self._yaw_ema += c.ema * (raw_yaw - self._yaw_ema)
        self._sway_ema += c.ema * (raw_sway - self._sway_ema)

        return MissionStepOutput(
            surge=surge,
            sway=_clamp(self._sway_ema, c.max_sway),
            yaw_rate=_clamp(self._yaw_ema, c.max_yaw_rate),
            state=state,
            note=f"aci={obs.angle_deg:+.1f} yanal={obs.lateral_norm:+.2f}",
        )

    def step(self, obs: LaneObservation, now_s: float) -> MissionStepOutput:
        c = self.cfg
        if self.state in ("IDLE", "FINISHED", "STOPPED"):
            return MissionStepOutput(state=self.state)

        elapsed = now_s - self._state_t0
        seen = obs.detected and obs.confidence >= c.conf_threshold
        is_track = c.mode == "red_black_track"
        # Yalnızca düz takipteyken son görülen tarafı kaydet (CORNER_TURN ortasındaki eski bacak yönü bozmasın!)
        if seen and self.state in ("TRACK", "CORNER_APPROACH", "LOST", "SEARCH"):
            self._last_seen_lat = obs.lateral_norm

        if self._held(
            "straight",
            seen and not obs.corner_detected,
            now_s,
            c.corner_cooldown_s,
        ):
            self._straight_ok = True

        corner_sig = (
            obs.corner_detected
            and now_s >= self._corner_cooldown_until
            and self._straight_ok
            and obs.corner_confidence >= c.corner_conf_threshold
        )
        if corner_sig and obs.corner_dir != 0:
            self._last_corner_dir = obs.corner_dir
            self._last_corner_t = now_s

        if self.state == "CORNER_TURN":
            aligned = seen and abs(obs.angle_deg) <= c.corner_align_angle_deg
            if elapsed >= c.corner_turn_min_s and self._held("aligned", aligned, now_s, 0.3):
                self._corner_count += 1
                self._corner_cooldown_until = now_s + c.corner_cooldown_s
                self._straight_ok = False
                self._post_corner_search = False
                self._enter("TRACK", now_s)
                return self._track_cmd(obs, now_s, c.cruise_surge, "TRACK")
            if elapsed >= c.corner_turn_timeout_s:
                self._corner_count += 1
                self._corner_cooldown_until = now_s + c.corner_cooldown_s
                self._straight_ok = False
                # Dönüş sonrası yeni bacak HER ZAMAN köşenin iç tarafındadır: sağ(+1)->sol(+sway), sol(-1)->sağ(-sway)
                self._post_corner_search = True
                self._search_pref = 1.0 if self._pending_turn_dir >= 0 else -1.0
                self._enter("SEARCH", now_s)
                return MissionStepOutput(
                    surge=0.20,
                    sway=self._search_pref * 0.45,
                    state="SEARCH",
                    note="donus tamam -> yeni bacak araniyor",
                )
            # Dönüşün ikinci yarısında (2.0s+) baş açısı ~90° oturmuştur:
            # hem ileri hafif itki (ters akıntıda bacağın gerisine sürüklenmeyi önler)
            # hem köşe iç tarafına yanal destek ver -> yeni bacağın tam üstüne otur!
            if elapsed >= 2.0:
                sway_hold = 0.34 if self._pending_turn_dir >= 0 else -0.34
                return MissionStepOutput(
                    surge=0.22, sway=sway_hold, state="CORNER_TURN", note=f"donus+hizala ({elapsed:.1f}s)"
                )
            return MissionStepOutput(state="CORNER_TURN", note=f"donuyor ({elapsed:.1f}s)")

        if self.state == "CORNER_ADVANCE":
            # 60° eğik kamera köşeyi ~0.55 m önden gördüğü için önce gövdeyi tam köşe üstüne taşı, sonra dön!
            if elapsed >= c.corner_advance_s:
                direction = self._pending_turn_dir
                self._yaw_ema = 0.0
                self._sway_ema = 0.0
                self._sway_trim = 0.0
                self._last_seen_lat = 0.0
                self._prev_t = None
                self._enter("CORNER_TURN", now_s)
                return MissionStepOutput(
                    turn_delta_deg=c.corner_turn_deg * direction,
                    state="CORNER_TURN",
                    note=f"kose donusu {c.corner_turn_deg * direction:+.0f}°",
                )
            return MissionStepOutput(
                surge=c.corner_advance_surge,
                sway=self._sway_trim,
                state="CORNER_ADVANCE",
                note=f"kose merkezine ilerleniyor ({elapsed:.1f}/{c.corner_advance_s:.1f}s)",
            )

        if self.state == "PATROL_TURN":
            if elapsed >= c.patrol_turn_s:
                self._enter("SEARCH", now_s)
                return MissionStepOutput(state="SEARCH", note="180 donus tamam")
            return MissionStepOutput(state="PATROL_TURN", note=f"180 donus ({elapsed:.1f}s)")

        if self.state == "CORNER_APPROACH":
            if obs.corner_proximity >= c.corner_trigger_prox or elapsed >= 10.0:
                direction = self._last_corner_dir
                if direction == 0 and self._corner_count < len(c.expected_corner_dirs):
                    direction = c.expected_corner_dirs[self._corner_count]
                if direction == 0:
                    self._enter("SEARCH", now_s)
                    return MissionStepOutput(surge=c.search_surge, state="SEARCH", note="kose yonu belirsiz")
                self._pending_turn_dir = direction
                if c.corner_advance_s > 0.0:
                    self._enter("CORNER_ADVANCE", now_s)
                    return MissionStepOutput(
                        surge=c.corner_advance_surge,
                        sway=self._sway_trim,
                        state="CORNER_ADVANCE",
                        note=f"kose merkezine yerlesiliyor ({direction:+d})",
                    )
                self._yaw_ema = 0.0
                self._sway_ema = 0.0
                self._sway_trim = 0.0
                self._last_seen_lat = 0.0
                self._prev_t = None
                self._enter("CORNER_TURN", now_s)
                return MissionStepOutput(
                    turn_delta_deg=c.corner_turn_deg * direction,
                    state="CORNER_TURN",
                    note=f"kose donusu {c.corner_turn_deg * direction:+.0f}°",
                )
            if seen:
                return self._track_cmd(obs, now_s, c.approach_surge, "CORNER_APPROACH")
            return MissionStepOutput(
                surge=c.approach_surge, sway=self._sway_trim, state="CORNER_APPROACH", note="kose yaklasma"
            )

        if self.state == "SEARCH":
            if seen:
                self._empty_turns = 0
                self._post_corner_search = False
                self._enter("TRACK", now_s)
                return self._track_cmd(obs, now_s, c.cruise_surge, "TRACK")
            if elapsed >= c.search_timeout_s:
                if is_track and self._corner_count >= c.expected_corners:
                    self._enter("FINISHED", now_s)
                    return MissionStepOutput(
                        target_depth_m=0.0,
                        stop_motion=True,
                        state="FINISHED",
                        note="parkur tamamlandi — yuzeye cikis",
                    )
                self._empty_turns += 1
                if self._empty_turns >= c.max_empty_turns:
                    self._enter("STOPPED", now_s)
                    return MissionStepOutput(stop_motion=True, state="STOPPED", note="serit bulunamadi")
                if not is_track:
                    self._enter("PATROL_TURN", now_s)
                    return MissionStepOutput(turn_delta_deg=180.0, state="PATROL_TURN", note="devriye 180°")
                self._enter("SEARCH", now_s)
            # Köşe dönüşü veya ani kopma sonrası ileri-öncelikli simetrik S-tarama yap (duvara kaçmaz!)
            if self._post_corner_search:
                pref = self._search_pref if abs(self._search_pref) > 0.5 else (1.0 if self._pending_turn_dir >= 0 else -1.0)
                if elapsed < 2.2:
                    sway_s, surge_s = pref * 0.30, 0.34
                elif elapsed < 6.4:
                    sway_s, surge_s = -pref * 0.42, 0.26
                elif elapsed < 10.6:
                    sway_s, surge_s = pref * 0.44, 0.24
                else:
                    sway_s, surge_s = -pref * 0.44, 0.22
                return MissionStepOutput(
                    surge=surge_s, sway=sway_s, state="SEARCH", note="donus sonrasi yanal serit taramasi"
                )
            return MissionStepOutput(surge=c.search_surge, state="SEARCH", note="serit araniyor")

        if self.state == "LOST":
            if seen:
                self._enter("TRACK", now_s)
                return self._track_cmd(obs, now_s, c.cruise_surge, "TRACK")
            if elapsed >= c.lost_timeout_s:
                if is_track:
                    # Şerit koptuysa (özellikle dönüş sonrası veya akıntıda) kör düz gitme, yanal taramayla yakala!
                    if not self._straight_ok or abs(self._last_seen_lat) > 0.25:
                        self._post_corner_search = True
                        if abs(self._last_seen_lat) > 0.12:
                            self._search_pref = -1.0 if self._last_seen_lat > 0.0 else 1.0
                        else:
                            self._search_pref = 1.0 if self._pending_turn_dir >= 0 else -1.0
                    self._enter("SEARCH", now_s)
                    return MissionStepOutput(surge=c.search_surge, state="SEARCH", note="kayip -> arama")
                self._enter("PATROL_TURN", now_s)
                return MissionStepOutput(turn_delta_deg=180.0, state="PATROL_TURN", note="uc -> 180°")
            # Şeridin çıktığı tarafa doğru nazikçe geri çek -> kenardan kopan şeridi anında kurtarır!
            nudge_sway = (
                _clamp(-self._last_seen_lat * 0.50 + self._sway_trim, 0.48)
                if abs(self._last_seen_lat) > 0.15
                else self._sway_trim
            )
            return MissionStepOutput(surge=c.search_surge, sway=nudge_sway, state="LOST", note="serit kayip")

        # TRACK
        corners_left = self._corner_count < c.expected_corners
        if is_track and corners_left and self._held("corner", corner_sig, now_s, c.corner_confirm_s):
            self._enter("CORNER_APPROACH", now_s)
            return self._track_cmd(obs, now_s, c.approach_surge, "CORNER_APPROACH")
        if not seen:
            self._enter("LOST", now_s)
            return MissionStepOutput(surge=c.search_surge, state="LOST", note="serit koptu")
        return self._track_cmd(obs, now_s, c.cruise_surge, "TRACK")
