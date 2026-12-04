"""Ping360 sonar yardımcıları, hedef çıkarımı, kümeleme ve OrbitDenetleyici.

Kaynak: ~/ping360/ping360_gorev.py ve ~/ping360/gorev_makinesi.py
ROS 2'den bağımsız saf Python çekirdeğidir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SES_HIZI = 1500.0
OFSET_GRAD = 0


def derece2grad(derece: float) -> int:
    return int(round(derece / 0.9)) % 400


def grad2derece(grad: int) -> float:
    return (grad % 400) * 0.9


@dataclass
class Hedef:
    aci_derece: float   # araca göre, 0=burun, +sancak (-180..180)
    mesafe_m: float
    siddet: int         # 0..255


def sonar_ayarla(p, menzil_m: float, ornek_sayisi: int = 600) -> float:
    """Menzile göre Ping360'ı yapılandır."""
    sample_period = int((2.0 * menzil_m) / (ornek_sayisi * SES_HIZI * 25e-9))
    p.set_transmit_frequency(750)
    p.set_sample_period(sample_period)
    p.set_number_of_samples(ornek_sayisi)
    p.set_gain_setting(1)
    p.set_transmit_duration(16)
    return menzil_m


def sektor_tara(
    p,
    merkez_derece: float,
    genislik_derece: float,
    adim: int = 2,
    ofset_grad: int = OFSET_GRAD,
):
    merkez = (derece2grad(merkez_derece) + ofset_grad) % 400
    yarim = derece2grad(genislik_derece) // 2
    sonuc = []
    for g in range(merkez - yarim, merkez + yarim + 1, adim):
        cevap = p.transmitAngle(g % 400)
        if cevap is not None:
            sonuc.append((g % 400, bytearray(cevap.data)))
    return sonuc


def hedef_bul(
    tarama,
    menzil_m: float,
    esik: int = 120,
    min_mesafe_m: float = 1.0,
    ofset_grad: int = OFSET_GRAD,
) -> list[Hedef]:
    hedefler: list[Hedef] = []
    for grad, yog in tarama:
        n = len(yog)
        if n == 0:
            continue
        bas = int(min_mesafe_m / menzil_m * n)
        for i in range(bas, n):
            if yog[i] >= esik:
                if (i == bas or yog[i] >= yog[i - 1]) and (
                    i == n - 1 or yog[i] >= yog[i + 1]
                ):
                    hedefler.append(
                        Hedef(
                            aci_derece=((grad2derece(grad - ofset_grad) + 180) % 360) - 180,
                            mesafe_m=i / n * menzil_m,
                            siddet=int(yog[i]),
                        )
                    )
    return hedefler


def kumele(
    hedefler: list[Hedef], aci_tol: float = 8.0, mesafe_tol: float = 1.0
) -> list[Hedef]:
    """Aynı halatın komşu ışınlardaki tekrarlarını tekille."""
    kumeler: list[list[Hedef]] = []
    for h in sorted(hedefler, key=lambda x: x.aci_derece):
        for k in kumeler:
            if (
                abs(h.aci_derece - k[-1].aci_derece) <= aci_tol
                and abs(h.mesafe_m - k[-1].mesafe_m) <= mesafe_tol
            ):
                k.append(h)
                break
        else:
            kumeler.append([h])
    return [max(k, key=lambda x: x.siddet) for k in kumeler]


def en_yakin_hedef(hedefler: list[Hedef]) -> Hedef | None:
    return min(hedefler, key=lambda h: h.mesafe_m) if hedefler else None


def merkez_halati(hedefler: list[Hedef]) -> Hedef:
    """Kare deseninde ağırlık merkezine en yakın halatı seç (= merkez şamandırası)."""
    pts = [
        (
            h.mesafe_m * math.sin(math.radians(h.aci_derece)),
            h.mesafe_m * math.cos(math.radians(h.aci_derece)),
            h,
        )
        for h in hedefler
    ]
    ox = sum(p[0] for p in pts) / len(pts)
    oy = sum(p[1] for p in pts) / len(pts)
    return min(pts, key=lambda p: (p[0] - ox) ** 2 + (p[1] - oy) ** 2)[2]


def kare_merkezi_bul(
    hedefler: list[Hedef],
    beklenen_aci_deg: float,
    beklenen_mesafe_m: float,
    arama_yaricap_m: float = 5.5,
) -> tuple[float, float, int] | None:
    """4 köşe şamandıralı (ortada şamandıra olmayan) karenin geometrik merkezini bulur.

    DVL'siz ölü hesapla beklenen hedef konumu `(beklenen_aci_deg, beklenen_mesafe_m)`
    etrafındaki `arama_yaricap_m` çemberinde en az 3 halat yakalanırsa:
      - 4 halat varsa: doğrudan ortalama (ox, oy)
      - 3 halat varsa: birbirine en uzak iki köşenin (köşegenin) orta noktası = tam kare merkezi!
    Döndürür: (merkeze_mesafe_m, merkeze_goreli_aci_deg, bulunan_halat_sayisi) veya None.
    """
    ex = beklenen_mesafe_m * math.sin(math.radians(beklenen_aci_deg))
    ey = beklenen_mesafe_m * math.cos(math.radians(beklenen_aci_deg))

    adaylar: list[tuple[float, float]] = []
    for h in hedefler:
        hx = h.mesafe_m * math.sin(math.radians(h.aci_derece))
        hy = h.mesafe_m * math.cos(math.radians(h.aci_derece))
        if math.hypot(hx - ex, hy - ey) <= arama_yaricap_m:
            adaylar.append((hx, hy))

    if len(adaylar) < 3:
        return None

    # En yakın 4 halatı seç (komşu kare halatları karışmasın)
    adaylar.sort(key=lambda p: math.hypot(p[0] - ex, p[1] - ey))
    secilen = adaylar[:4]
    if len(secilen) == 4:
        cx = sum(p[0] for p in secilen) / 4.0
        cy = sum(p[1] for p in secilen) / 4.0
    else:
        # 3 köşesi görünen karenin en uzak 2 köşesi köşegendir -> orta noktası tam kare merkezidir
        best_pair = (secilen[0], secilen[1])
        best_d2 = -1.0
        for i in range(len(secilen)):
            for j in range(i + 1, len(secilen)):
                d2 = (secilen[i][0] - secilen[j][0]) ** 2 + (secilen[i][1] - secilen[j][1]) ** 2
                if d2 > best_d2:
                    best_d2 = d2
                    best_pair = (secilen[i], secilen[j])
        cx = 0.5 * (best_pair[0][0] + best_pair[1][0])
        cy = 0.5 * (best_pair[0][1] + best_pair[1][1])

    dist = math.hypot(cx, cy)
    rel_deg = math.degrees(math.atan2(cx, cy))
    return dist, rel_deg, len(secilen)


class OrbitDenetleyici:
    """Şamandıra etrafında sabit yarıçaplı dönüş denetleyicisi."""

    def __init__(
        self, yaricap_m: float = 3.0, k_mesafe: float = 0.4, k_aci: float = 0.02
    ):
        self.yaricap = yaricap_m
        self.k_mesafe = k_mesafe
        self.k_aci = k_aci

    def guncelle(self, hedef: Hedef) -> tuple[float, float]:
        """(donus_cw [-1..1], ileri_hiz [0..1]) döndürür."""
        mesafe_hata = hedef.mesafe_m - self.yaricap
        aci_hata = hedef.aci_derece - 90.0
        donus = self.k_mesafe * mesafe_hata + self.k_aci * aci_hata
        return max(-1.0, min(1.0, donus)), 0.5


def simulate_sonar_targets(
    vehicle_x: float,
    vehicle_y: float,
    vehicle_yaw_deg: float,
    buoys_xy: list[tuple[float, float]],
    max_range_m: float = 20.0,
    center_deg: float = 0.0,
    width_deg: float = 180.0,
) -> list[Hedef]:
    """Donanımsız testler için idealize Ping360 hedef üreticisi (ENU: x=doğu, y=kuzey)."""
    out: list[Hedef] = []
    for bx, by in buoys_xy:
        dx, dy = bx - vehicle_x, by - vehicle_y
        dist = math.hypot(dx, dy)
        if not (0.5 <= dist <= max_range_m):
            continue
        bearing = math.degrees(math.atan2(dx, dy)) % 360.0
        rel = ((bearing - vehicle_yaw_deg + 180.0) % 360.0) - 180.0
        diff = ((rel - center_deg + 180.0) % 360.0) - 180.0
        if abs(diff) <= width_deg / 2.0:
            out.append(Hedef(aci_derece=rel, mesafe_m=dist, siddet=210))
    return out
