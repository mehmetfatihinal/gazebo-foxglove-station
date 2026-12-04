"""TEKNOFEST açık su şamandıra + kare hedef görev durum makinesi.

Kaynak: ~/ping360/gorev_makinesi.py
Akış: DAL -> SEYIR_1 -> YAKALA -> ORBIT -> SEYIR_2 -> KARE_TESPIT -> MERKEZLE -> CIK -> BITTI
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Protocol

from mergen_navigation.dead_reckoning import (
    KonumKestirici,
    aci_farki,
    konum_geri_hesapla,
)
from mergen_sensors.ping360_core import (
    Hedef,
    OrbitDenetleyici,
    en_yakin_hedef,
    kumele,
    merkez_halati,
)


def _clamp(x: float, lim: float = 1.0) -> float:
    return max(-lim, min(lim, x))


class OpenWaterVehicle(Protocol):
    def pusula_derece(self) -> float: ...
    def derinlik_m(self) -> float: ...
    def sur(self, ileri: float, donus_cw: float) -> None: ...
    def derinlik_ayarla(self, m: float) -> None: ...
    def motor_kes(self) -> None: ...


class Durum(Enum):
    DAL = auto()
    SEYIR_1 = auto()
    YAKALA = auto()
    ORBIT = auto()
    SEYIR_2 = auto()
    KARE_TESPIT = auto()
    MERKEZLE = auto()
    CIK = auto()
    BITTI = auto()


ZAMAN_ASIMI = {
    Durum.DAL: 30.0,
    Durum.SEYIR_1: 120.0,
    Durum.YAKALA: 45.0,
    Durum.ORBIT: 110.0,
    Durum.SEYIR_2: 120.0,
    Durum.KARE_TESPIT: 60.0,
    Durum.MERKEZLE: 60.0,
    Durum.CIK: 40.0,
    Durum.BITTI: math.inf,
}

GERI_DUSUS = {
    Durum.DAL: Durum.SEYIR_1,
    Durum.SEYIR_1: Durum.YAKALA,
    Durum.YAKALA: Durum.SEYIR_2,
    Durum.ORBIT: Durum.SEYIR_2,
    Durum.SEYIR_2: Durum.KARE_TESPIT,
    Durum.KARE_TESPIT: Durum.MERKEZLE,
    Durum.MERKEZLE: Durum.CIK,
    Durum.CIK: Durum.BITTI,
}


@dataclass
class GorevPlani:
    baslangic: tuple[float, float]
    donme: tuple[float, float]
    bitis: tuple[float, float]
    pusula_sapmasi: float = 6.0
    seyir_derinlik_m: float = 1.2
    tam_gaz_hiz_ms: float = 1.0
    orbit_yaricap_m: float = 3.0
    yakala_menzil_m: float = 10.0
    kare_menzil_m: float = 12.0
    durma_mesafe_m: float = 1.2
    toplam_sure_s: float = 300.0
    cikis_rezervi_s: float = 20.0


class OpenWaterMissionFSM:
    def __init__(
        self,
        arac: OpenWaterVehicle,
        tarayici: Callable[[float, float], list[Hedef]],
        plan: GorevPlani,
        log=print,
    ):
        self.arac = arac
        self.tarayici = tarayici
        self.plan = plan
        self.log = log
        self.kestirici = KonumKestirici(*plan.baslangic, plan.pusula_sapmasi)
        self.orbit = OrbitDenetleyici(yaricap_m=plan.orbit_yaricap_m)
        self.durum = Durum.DAL
        self.t_toplam = 0.0
        self.t_durum = 0.0
        self._sifirla()

    def _sifirla(self) -> None:
        self.ardisik = 0
        self.kayip = 0.0
        self.donulen = 0.0
        self.onceki_yon: float | None = None

    def _gec(self, yeni: Durum, neden: str = "") -> None:
        ek = f" ({neden})" if neden else ""
        self.log(f"[{self.t_toplam:5.1f}s] {self.durum.name} -> {yeni.name}{ek}")
        self.durum = yeni
        self.t_durum = 0.0
        self._sifirla()

    def adim(self, dt: float) -> None:
        if self.durum == Durum.BITTI:
            return
        self.t_toplam += dt
        self.t_durum += dt
        if (
            self.t_toplam >= self.plan.toplam_sure_s - self.plan.cikis_rezervi_s
            and self.durum not in (Durum.CIK, Durum.BITTI)
        ):
            self._gec(Durum.CIK, "toplam sure doldu")
        elif self.t_durum >= ZAMAN_ASIMI[self.durum]:
            self._gec(GERI_DUSUS[self.durum], "zaman asimi")
        getattr(self, "_" + self.durum.name.lower())(dt)

    def _dal(self, dt: float) -> None:
        self.arac.derinlik_ayarla(self.plan.seyir_derinlik_m)
        self.arac.sur(0.0, 0.0)
        if abs(self.arac.derinlik_m() - self.plan.seyir_derinlik_m) < 0.3:
            self._gec(Durum.SEYIR_1)

    def _seyir(self, hedef_konum, gaz: float, dt: float) -> float:
        pusula = self.arac.pusula_derece()
        mesafe, kerteriz = self.kestirici.hedefe(*hedef_konum)
        hata = aci_farki(kerteriz, self.kestirici.gercek_yon(pusula))
        ileri = gaz if abs(hata) < 45.0 else 0.3
        self.arac.sur(ileri, _clamp(hata * 0.03))
        self.kestirici.guncelle(pusula, self.plan.tam_gaz_hiz_ms * ileri, dt)
        return mesafe

    def _seyir_1(self, dt: float) -> None:
        if self._seyir(self.plan.donme, 0.8, dt) < self.plan.yakala_menzil_m:
            self._gec(Durum.YAKALA)

    def _yakala(self, dt: float) -> None:
        pusula = self.arac.pusula_derece()
        h = en_yakin_hedef(self.tarayici(0.0, 90.0))
        if h:
            self.ardisik += 1
            if self.ardisik >= 2 and h.mesafe_m <= self.plan.orbit_yaricap_m * 1.5:
                self._gec(Durum.ORBIT)
                return
            ileri = 0.4
            self.arac.sur(ileri, _clamp(h.aci_derece * 0.03))
        else:
            self.ardisik = 0
            ileri = 0.3
            _, kerteriz = self.kestirici.hedefe(*self.plan.donme)
            hata = aci_farki(kerteriz, self.kestirici.gercek_yon(pusula))
            self.arac.sur(ileri, _clamp(hata * 0.03))
        self.kestirici.guncelle(pusula, self.plan.tam_gaz_hiz_ms * ileri, dt)

    def _orbit(self, dt: float) -> None:
        pusula = self.arac.pusula_derece()
        yon = self.kestirici.gercek_yon(pusula)
        h = en_yakin_hedef(self.tarayici(90.0, 120.0))
        if h:
            self.kayip = 0.0
            donus, ileri = self.orbit.guncelle(h)
            self.arac.sur(ileri, donus)
            kerteriz = (yon + h.aci_derece) % 360.0
            self.kestirici.sabitle(
                *konum_geri_hesapla(*self.plan.donme, kerteriz, h.mesafe_m)
            )
            if self.onceki_yon is not None:
                self.donulen += aci_farki(yon, self.onceki_yon)
            self.onceki_yon = yon
            if abs(self.donulen) >= 360.0:
                self._gec(Durum.SEYIR_2, "tam tur pusuladan sayildi")
        else:
            self.kayip += dt
            self.arac.sur(0.15, -0.6)
            self.kestirici.guncelle(pusula, self.plan.tam_gaz_hiz_ms * 0.15, dt)
            self.onceki_yon = yon
            if self.kayip > 6.0:
                self._gec(Durum.SEYIR_2, "hedef kaybedildi")

    def _seyir_2(self, dt: float) -> None:
        if self._seyir(self.plan.bitis, 0.8, dt) < self.plan.kare_menzil_m:
            self._gec(Durum.KARE_TESPIT)

    def _kare_tespit(self, dt: float) -> None:
        hedefler = kumele(self.tarayici(0.0, 180.0))
        if len(hedefler) >= 3:
            self._gec(Durum.MERKEZLE, f"{len(hedefler)} halat goruldu")
            return
        self._seyir(self.plan.bitis, 0.35, dt)

    def _merkezle(self, dt: float) -> None:
        pusula = self.arac.pusula_derece()
        hedefler = kumele(self.tarayici(0.0, 140.0))
        ileri = 0.0
        if hedefler:
            self.kayip = 0.0
            h = (
                merkez_halati(hedefler)
                if len(hedefler) >= 3
                else min(hedefler, key=lambda x: abs(x.aci_derece))
            )
            if h.mesafe_m <= self.plan.durma_mesafe_m:
                self._gec(Durum.CIK, "merkez halatina varildi")
                return
            ileri = 0.35
            self.arac.sur(ileri, _clamp(h.aci_derece * 0.04))
        else:
            self.kayip += dt
            ileri = 0.2
            self.arac.sur(ileri, 0.0)
            if self.kayip > 4.0:
                self._gec(Durum.CIK, "halatlar kor bolgede")
                return
        self.kestirici.guncelle(pusula, self.plan.tam_gaz_hiz_ms * ileri, dt)

    def _cik(self, dt: float) -> None:
        self.arac.motor_kes()
        if self.arac.derinlik_m() < 0.3:
            self._gec(Durum.BITTI, "yuzeye cikildi")
