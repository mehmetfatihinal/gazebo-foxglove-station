"""Enlem/boylam navigasyon (haversine) ve su altı ölü hesap (dead reckoning).

Kaynak: ~/ping360/navigasyon.py
"""

from __future__ import annotations

import math

DUNYA_YARICAPI = 6_371_000.0  # metre


def haversine_mesafe(
    enlem1: float, boylam1: float, enlem2: float, boylam2: float
) -> float:
    f1, f2 = math.radians(enlem1), math.radians(enlem2)
    df = math.radians(enlem2 - enlem1)
    db = math.radians(boylam2 - boylam1)
    a = (
        math.sin(df / 2) ** 2
        + math.cos(f1) * math.cos(f2) * math.sin(db / 2) ** 2
    )
    return 2 * DUNYA_YARICAPI * math.asin(math.sqrt(a))


def kerteriz_derece(
    enlem1: float, boylam1: float, enlem2: float, boylam2: float
) -> float:
    f1, f2 = math.radians(enlem1), math.radians(enlem2)
    db = math.radians(boylam2 - boylam1)
    y = math.sin(db) * math.cos(f2)
    x = math.cos(f1) * math.sin(f2) - math.sin(f1) * math.cos(f2) * math.cos(db)
    return math.degrees(math.atan2(y, x)) % 360.0


def aci_farki(hedef_derece: float, mevcut_derece: float) -> float:
    """En kısa dönüş açısı (-180..180). Pozitif = sancağa (sağa) dön."""
    return ((hedef_derece - mevcut_derece + 180.0) % 360.0) - 180.0


def konum_kaydir(
    enlem: float, boylam: float, dogu_m: float, kuzey_m: float
) -> tuple[float, float]:
    yeni_enlem = enlem + math.degrees(kuzey_m / DUNYA_YARICAPI)
    yeni_boylam = boylam + math.degrees(
        dogu_m / (DUNYA_YARICAPI * math.cos(math.radians(enlem)))
    )
    return yeni_enlem, yeni_boylam


def yerel_xy(
    ref_enlem: float, ref_boylam: float, enlem: float, boylam: float
) -> tuple[float, float]:
    dogu = (
        math.radians(boylam - ref_boylam)
        * DUNYA_YARICAPI
        * math.cos(math.radians(ref_enlem))
    )
    kuzey = math.radians(enlem - ref_enlem) * DUNYA_YARICAPI
    return dogu, kuzey


def konum_geri_hesapla(
    hedef_enlem: float, hedef_boylam: float, kerteriz: float, mesafe_m: float
) -> tuple[float, float]:
    return konum_kaydir(
        hedef_enlem,
        hedef_boylam,
        -mesafe_m * math.sin(math.radians(kerteriz)),
        -mesafe_m * math.cos(math.radians(kerteriz)),
    )


class KonumKestirici:
    """Ölü hesap (dead reckoning) konum kestiricisi."""

    def __init__(self, enlem: float, boylam: float, sapma_derece: float = 0.0):
        self.ref_enlem = enlem
        self.ref_boylam = boylam
        self.enlem = enlem
        self.boylam = boylam
        self.sapma = sapma_derece

    def gercek_yon(self, pusula_derece: float) -> float:
        return (pusula_derece + self.sapma) % 360.0

    def guncelle(
        self,
        pusula_derece: float,
        ileri_hiz_ms: float,
        dt_s: float,
        saga_hiz_ms: float = 0.0,
    ) -> None:
        yon = math.radians(self.gercek_yon(pusula_derece))
        dx_dogu = (ileri_hiz_ms * math.sin(yon) + saga_hiz_ms * math.cos(yon)) * dt_s
        dy_kuzey = (ileri_hiz_ms * math.cos(yon) - saga_hiz_ms * math.sin(yon)) * dt_s
        self.enlem, self.boylam = konum_kaydir(self.enlem, self.boylam, dx_dogu, dy_kuzey)

    def sabitle(self, enlem: float, boylam: float) -> None:
        self.enlem, self.boylam = enlem, boylam

    def yerel_konum(self) -> tuple[float, float]:
        return yerel_xy(self.ref_enlem, self.ref_boylam, self.enlem, self.boylam)

    def hedefe(self, enlem: float, boylam: float) -> tuple[float, float]:
        return (
            haversine_mesafe(self.enlem, self.boylam, enlem, boylam),
            kerteriz_derece(self.enlem, self.boylam, enlem, boylam),
        )
