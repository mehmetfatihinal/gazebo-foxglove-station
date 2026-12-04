"""Saf Python (rclpy gerektirmez): TEKNOFEST Yıldızlar Görev 2.1 görüntü işleme çekirdeği.

Üç gerçek bilgisayarlı görü modülü:
  1. `GateDetector`: Ön kameradan deniz tabanına oturan koyu lacivert-petrol kapalı
     pinger geçidinin merkezini (dx, dy) ve görünür genişliğini hesaplar.
  2. `PrismFaceClassifier`: Ön kameradan eşkenar üçgen prizmanın görünür renkli yüzünü
     (mavi / kirmizi / yesil) bulur, içindeki beyaz harfi çıkarır ve şablon korelasyonu +
     topolojik delik/açıklık analiziyle gerçek pikselden A, B veya C olarak sınıflandırır.
  3. `PrismUnfoldingSolver`: 360° tur boyunca farklı pusula açılarından okunan 3 yüzü oylayarak
     kesinleştirir, saat yönü sırasına dizer ve Şartname Sayfa 17'deki 2B üçgen açılım
     diyagramını (BGR görüntü) canlı olarak çizer!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class GateDetection:
    detected: bool = False
    dx: float = 0.0          # -1 (sol) .. +1 (sağ)
    dy: float = 0.0          # -1 (üst) .. +1 (alt)
    width_norm: float = 0.0  # kapı çerçeve genişliği / görüntü genişliği
    height_norm: float = 0.0
    area_ratio: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class PrismFaceDetection:
    detected: bool = False
    color: str = ""          # "mavi" | "kirmizi" | "yesil"
    letter: str = ""         # "A" | "B" | "C" | ""
    letter_conf: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    area_ratio: float = 0.0
    width_norm: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    letter_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class HoopDetection:
    detected: bool = False
    dx: float = 0.0          # -1 (sol) .. +1 (sağ)
    dy: float = 0.0          # -1 (üst) .. +1 (alt)
    width_norm: float = 0.0
    height_norm: float = 0.0
    area_ratio: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    center_px: tuple[int, int] = (0, 0)
    radius_px: int = 0


@dataclass
class GateColorConfig:
    """Pingerli geçit koyu lacivert-petrol renk/doluluk eşikleri (buyuk_rov.yaml'dan ayarlanabilir)."""
    v_min: int = 6
    v_max: int = 132
    r_max: float = 55.0
    b_minus_r_min: float = 10.0
    fill_ratio_max: float = 0.65


@dataclass
class HoopColorConfig:
    """Yeşil dairesel geçiş halkası HSV/BGR eşikleri (buyuk_rov.yaml'dan ayarlanabilir)."""
    h_min: int = 42
    h_max: int = 86
    s_min: int = 95
    v_min: int = 65
    g_minus_r_min: float = 45.0
    g_minus_b_min: float = 25.0
    fill_ratio_max: float = 0.62


@dataclass
class PrismColorConfig:
    """Üçgen prizma (mavi/kırmızı/yeşil yüz + beyaz harf) eşikleri (buyuk_rov.yaml'dan ayarlanabilir)."""
    red_h_lo: int = 6
    red_h_hi: int = 168
    red_s_min: int = 110
    red_v_min: int = 70
    red_margin: float = 75.0
    green_h_min: int = 42
    green_h_max: int = 86
    green_s_min: int = 95
    green_v_min: int = 65
    green_r_margin: float = 45.0
    green_b_margin: float = 25.0
    blue_h_min: int = 105
    blue_h_max: int = 130
    blue_s_min: int = 130
    blue_v_min: int = 140
    blue_r_margin: float = 95.0
    blue_g_margin: float = 55.0
    white_s_max: int = 85
    white_v_min: int = 155


class HoopDetector:
    """TEKNOFEST Görev 2.2 (Seçmeli 2): Ön kameradan yeşil dairesel geçiş halkası tespiti.

    Gerçek deniz şartları (bulanıklık + 25+ yeşil deniz yosunu öbeği) için:
      - Her bağlı bileşen ayrı ayrı içi boş halka topolojisiyle doğrulanır (yosun kümelerinin
        birleştirilip sahte halka kutusu oluşturması engellenir).
      - Merkez çekirdekte düşük doluluk + 4 kadranda yay varlığı + 4 kenar şeridinde halka
        doğrulaması yapılır; yalnızca çok yakında (üst/alt kadraj dışı) iki yüksek parlak yay
        eşleştirmesine düşülür.
    """

    def __init__(self, cfg: HoopColorConfig | None = None):
        self.cfg = cfg or HoopColorConfig()

    @staticmethod
    def _is_hollow_ring(comp_u8: np.ndarray, bw: int, bh: int, area: int, fill_max: float) -> tuple[bool, bool]:
        """Tek bağlı bileşenin içi boş dairesel/eliptik halka olup olmadığını doğrular."""
        aspect = bw / max(1.0, float(bh))
        fill_ratio = area / max(1.0, float(bw * bh))
        if fill_ratio > fill_max or aspect < 0.45 or aspect > 2.15:
            return False, False

        # 1) Merkez çekirdek (%36x%36) neredeyse tamamen boş olmalı (dolu daire / yosun öbeği elenir)
        ix1, ix2 = int(bw * 0.32), max(int(bw * 0.32) + 1, int(bw * 0.68))
        iy1, iy2 = int(bh * 0.32), max(int(bh * 0.32) + 1, int(bh * 0.68))
        inner_fill = float(np.count_nonzero(comp_u8[iy1:iy2, ix1:ix2])) / max(1.0, float((ix2 - ix1) * (iy2 - iy1)))
        if inner_fill > 0.16:
            return False, False

        # 2) Dört kadranda da halka yayı bulunmalı (V-biçimli yosun yaprakları reddedilir)
        mx, my = bw // 2, bh // 2
        q_counts = (
            np.count_nonzero(comp_u8[:my, :mx]),
            np.count_nonzero(comp_u8[:my, mx:]),
            np.count_nonzero(comp_u8[my:, :mx]),
            np.count_nonzero(comp_u8[my:, mx:]),
        )
        if min(q_counts) < max(8, int(0.08 * area)):
            return False, False

        # 3) Üst, alt, sol ve sağ kenar orta şeritlerinde halka sürekliliği (en az 3 kenar + üst yay şart!)
        strip_y = max(3, int(bh * 0.24))
        strip_x = max(3, int(bw * 0.24))
        mid_x1, mid_x2 = int(bw * 0.22), max(int(bw * 0.22) + 1, int(bw * 0.78))
        mid_y1, mid_y2 = int(bh * 0.22), max(int(bh * 0.22) + 1, int(bh * 0.78))
        top_ok = np.count_nonzero(comp_u8[:strip_y, mid_x1:mid_x2]) >= max(4, int(bw * 0.12))
        bot_ok = np.count_nonzero(comp_u8[bh - strip_y :, mid_x1:mid_x2]) >= max(4, int(bw * 0.12))
        left_ok = np.count_nonzero(comp_u8[mid_y1:mid_y2, :strip_x]) >= max(4, int(bh * 0.12))
        right_ok = np.count_nonzero(comp_u8[mid_y1:mid_y2, bw - strip_x :]) >= max(4, int(bh * 0.12))
        sides_ok = int(top_ok) + int(bot_ok) + int(left_ok) + int(right_ok)

        # Kapalı iç delik topolojisi (RETR_CCOMP iç kontur) -> gerçek halkanın en güçlü imzası
        has_hole = False
        cnts, hier = cv2.findContours(comp_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            for idx, hinfo in enumerate(hier[0]):
                if hinfo[3] != -1 and cv2.contourArea(cnts[idx]) >= 0.14 * (bw * bh):
                    has_hole = True
                    break

        if not (has_hole or (sides_ok >= 4) or (sides_ok >= 3 and top_ok and left_ok and right_ok)):
            return False, False
        return True, has_hole

    def _detect_from_mask(self, mask: np.ndarray, g: np.ndarray, h: int, w: int) -> HoopDetection:
        c = self.cfg
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return HoopDetection()

        # 1. Aşama: Tek bağlı içi boş dairesel halka bileşenlerini değerlendir (yosunları eler!)
        best_ring = None
        tall_arcs: list[tuple[int, int, int, int, int, float]] = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 90:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area / float(w * h) > 0.35:
                continue

            comp_roi = (labels[y0 : y0 + bh, x0 : x0 + bw] == i)
            mean_g = float(g[y0 : y0 + bh, x0 : x0 + bw][comp_roi].mean())

            if bw >= 24 and bh >= 24:
                comp_u8 = comp_roi.astype(np.uint8) * 255
                ok, has_hole = self._is_hollow_ring(comp_u8, bw, bh, area, c.fill_ratio_max)
                if ok:
                    # Canlı yeşil (parlak) + kapalı iç delikli halkaya güçlü öncelik
                    score = area * (mean_g / 255.0) * (1.35 if has_hole else 0.90)
                    if best_ring is None or score > best_ring[0]:
                        best_ring = (score, x0, y0, x0 + bw, y0 + bh)

            # Çok yaklaşınca (üst/alt kadraj dışı) sol/sağ büyük yeşil yay adayları
            if bh >= int(h * 0.36) and mean_g >= 142.0 and area >= 120:
                tall_arcs.append((x0, y0, x0 + bw, y0 + bh, area, mean_g))

        if best_ring is not None:
            _, x1, y1, x2, y2 = best_ring
        else:
            # 2. Aşama: Yalnızca çok yakında üst/alt kesildiğinde sol+sağ parlak yeşil yay çifti
            best_pair = None
            for idx1 in range(len(tall_arcs)):
                ax1, ay1, ax2, ay2, aa1, ag1 = tall_arcs[idx1]
                for idx2 in range(idx1 + 1, len(tall_arcs)):
                    bx1, by1, bx2, by2, ba2, bg2 = tall_arcs[idx2]
                    lx1, ly1, lx2, ly2 = (ax1, ay1, ax2, ay2) if ax1 < bx1 else (bx1, by1, bx2, by2)
                    rx1, ry1, rx2, ry2 = (bx1, by1, bx2, by2) if ax1 < bx1 else (ax1, ay1, ax2, ay2)
                    span_w = rx2 - lx1
                    if span_w < int(w * 0.42) or lx2 >= rx1:
                        continue
                    lcy, rcy = 0.5 * (ly1 + ly2), 0.5 * (ry1 + ry2)
                    if abs(lcy - rcy) > h * 0.22:
                        continue
                    ux1, uy1, ux2, uy2 = lx1, min(ly1, ry1), rx2, max(ly2, ry2)
                    ubw, ubh = ux2 - ux1, uy2 - uy1
                    aspect = ubw / max(1.0, float(ubh))
                    if aspect < 0.55 or aspect > 2.2:
                        continue
                    # İki yay arasındaki orta boşluk temiz olmalı
                    ix1, ix2 = int(ux1 + ubw * 0.32), max(int(ux1 + ubw * 0.32) + 1, int(ux1 + ubw * 0.68))
                    iy1, iy2 = int(uy1 + ubh * 0.30), max(int(uy1 + ubh * 0.30) + 1, int(uy1 + ubh * 0.70))
                    if np.count_nonzero(mask[iy1:iy2, ix1:ix2]) / max(1.0, float((ix2 - ix1) * (iy2 - iy1))) > 0.14:
                        continue
                    pscore = (aa1 + ba2) * (0.5 * (ag1 + bg2) / 255.0)
                    if best_pair is None or pscore > best_pair[0]:
                        best_pair = (pscore, ux1, uy1, ux2, uy2)
            if best_pair is None:
                return HoopDetection()
            _, x1, y1, x2, y2 = best_pair

        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        rad = int(0.25 * (bw + bh))
        return HoopDetection(
            detected=True,
            dx=float((cx - w * 0.5) / (w * 0.5)),
            dy=float((cy - h * 0.5) / (h * 0.5)),
            width_norm=float(bw / w),
            height_norm=float(bh / h),
            area_ratio=float((bw * bh) / (w * h)),
            bbox=(x1, y1, x2, y2),
            center_px=(int(cx), int(cy)),
            radius_px=rad,
        )

    def process(self, frame: np.ndarray) -> HoopDetection:
        c = self.cfg
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(frame.astype(np.float32))

        # Canlı yeşil halka: turkuaz su, kum taban, koyu lacivert kapı ve siyah direkten kesin ayrılır
        mask = cv2.inRange(hsv, np.array([c.h_min, c.s_min, c.v_min]), np.array([c.h_max, 255, 255]))
        mask[((g - r) < c.g_minus_r_min) | ((g - b) < c.g_minus_b_min)] = 0

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Önce canlı-parlak yeşil katmanda ara -> halka arkasına/altına değen koyu yosunlarla birleşmez!
        mask_vivid = mask.copy()
        mask_vivid[(g < 142.0) | ((g - b) < 52.0)] = 0
        mask_vivid = cv2.morphologyEx(mask_vivid, cv2.MORPH_OPEN, k_open)
        mask_vivid = cv2.morphologyEx(mask_vivid, cv2.MORPH_CLOSE, k_close)
        det = self._detect_from_mask(mask_vivid, g, h, w)
        if det.detected:
            return det

        # Çok uzak/yoğun sisli karelerde tam yeşil maskeye düş
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        return self._detect_from_mask(mask, g, h, w)


def render_gorev22_scoreboard(
    gate_passed: bool,
    hoop_passed: bool,
    hoop_detected: bool,
    status_note: str = "",
) -> np.ndarray:
    """Şartname Sayfa 19-20 biçiminde Görev 2.2 (Seçmeli 2 — 70 Puan) canlı görev durumu paneli."""
    w, h = 640, 480
    img = np.full((h, w, 3), (22, 30, 44), dtype=np.uint8)

    score = (40 if gate_passed else 0) + (30 if hoop_passed else 0)
    done = gate_passed and hoop_passed
    title = f"GOREV 2.2 (SECMELI 2): TAMAMLANDI ({score}/70 PUAN)" if done else f"GOREV 2.2 (SECMELI 2) | PUAN: {score}/70"
    cv2.putText(img, title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (80, 255, 130) if done else (90, 220, 255), 2)
    if status_note:
        cv2.putText(img, status_note[:72], (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 210, 230), 1)

    # 1. Hedef: Koyu lacivert Pingerli Geçit çizimi (sol)
    g_col = (80, 240, 120) if gate_passed else (130, 95, 25)
    cv2.rectangle(img, (65, 145), (215, 345), g_col, 10)
    cv2.rectangle(img, (128, 100), (152, 145), (220, 165, 25), -1)
    cv2.putText(img, "1. PINGER GECIDI", (55, 378), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (230, 240, 250), 2)
    cv2.putText(
        img,
        "TAMAM (+40 Puan)" if gate_passed else "HIZALANIYOR (40 Puan)",
        (55, 404),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (80, 255, 130) if gate_passed else (120, 210, 255),
        1,
    )

    # Geçiş oku (Sayfa 19 gibi yukarı eğimli)
    cv2.arrowedLine(img, (245, 265), (370, 215), (170, 195, 215), 6, tipLength=0.28)

    # 2. Hedef: Siyah direk üzerinde yeşil dairesel halka (sağ)
    cv2.line(img, (485, 255), (485, 350), (35, 35, 40), 9)
    h_col = (80, 255, 120) if hoop_passed else ((60, 225, 85) if hoop_detected else (45, 140, 65))
    cv2.circle(img, (485, 195), 62, h_col, 11)
    cv2.putText(img, "2. YESIL HALKA", (410, 378), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (230, 240, 250), 2)
    h_txt = "TAMAM (+30 Puan)" if hoop_passed else ("TESPIT EDILDI (30 Puan)" if hoop_detected else "BEKLENIYOR (30 Puan)")
    cv2.putText(
        img,
        h_txt,
        (395, 404),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (80, 255, 130) if hoop_passed else (120, 235, 140),
        1,
    )

    cv2.putText(
        img,
        "Not: Secmeli 2 maksimum 70 puan (sure bonusu yok)",
        (20, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (165, 185, 205),
        1,
    )
    return img


class GateDetector:
    """Ön kameradan tabana oturan koyu lacivert-petrol kapalı pinger geçidi tespiti.

    Gerçek deniz şartları (bulanık koyu su + güneş dalgalanması + koyu deniz kayaları) için:
      - Sabit eşik yerine yerel arka plan kontrastı + su medyanına göre bağıl koyuluk kullanır.
      - Her bağlı bileşeni ayrı ayrı içi boş dikdörtgen çerçeve (boş iç açıklık + en az 3 kenar)
        olarak doğrular; kayaları veya bulanık suyu asla geçit sanmaz.
      - Yalnızca kapının hemen ağzında (üst/alt kadraj dışı) iki uzun dikey direk çiftine düşer.
    """

    def __init__(self, cfg: GateColorConfig | None = None):
        self.cfg = cfg or GateColorConfig()

    @staticmethod
    def _is_hollow_frame(
        comp_u8: np.ndarray, bw: int, bh: int, area: int, fill_max: float, frame_h: int
    ) -> tuple[bool, float]:
        """Tek bağlı bileşenin içi boş kapalı/U-şekilli geçit çerçevesi olup olmadığını doğrular."""
        aspect = bw / max(1.0, float(bh))
        fill_ratio = area / max(1.0, float(bw * bh))
        if fill_ratio > fill_max or aspect < 0.38 or aspect > 2.45:
            return False, 1.0

        # 1) İç açıklık (%44x%44 merkez) neredeyse tamamen boş olmalı (dolu kayalar anında elenir!)
        ix1, ix2 = int(bw * 0.28), max(int(bw * 0.28) + 1, int(bw * 0.72))
        iy1, iy2 = int(bh * 0.28), max(int(bh * 0.28) + 1, int(bh * 0.72))
        inner_fill = float(np.count_nonzero(comp_u8[iy1:iy2, ix1:ix2])) / max(1.0, float((ix2 - ix1) * (iy2 - iy1)))
        if inner_fill > 0.16:
            return False, inner_fill

        # 2) Kenar çubukları kontrolü: sol + sağ dikey direkler VE üst veya alt yatay bar!
        sx = max(4, int(bw * 0.20))
        sy = max(4, int(bh * 0.20))
        left_cov = float(np.count_nonzero(comp_u8[:, :sx].any(axis=1))) / max(1.0, float(bh))
        right_cov = float(np.count_nonzero(comp_u8[:, bw - sx :].any(axis=1))) / max(1.0, float(bh))
        top_cov = float(np.count_nonzero(comp_u8[:sy, :].any(axis=0))) / max(1.0, float(bw))
        bot_cov = float(np.count_nonzero(comp_u8[bh - sy :, :].any(axis=0))) / max(1.0, float(bw))

        if left_cov < 0.42 or right_cov < 0.42:
            return False, inner_fill
        # Yakın mesafede (çerçeve ekran yüksekliğinin %80+'ını kaplarken) üst/alt bar kadrajdan taşabilir
        horiz_req = 0.15 if bh >= int(frame_h * 0.80) else 0.40
        if max(top_cov, bot_cov) < horiz_req:
            return False, inner_fill
        return True, inner_fill

    def process(self, frame: np.ndarray) -> GateDetection:
        c = self.cfg
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(frame.astype(np.float32))
        v_ch = hsv[:, :, 2].astype(np.float32)

        # Yerel su arka plan parlaklığı (güneş dalgalanmalarını/caustics ve bulanık suyu süzmek için!)
        small_v = cv2.resize(v_ch, (80, 45), interpolation=cv2.INTER_AREA)
        bg_local = cv2.resize(cv2.GaussianBlur(small_v, (15, 15), 4.2), (w, h), interpolation=cv2.INTER_LINEAR)
        v_hi = float(np.percentile(v_ch[: max(1, int(h * 0.65)), :], 80))

        # Geçit çubuğu: yerel arka plandan belirgin koyu + global sudan koyu + lacivert-petrol renk
        mask = (
            (v_ch >= c.v_min)
            & (v_ch <= c.v_max)
            & (v_ch <= (v_hi - 11.0))
            & ((bg_local - v_ch) >= 9.0)
            & (r < c.r_max)
            & (b >= (r + c.b_minus_r_min))
        ).astype(np.uint8) * 255

        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return GateDetection()

        # 1. Aşama: Tek bağlı içi boş dikdörtgen geçit çerçevesi (kayaları ve bulanık suyu %100 reddeder)
        best_frame = None
        tall_posts: list[tuple[int, int, int, int, int]] = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 140:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area / float(w * h) > 0.35:
                continue

            if bw >= 28 and bh >= 28:
                comp_u8 = (labels[y0 : y0 + bh, x0 : x0 + bw] == i).astype(np.uint8) * 255
                ok, inner_fill = self._is_hollow_frame(comp_u8, bw, bh, area, c.fill_ratio_max, h)
                if ok:
                    score = area * (1.0 - inner_fill)
                    if best_frame is None or score > best_frame[0]:
                        best_frame = (score, x0, y0, x0 + bw, y0 + bh)

            # Kapının tam ağzındayken (üst/alt kadraj dışı) sol/sağ uzun dikey direk adayları
            if bh >= int(h * 0.38) and (bh / max(1.0, float(bw))) >= 2.0 and area >= 160:
                tall_posts.append((x0, y0, x0 + bw, y0 + bh, area))

        if best_frame is not None:
            _, x1, y1, x2, y2 = best_frame
        else:
            # 2. Aşama: Çok yakında üst/alt kesildiğinde iki uzun dikey direk çifti (kısa kayalar giremez!)
            best_pair = None
            for idx1 in range(len(tall_posts)):
                ax1, ay1, ax2, ay2, aa1 = tall_posts[idx1]
                for idx2 in range(idx1 + 1, len(tall_posts)):
                    bx1, by1, bx2, by2, ba2 = tall_posts[idx2]
                    lx1, ly1, lx2, ly2 = (ax1, ay1, ax2, ay2) if ax1 < bx1 else (bx1, by1, bx2, by2)
                    rx1, ry1, rx2, ry2 = (bx1, by1, bx2, by2) if ax1 < bx1 else (ax1, ay1, ax2, ay2)
                    span_w = rx2 - lx1
                    if span_w < int(w * 0.34) or lx2 >= rx1:
                        continue
                    lh, rh = ly2 - ly1, ry2 - ry1
                    if min(lh, rh) / max(1.0, float(max(lh, rh))) < 0.58:
                        continue
                    if abs(0.5 * (ly1 + ly2) - 0.5 * (ry1 + ry2)) > h * 0.22:
                        continue
                    ux1, uy1, ux2, uy2 = lx1, min(ly1, ry1), rx2, max(ly2, ry2)
                    ubw, ubh = ux2 - ux1, uy2 - uy1
                    ix1, ix2 = int(ux1 + ubw * 0.28), max(int(ux1 + ubw * 0.28) + 1, int(ux1 + ubw * 0.72))
                    iy1, iy2 = int(uy1 + ubh * 0.28), max(int(uy1 + ubh * 0.28) + 1, int(uy1 + ubh * 0.72))
                    if np.count_nonzero(mask[iy1:iy2, ix1:ix2]) / max(1.0, float((ix2 - ix1) * (iy2 - iy1))) > 0.14:
                        continue
                    pscore = aa1 + ba2
                    if best_pair is None or pscore > best_pair[0]:
                        best_pair = (pscore, ux1, uy1, ux2, uy2)
            if best_pair is None:
                return GateDetection()
            _, x1, y1, x2, y2 = best_pair

        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        return GateDetection(
            detected=True,
            dx=float((cx - w * 0.5) / (w * 0.5)),
            dy=float((cy - h * 0.5) / (h * 0.5)),
            width_norm=float(bw / w),
            height_norm=float(bh / h),
            area_ratio=float((bw * bh) / (w * h)),
            bbox=(x1, y1, x2, y2),
        )


def _build_letter_templates(size: int = 48) -> dict[str, np.ndarray]:
    """A, B, C harfleri için kanonik ikili (0/255) 48x48 şablonlar üretir (gorev2_layout ile birebir)."""
    templates: dict[str, np.ndarray] = {}
    for let in ("A", "B", "C"):
        canvas = np.zeros((size, size), dtype=np.uint8)
        # Temiz kalın blok harf çizimi (hem SDF stroke'ları hem gerçek baskı harflerle uyumlu)
        t = max(4, size // 8)
        m = size // 6
        if let == "A":
            cv2.line(canvas, (size // 2, m), (m, size - m), 255, t)
            cv2.line(canvas, (size // 2, m), (size - m, size - m), 255, t)
            cv2.line(canvas, (int(size * 0.30), int(size * 0.62)), (int(size * 0.70), int(size * 0.62)), 255, t)
        elif let == "B":
            cv2.line(canvas, (m + 2, m), (m + 2, size - m), 255, t)
            cv2.line(canvas, (m + 2, m + 2), (size - m - 3, m + 2), 255, t)
            cv2.line(canvas, (m + 2, size // 2), (size - m - 2, size // 2), 255, t)
            cv2.line(canvas, (m + 2, size - m - 2), (size - m - 2, size - m - 2), 255, t)
            cv2.line(canvas, (size - m - 3, m + 2), (size - m - 3, size // 2), 255, t)
            cv2.line(canvas, (size - m - 2, size // 2), (size - m - 2, size - m - 2), 255, t)
        elif let == "C":
            cv2.line(canvas, (m + 2, m), (m + 2, size - m), 255, t)
            cv2.line(canvas, (m + 2, m + 2), (size - m, m + 2), 255, t)
            cv2.line(canvas, (m + 2, size - m - 2), (size - m, size - m - 2), 255, t)
        # İç doluluk normalize için hafif Gaussian yumuşatma -> perspektif/eğim toleransı
        templates[let] = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    return templates


class PrismFaceClassifier:
    """Ön kameradan 3B üçgen prizma yüz rengini ve içindeki beyaz A/B/C harfini gerçek pikselden okur."""

    def __init__(self, cfg: PrismColorConfig | None = None):
        self.cfg = cfg or PrismColorConfig()
        self._templates = _build_letter_templates(48)

    def _color_masks(self, frame: np.ndarray) -> tuple[dict[str, np.ndarray], bool]:
        c = self.cfg
        h = frame.shape[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(frame.astype(np.float32))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Su altı kırmızı ışık sönümlemesi ve kıyı bulanıklığını üst su medyanından otomatik ölç
        top_slice = slice(0, max(1, int(h * 0.45)))
        b_bg = float(np.median(b[top_slice, :]))
        g_bg = float(np.median(g[top_slice, :]))
        r_bg = float(np.median(r[top_slice, :]))
        underwater_murky = (g_bg - r_bg >= 42.0) and (b_bg - r_bg >= 42.0) and (r_bg < 52.0)

        # Kırmızı yüz (temiz su + gerçek deniz kırmızı sönümleme telafisi!)
        m_red1 = cv2.inRange(hsv, np.array([0, c.red_s_min, c.red_v_min]), np.array([c.red_h_lo, 255, 255]))
        m_red2 = cv2.inRange(hsv, np.array([c.red_h_hi, c.red_s_min, c.red_v_min]), np.array([179, 255, 255]))
        m_red = cv2.bitwise_or(m_red1, m_red2)
        m_red[((r - g) < c.red_margin) | ((r - b) < c.red_margin)] = 0
        if underwater_murky:
            # Bulanık denizde kırmızı sönümlense de su/taban/kayalara kıyasla R kanalı belirgin fırlar!
            m_red_sea = (
                (r >= 76.0)
                & (b <= 112.0)
                & (g <= 112.0)
                & ((r - g) >= -4.0)
                & ((r - b) >= -6.0)
                & (((r - g) - (r_bg - g_bg)) >= 58.0)
                & (((r - b) - (r_bg - b_bg)) >= 58.0)
            ).astype(np.uint8) * 255
            m_red = cv2.bitwise_or(m_red, m_red_sea)

        # Yeşil yüz
        m_green = cv2.inRange(
            hsv, np.array([c.green_h_min, c.green_s_min, c.green_v_min]), np.array([c.green_h_max, 255, 255])
        )
        m_green[((g - r) < c.green_r_margin) | ((g - b) < c.green_b_margin)] = 0

        # Parlak kraliyet mavisi prizma yüzü (turkuaz deniz suyu, cyan pinger ve koyu geçitten kesin ayrılır!)
        blue_h_min = min(c.blue_h_min, 101) if underwater_murky else c.blue_h_min
        m_blue = cv2.inRange(
            hsv, np.array([blue_h_min, c.blue_s_min, c.blue_v_min]), np.array([c.blue_h_max, 255, 255])
        )
        m_blue[((b - r) < c.blue_r_margin) | ((b - g) < c.blue_g_margin)] = 0

        out = {}
        for name, m in (("kirmizi", m_red), ("yesil", m_green), ("mavi", m_blue)):
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
            out[name] = m
        return out, underwater_murky

    def _classify_letter(self, white_crop: np.ndarray) -> tuple[str, float]:
        """Beyaz ikili harf kırpımından A, B veya C sınıflandırması (şablon + topolojik delik bonusu)."""
        # Harf bölgesini kareye ortala (aspect koruyarak 48x48)
        ch, cw = white_crop.shape[:2]
        if ch < 12 or cw < 8:
            return "", 0.0
        side = max(ch, cw)
        pad = np.zeros((side, side), dtype=np.uint8)
        y0 = (side - ch) // 2
        x0 = (side - cw) // 2
        pad[y0 : y0 + ch, x0 : x0 + cw] = white_crop
        norm = cv2.resize(pad, (48, 48), interpolation=cv2.INTER_AREA)
        norm_bin = (norm > 100).astype(np.uint8) * 255

        # Topolojik kapalı delik (iç kontur) sayısı: B -> 2, A -> 1, C -> 0
        cnts, hier = cv2.findContours(norm_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0
        if hier is not None:
            for idx, hinfo in enumerate(hier[0]):
                if hinfo[3] != -1 and cv2.contourArea(cnts[idx]) >= 14.0:
                    holes += 1

        # Sağ-orta açıklık (C harfinde sağ kenarın ortası tamamen boştur; B'de doludur)
        right_mid_fill = float(norm_bin[16:32, 30:46].mean()) / 255.0
        # Üst-uç darlığı (A harfinde üst köşeler boştur)
        top_corners_fill = float(norm_bin[2:14, 2:12].mean() + norm_bin[2:14, 36:46].mean()) / 510.0

        scores: dict[str, float] = {}
        for let, tmpl in self._templates.items():
            # Normalize edilmiş çapraz korelasyon (NCC)
            res = cv2.matchTemplate(norm, tmpl, cv2.TM_CCOEFF_NORMED)
            s = float(res[0, 0])
            if let == "B":
                if holes >= 2:
                    s += 0.22
                elif holes == 0:
                    s -= 0.18
                if right_mid_fill < 0.08:
                    s -= 0.20
            elif let == "A":
                if holes == 1:
                    s += 0.16
                if top_corners_fill < 0.10:
                    s += 0.10
                if holes >= 2:
                    s -= 0.12
            elif let == "C":
                if holes == 0:
                    s += 0.18
                if right_mid_fill < 0.12:
                    s += 0.15
                if holes >= 1:
                    s -= 0.15
            scores[let] = s

        best_let = max(scores, key=scores.get)
        best_val = scores[best_let]
        second_val = sorted(scores.values(), reverse=True)[1]
        margin = best_val - second_val
        conf = float(np.clip(0.5 * best_val + 0.5 * min(1.0, max(0.0, margin * 2.5 + 0.35)), 0.0, 0.99))
        if best_val < 0.25:
            return "", 0.0
        return best_let, conf

    def process(self, frame: np.ndarray) -> PrismFaceDetection:
        h, w = frame.shape[:2]
        masks, underwater_murky = self._color_masks(frame)

        best_cand = None
        for cname, mask in masks.items():
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < 900:
                    continue
                x0 = int(stats[i, cv2.CC_STAT_LEFT])
                y0 = int(stats[i, cv2.CC_STAT_TOP])
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                # Arka plan/deniz tabanı bantlarını reddet (gerçek prizma yüzü ekranın %45'ini aşmaz, yatay şerit değildir)
                area_frac = area / float(w * h)
                aspect = bw / max(1.0, float(bh))
                if area_frac > 0.45 or bw > int(w * 0.88) or aspect < 0.38 or aspect > 2.6:
                    continue
                comp_roi = labels[y0 : y0 + bh, x0 : x0 + bw] == i
                # Bulanık denizde koyu-ince deniz yosunu öbeklerini yeşil prizma yüzü sanma!
                if cname == "yesil" and underwater_murky:
                    mean_g = float(frame[y0 : y0 + bh, x0 : x0 + bw, 1][comp_roi].mean())
                    if mean_g < 140.0 or aspect < 0.48:
                        continue
                    fill_box = area / max(1.0, float(bw * bh))
                    if fill_box < 0.30:
                        continue
                cx = x0 + bw * 0.5
                # Kameraya en dik ve en büyük bakan baskın yüzü seç
                center_weight = 1.0 - 0.35 * abs((cx - w * 0.5) / (w * 0.5))
                score = area * center_weight
                if best_cand is None or score > best_cand[0]:
                    best_cand = (score, cname, (x0, y0, x0 + bw, y0 + bh), area, labels == i)

        if best_cand is None:
            return PrismFaceDetection()

        _, cname, (x1, y1, x2, y2), area, comp_bool = best_cand
        bw, bh = x2 - x1, y2 - y1
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        # Yüz kutusu içinde kalan yüksek parlak BEYAZ harfi çıkar:
        # Temiz su eşiği + su altı kırmızı sönümlemesinde camgöbeği tona kayan beyaz harf için bağıl kontrast!
        roi_bgr = frame[y1:y2, x1:x2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        white_std = cv2.inRange(
            roi_hsv, np.array([0, 0, self.cfg.white_v_min]), np.array([179, self.cfg.white_s_max, 255])
        )

        comp_roi = comp_bool[y1:y2, x1:x2]
        rb, rg, rr = cv2.split(roi_bgr.astype(np.float32))
        rs = roi_hsv[:, :, 1].astype(np.float32)
        rv = roi_hsv[:, :, 2].astype(np.float32)
        b_f = float(np.median(rb[comp_roi]))
        g_f = float(np.median(rg[comp_roi]))
        r_f = float(np.median(rr[comp_roi]))
        s_f = float(np.median(rs[comp_roi]))
        v_f = float(np.median(rv[comp_roi]))

        if cname == "kirmizi":
            white_adapt = ((rb > (b_f + 32.0)) & (rg > (g_f + 32.0)) & (rv > (v_f + 22.0))).astype(np.uint8) * 255
        elif cname == "yesil":
            white_adapt = (
                (rr > (r_f + 26.0)) & (rb > (b_f + 32.0)) & (rs < (s_f - 40.0)) & (rv >= 135.0)
            ).astype(np.uint8) * 255
        else:  # mavi
            white_adapt = (
                (rr > (r_f + 26.0)) & (rg > (g_f + 32.0)) & (rs < (s_f - 40.0)) & (rv >= 135.0)
            ).astype(np.uint8) * 255
        white_mask = cv2.bitwise_or(white_std, white_adapt)

        # Yüz dışındaki beyaz yansımaları atmak için renkli yüzün dışbükey örtüsüyle maskele
        comp_u8 = comp_roi.astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_mask = np.zeros_like(comp_u8)
        if cnts:
            hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
            cv2.drawContours(hull_mask, [hull], -1, 255, -1)
            # Kenar taşmalarını önlemek için içe çek
            hull_mask = cv2.erode(hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        white_mask = cv2.bitwise_and(white_mask, hull_mask)
        # Askıda parçacık (marine snow) beneklerini sil, harf vuruşlarını birleştir
        white_mask = cv2.morphologyEx(
            white_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )
        white_mask = cv2.morphologyEx(
            white_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )

        # Yalnızca ana harf bileşenlerini tut (tek tük kalmış 1-2px parazitler harf kutusunu büyütmesin!)
        wn, wlabels, wstats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
        if wn > 1:
            wareas = wstats[1:, cv2.CC_STAT_AREA]
            wmax = int(wareas.max())
            clean_white = np.zeros_like(white_mask)
            for wi, wa in enumerate(wareas):
                if wa >= max(18, int(0.18 * wmax)):
                    clean_white[wlabels == (wi + 1)] = 255
            white_mask = clean_white

        letter = ""
        lconf = 0.0
        lbbox = (0, 0, 0, 0)
        nz = cv2.findNonZero(white_mask)
        if nz is not None and len(nz) >= 35:
            lx, ly, lw, lh = cv2.boundingRect(nz)
            if lw >= 10 and lh >= 14 and lw < bw * 0.85 and lh < bh * 0.85:
                letter, lconf = self._classify_letter(white_mask[ly : ly + lh, lx : lx + lw])
                lbbox = (x1 + lx, y1 + ly, x1 + lx + lw, y1 + ly + lh)

        return PrismFaceDetection(
            detected=True,
            color=cname,
            letter=letter,
            letter_conf=lconf,
            dx=float((cx - w * 0.5) / (w * 0.5)),
            dy=float((cy - h * 0.5) / (h * 0.5)),
            area_ratio=float(area / (w * h)),
            width_norm=float(bw / w),
            bbox=(x1, y1, x2, y2),
            letter_bbox=lbbox,
        )


class PrismUnfoldingSolver:
    """360° tur boyunca görülen 3 prizma yüzünü oylar, saat yönünde sıralar ve 2B açılımı çizer."""

    def __init__(self, min_votes_per_face: int = 3):
        self.min_votes = min_votes_per_face
        # color -> list[(compass_deg, letter, conf)]
        self._obs: dict[str, list[tuple[float, str, float]]] = {}

    def reset(self) -> None:
        self._obs.clear()

    def add_observation(self, compass_deg: float, color: str, letter: str, conf: float) -> None:
        if color not in ("mavi", "kirmizi", "yesil") or letter not in ("A", "B", "C") or conf < 0.45:
            return
        self._obs.setdefault(color, []).append((float(compass_deg) % 360.0, letter, float(conf)))

    def locked_faces(self) -> list[dict]:
        """Saat yönünde sıralanmış kesinleşmiş yüz listesi döndürür."""
        out = []
        for color, samples in self._obs.items():
            if len(samples) < self.min_votes:
                continue
            # Ağırlıklı harf oylaması
            votes: Counter[str] = Counter()
            for _yaw, let, cf in samples:
                votes[let] += cf
            best_let, _ = votes.most_common(1)[0]
            # Dairesel ortalama pusula açısı (aracın bu yüze baktığı yön)
            sx = sum(math.cos(math.radians(y)) for y, _, _ in samples)
            sy = sum(math.sin(math.radians(y)) for y, _, _ in samples)
            mean_yaw = math.degrees(math.atan2(sy, sx)) % 360.0
            mean_conf = sum(cf for _, l, cf in samples if l == best_let) / max(
                1, sum(1 for _, l, _ in samples if l == best_let)
            )
            out.append(
                {
                    "color": color,
                    "letter": best_let,
                    "view_compass_deg": round(mean_yaw, 1),
                    "confidence": round(mean_conf, 2),
                    "samples": len(samples),
                }
            )
        # Prizma etrafında pusula açısına göre sıralama (saat yönü)
        out.sort(key=lambda d: d["view_compass_deg"])
        return out

    def is_solved(self) -> bool:
        return len(self.locked_faces()) >= 3

    def render_unfolding_image(self, status_note: str = "") -> np.ndarray:
        """Şartname Sayfa 17 biçiminde canlı 2B eşkenar üçgen prizma açılım diyagramı çizer."""
        w, h = 640, 480
        img = np.full((h, w, 3), (24, 32, 46), dtype=np.uint8)

        # Üst başlık
        solved = self.is_solved()
        faces = self.locked_faces()
        title = "PRIZMA ACILIMI: COZULDU (3/3 YUZ)" if solved else f"PRIZMA ACILIMI TARANIYOR ({len(faces)}/3 YUZ)"
        title_col = (80, 255, 130) if solved else (90, 220, 255)
        cv2.putText(img, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, title_col, 2)
        if status_note:
            cv2.putText(img, status_note[:70], (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 205, 225), 1)

        # Merkez beyaz eşkenar üçgen (taban) + 3 kenarına açılmış 3 eşkenar üçgen (Sayfa 17 düzeni!)
        side = 155.0
        tri_h = side * math.sqrt(3.0) / 2.0
        cx, cy = w * 0.5, h * 0.54
        # Merkez üçgen: tepe aşağıda (Sayfa 17'deki açılımla birebir aynı görünüm!)
        v_tl = (cx - side * 0.5, cy - tri_h / 3.0)
        v_tr = (cx + side * 0.5, cy - tri_h / 3.0)
        v_bot = (cx, cy + 2.0 * tri_h / 3.0)

        # 3 dış açılmış üçgenin köşeleri:
        # 0: Sol-üst, 1: Sağ-üst, 2: Alt
        v_far_l = (v_tl[0] - side * 0.5, v_tl[1] + tri_h)
        v_far_r = (v_tr[0] + side * 0.5, v_tr[1] + tri_h)
        v_far_top = (cx, v_tl[1] - tri_h)

        # Sayfa 17'deki gibi: sol üçgen, sağ üçgen ve alt üçgen (merkez üçgenin tepesi yukarıda!)
        v_top = (cx, cy - 2.0 * tri_h / 3.0)
        v_bl = (cx - side * 0.5, cy + tri_h / 3.0)
        v_br = (cx + side * 0.5, cy + tri_h / 3.0)
        outer_tris = [
            # Sol-üst kanat
            [v_top, v_bl, (v_top[0] - side, v_top[1])],
            # Sağ-üst kanat
            [v_top, v_br, (v_top[0] + side, v_top[1])],
            # Alt kanat
            [v_bl, v_br, (cx, v_bl[1] + tri_h)],
        ]

        bgr_map = {
            "mavi": (235, 160, 45),
            "kirmizi": (45, 50, 235),
            "yesil": (65, 200, 75),
        }

        for idx, tri in enumerate(outer_tris):
            pts = np.array(tri, dtype=np.int32)
            if idx < len(faces):
                f = faces[idx]
                col = bgr_map.get(f["color"], (110, 110, 110))
                txt = f["letter"]
                sub = f"{f['color']} ({int(f['view_compass_deg'])}deg)"
            else:
                col = (52, 64, 82)
                txt = "?"
                sub = "bekleniyor"
            cv2.fillPoly(img, [pts], col)
            cv2.polylines(img, [pts], True, (235, 245, 255), 2)
            tx = int(sum(p[0] for p in tri) / 3.0)
            ty = int(sum(p[1] for p in tri) / 3.0)
            cv2.putText(img, txt, (tx - 18, ty + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            cv2.putText(img, sub, (tx - 46, ty + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 248, 255), 1)

        # Merkez taban üçgeni (beyaz)
        center_pts = np.array([v_top, v_bl, v_br], dtype=np.int32)
        cv2.fillPoly(img, [center_pts], (242, 246, 250))
        cv2.polylines(img, [center_pts], True, (30, 40, 55), 2)
        cv2.putText(img, "TABAN", (int(cx) - 27, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 42, 58), 2)

        # Alt özet şeridi
        summary = " | ".join(f"{f['color'].upper()}={f['letter']}({f['confidence']:.2f})" for f in faces)
        cv2.putText(
            img,
            summary or "Prizma yuzleri henuz okunmadi",
            (20, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 245, 195) if solved else (160, 185, 210),
            1,
        )
        return img
