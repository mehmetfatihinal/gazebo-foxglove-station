"""Kırmızı doğrulamalı siyah kablo/şerit + 90° köşe algılama çekirdeği (ROS 2 bağımsız).

Güvenlik kuralı:
  1. Siyah çekirdek/kablo takip edilir (`m_black`, lacivert/mavi/turkuaz fayanslar elenir).
  2. Mutlak kırmızı baskınlığı (`m_red`) ile yalnızca GERÇEK kırmızı pikseller bulunur
     (lacivert fayans yanındaki açık renk havuz tabanı asla sahte kırmızı üretmez).
  3. Bir siyah şeridin takip edilebilmesi için HEM yanında gerçek kırmızı (`m_red`)
     bulunması HEM de o bileşenin içinde gerçek siyah kablo bulunması zorunludur.
     Kırmızı doğrulaması yoksa araç başka hiçbir siyahlığı veya lacivert fayansı takip etmez!
  4. Çizgi merkezi doğrudan doğrulanmış siyah kablo üzerinden hesaplanır; 90° köşe
     genişlemesi ise doğrulanmış kırmızı-siyah şerit gövdesinden okunur.

İşaret sözleşmesi (ROS 2 REP-103):
  angle_deg > 0    -> şeridin ön ucu sağa yatık -> araç sağa dönmeli
  lateral_norm > 0 -> şerit görüntünün sağında  -> araç sağa ötelemeli
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .dark_lane_core import LaneMeasurement


@dataclass
class RedBlackLaneConfig:
    process_width: int = 320
    roi_top: float = 0.25
    bg_sigma_ratio: float = 0.125
    dark_ratio_thresh: float = 0.76
    black_abs_l_max: float = 90.0
    black_rel_l_max: float = 135.0
    temporal_window: int = 3
    # Mutlak kırmızı güvenlik eşikleri (lacivert fayans yanındaki açık zemin asla geçemez)
    red_min_diff: float = 22.0
    red_min_chroma: float = 0.08
    red_gate_min_pixels: int = 35
    red_gate_radius_ratio: float = 0.055
    black_min_pixels: int = 25
    # Lacivert / koyu mavi / koyu turkuaz fayans reddi
    blue_reject_diff: float = 20.0
    blue_reject_ratio: float = 0.18
    num_bands: int = 9
    min_valid_bands: int = 4
    min_band_pixels: int = 16
    min_black_band_pixels: int = 6
    edge_margin_px: int = 2
    min_area_ratio: float = 0.004
    max_area_ratio: float = 0.45
    max_residual_px: float = 6.0
    corner_width_ratio: float = 1.8
    corner_min_bands: int = 2
    corner_min_dir_share: float = 0.35
    corner_max_area_ratio: float = 0.70
    camera_pitch_deg: float = 60.0
    camera_fov_h_deg: float = 50.0
    camera_offset_deg: float = 0.0
    lane_metric_width_m: float = 0.15


class RedBlackLaneDetector:
    def __init__(self, cfg: RedBlackLaneConfig | None = None):
        self.cfg = cfg or RedBlackLaneConfig()
        self._open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._black_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._g_ref: float | None = None
        self._corner_prev = False

    def reset(self) -> None:
        self._g_ref = None
        self._corner_prev = False

    def _layers(self, roi: np.ndarray):
        """(verified_ribbon, verified_black, m_red) maskelerini döndürür."""
        c = self.cfg
        L = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        sigma = max(3.0, c.process_width * c.bg_sigma_ratio)
        bg = cv2.GaussianBlur(L, (0, 0), sigma)
        ratio = L / np.maximum(bg, 1e-3)

        b, g, r = cv2.split(roi.astype(np.float32))
        total = b + g + r + 1e-3
        vmin = roi.min(axis=2)

        # Su altı bulanıklık / kırmızı sönümleme tespiti (yalnızca güçlü camgöbeği-yeşil su kaymasında devreye girer)
        b_med = float(np.median(b))
        g_med = float(np.median(g))
        r_med = float(np.median(r))
        underwater_murky = ((g_med - r_med) >= 55.0) and ((b_med - r_med) >= 55.0)

        # Sarı anomali şekilleri (R≈G >> B) ne kırmızı ne siyah sayılır
        is_yellow = (r > 100.0) & (g > 0.65 * r) & ((g - b) > 35.0)

        # 1) GERÇEK KIRMIZI GÜVENLİK MASKESİ (mutlak kırmızı baskınlığı -> 0 sahte kırmızı!)
        # Not: Hareketli kamerada yatay 90° köşeyi silmemesi için piksel-bazlı zaman medyanı uygulanmaz;
        # zamansal kararlılık görev makinesindeki EMA + corner_confirm_s ile sağlanır.
        raw_red = (2.0 * r - g - b) / (2.0 * total)
        red_diff = 10.0 if underwater_murky else c.red_min_diff
        red_chroma = 0.03 if underwater_murky else c.red_min_chroma
        m_red = (
            (r > (g + red_diff))
            & (r > (b + red_diff))
            & (raw_red > red_chroma)
            & (vmin < 230)
            & (~is_yellow)
        ).astype(np.uint8) * 255
        m_red = cv2.morphologyEx(m_red, cv2.MORPH_OPEN, self._open_k)

        # 2) GERÇEK SİYAH KABLO MASKESİ (lacivert / koyu mavi / koyu turkuaz fayanslar reddedilir)
        blue_ratio = (b - r) / total
        cool_excess = np.maximum(b, g) - r
        if underwater_murky:
            # Bulanık kıyı suyunda siyah kablo nötr-camgöbeği (B≈G) görünür; lacivert fayans hâlâ B > G+10 baskındır!
            is_navy_or_blue = ((b - g) > 10.0) & ((b - r) > c.blue_reject_diff) & (blue_ratio > c.blue_reject_ratio)
        else:
            is_navy_or_blue = (
                ((b - r) > c.blue_reject_diff) & (blue_ratio > c.blue_reject_ratio)
            ) | (
                (cool_excess > (c.blue_reject_diff + 8.0))
                & ((cool_excess / total) > (c.blue_reject_ratio + 0.04))
                & (b > (r + 12.0))
            )
        m_black = (
            ((L < c.black_abs_l_max) | ((ratio < c.dark_ratio_thresh) & (L < c.black_rel_l_max)))
            & (~is_navy_or_blue)
            & (m_red == 0)
            & (~is_yellow)
        ).astype(np.uint8) * 255

        # 3) GÜVENLİK KURALI: Yanında gerçek kırmızı yoksa hiçbir siyahlığı takip etme!
        if cv2.countNonZero(m_red) < c.red_gate_min_pixels:
            empty = np.zeros_like(m_black)
            return empty, empty, m_red

        gate_r = max(9, int(round(roi.shape[1] * c.red_gate_radius_ratio)))
        gate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gate_r + 1, 2 * gate_r + 1))
        red_halo = cv2.dilate(m_red, gate_k)
        verified_black = cv2.bitwise_and(m_black, red_halo)
        verified_black = cv2.morphologyEx(verified_black, cv2.MORPH_CLOSE, self._black_close_k)

        if cv2.countNonZero(verified_black) < c.black_min_pixels:
            empty = np.zeros_like(m_black)
            return empty, verified_black, m_red

        # Bağlı bileşen filtresi aşağıda her bileşende HEM verified_black HEM m_red zorunlu kılar;
        # böylece 90° köşenin uzak yatay kırmızı-siyah kolu kesilmeden tam olarak korunur.
        verified_ribbon = cv2.bitwise_or(verified_black, m_red)
        verified_ribbon = cv2.morphologyEx(verified_ribbon, cv2.MORPH_OPEN, self._open_k)
        verified_ribbon = cv2.morphologyEx(verified_ribbon, cv2.MORPH_CLOSE, self._close_k)
        return verified_ribbon, verified_black, m_red

    @staticmethod
    def _fit_x_of_y(pts: list[tuple[float, float]]):
        x = np.array([p[0] for p in pts], dtype=np.float64)
        y = np.array([p[1] for p in pts], dtype=np.float64)
        A = np.stack([y, np.ones_like(y)], axis=1)
        (slope, intercept), *_ = np.linalg.lstsq(A, x, rcond=None)
        residual = float(np.mean(np.abs(A @ np.array([slope, intercept]) - x)))
        return float(slope), float(intercept), residual

    def _ground_angle_and_alt(self, bands, full_hw, roi_top_px, widths_px):
        c = self.cfg
        h, w = full_hw
        t = math.radians(c.camera_pitch_deg)
        sin_t, cos_t = math.sin(t), math.cos(t)
        tan_h = math.tan(math.radians(c.camera_fov_h_deg) / 2.0)
        tan_v = tan_h * (h / float(w))

        X, Z, W = [], [], []
        for (bx, by), bw in zip(bands, widths_px):
            x_n = (bx - w / 2.0) / (w / 2.0) * tan_h
            y_n = ((by + roi_top_px) - h / 2.0) / (h / 2.0) * tan_v
            denom = y_n * cos_t + sin_t
            if denom < 0.05:
                continue
            X.append(x_n / denom)
            Z.append((cos_t - y_n * sin_t) / denom)
            if bw > 1e-3:
                W.append(bw * (2.0 * tan_h / w) / denom)

        if len(X) < 2:
            return None, 0.0
        A = np.stack([np.array(Z), np.ones(len(Z))], axis=1)
        (dXdZ, _), *_ = np.linalg.lstsq(A, np.array(X), rcond=None)
        angle_deg = math.degrees(math.atan(dXdZ)) + c.camera_offset_deg
        alt = (c.lane_metric_width_m / float(np.median(W))) if len(W) >= 2 else 0.0
        return float(angle_deg), float(alt)

    def process(self, frame: np.ndarray, draw_debug: bool = True) -> LaneMeasurement:
        c = self.cfg
        h0, w0 = frame.shape[:2]
        scale = c.process_width / float(w0)
        small = cv2.resize(frame, (c.process_width, max(1, round(h0 * scale))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        roi_top_px = int(sh * c.roi_top)
        roi = small[roi_top_px:, :]
        rh = roi.shape[0]

        board, verified_black, m_red = self._layers(roi)
        red_px = int(cv2.countNonZero(m_red))
        blk_px = int(cv2.countNonZero(verified_black))
        area_ratio = float(cv2.countNonZero(board)) / max(1.0, float(board.size))

        res = LaneMeasurement(mode="red_black", area_ratio=area_ratio)

        if red_px < c.red_gate_min_pixels:
            res.reason = "kirmizi dogrulamasi yok"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        if blk_px < c.black_min_pixels:
            res.reason = "kirmizi var, siyah kablo yok"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        if area_ratio < c.min_area_ratio:
            res.reason = f"maske az ({area_ratio * 100:.1f}%)"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        if area_ratio > c.max_area_ratio:
            if area_ratio <= c.corner_max_area_ratio:
                res.corner_detected = True
                res.corner_proximity = 1.0
                res.corner_confidence = 0.5
                res.reason = "kose ustunde (yuksek alan)"
            else:
                res.reason = "sahne fazla koyu"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        # Sadece HEM gerçek siyah kablo HEM gerçek kırmızı barındıran bileşenleri kabul et
        n, labels, stats, _ = cv2.connectedComponentsWithStats(board, connectivity=8)
        if n <= 1:
            res.reason = "bilesen yok"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_ids = [
            i
            for i in range(len(areas))
            if int(cv2.countNonZero(verified_black[labels == (i + 1)])) >= 10
            and int(cv2.countNonZero(m_red[labels == (i + 1)])) >= 18
        ]
        if not valid_ids:
            res.reason = "kirmizi+siyah cifti yok"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        max_a = float(max(areas[i] for i in valid_ids))
        cands = [i for i in valid_ids if areas[i] >= 0.25 * max_a]
        best = max(cands, key=lambda i: stats[i + 1, cv2.CC_STAT_TOP] + stats[i + 1, cv2.CC_STAT_HEIGHT])
        comp = (labels == (best + 1)).astype(np.uint8) * 255

        # Şeridin üzerindeki sarı anomali şeridi böldüyse dikeyde ayrık, yatayda hizalı
        # doğrulanmış kırmızı+siyah devam parçasını birleştir
        b_left = int(stats[best + 1, cv2.CC_STAT_LEFT])
        b_right = b_left + int(stats[best + 1, cv2.CC_STAT_WIDTH])
        b_top = int(stats[best + 1, cv2.CC_STAT_TOP])
        b_bot = b_top + int(stats[best + 1, cv2.CC_STAT_HEIGHT])
        x_pad = max(12, int(0.12 * sw))
        for j in cands:
            if j == best:
                continue
            j_left = int(stats[j + 1, cv2.CC_STAT_LEFT])
            j_right = j_left + int(stats[j + 1, cv2.CC_STAT_WIDTH])
            j_top = int(stats[j + 1, cv2.CC_STAT_TOP])
            j_bot = j_top + int(stats[j + 1, cv2.CC_STAT_HEIGHT])
            x_aligned = (j_right >= b_left - x_pad) and (j_left <= b_right + x_pad)
            y_disjoint = (j_bot <= b_top + 4) or (j_top >= b_bot - 4)
            if x_aligned and y_disjoint:
                comp[labels == (j + 1)] = 255

        comp_black = cv2.bitwise_and(verified_black, comp)

        # Bant ölçümleri: genişlik/köşe şerit gövdesinden, takip merkezi doğrudan siyah kablodan!
        nb = c.num_bands
        edges = [int(round(i * rh / nb)) for i in range(nb + 1)]
        bands = []
        for i in range(nb):
            y0, y1 = edges[i], max(edges[i] + 1, edges[i + 1])
            sl = comp[y0:y1, :]
            sl_blk = comp_black[y0:y1, :]
            cnt = int(cv2.countNonZero(sl))
            blk_cnt = int(cv2.countNonZero(sl_blk))
            width_px = cnt / float(y1 - y0)
            x_c = 0.0
            touch_edge = False
            if cnt > 0:
                cols = sl.sum(axis=0, dtype=np.float64)
                nz = np.nonzero(cols)[0]
                touch_edge = bool(nz[0] <= c.edge_margin_px or nz[-1] >= sw - 1 - c.edge_margin_px)
                if blk_cnt >= c.min_black_band_pixels:
                    bcols = sl_blk.sum(axis=0, dtype=np.float64)
                    x_c = float((bcols * np.arange(sw)).sum() / bcols.sum())
                else:
                    x_c = float((cols * np.arange(sw)).sum() / cols.sum())
            bands.append(
                {
                    "i": i,
                    "y": (y0 + y1) / 2.0 - 0.5,
                    "y0": y0,
                    "y1": y1,
                    "full": cnt >= c.min_band_pixels,
                    "w": width_px,
                    "x": x_c,
                    "edge": touch_edge,
                }
            )

        # 90° Köşe göstergesi
        clean_w = [b["w"] for b in reversed(bands) if b["full"] and not b["edge"]]
        corner_cut = -1
        if self._g_ref is None and len(clean_w) >= 3:
            self._g_ref = float(np.median(clean_w[: max(2, nb // 3)]))
        elif self._g_ref is not None and self._g_ref > 1e-3:
            mult = (
                c.corner_width_ratio
                if not self._corner_prev
                else 1.0 + 0.55 * (c.corner_width_ratio - 1.0)
            )
            c_idx = [
                b["i"]
                for b in bands
                if b["full"]
                and (b["w"] > mult * self._g_ref or (b["edge"] and b["w"] > 1.2 * self._g_ref))
            ]
            if len(c_idx) >= c.corner_min_bands:
                first_c = min(c_idx)
                last_c = first_c
                idx_set = set(c_idx)
                k = first_c
                while k < nb and (k in idx_set or not bands[k]["full"]):
                    if k in idx_set:
                        last_c = k
                    k += 1
                corner_cut = last_c
                near = [b for b in bands[last_c + 1 :] if b["full"] and not b["edge"]]
                if len(near) >= 2:
                    eg, ke, _ = self._fit_x_of_y([(b["x"], b["y"]) for b in near])
                else:
                    eg, ke = 0.0, float(bands[-1]["x"])
                y0, y1 = bands[first_c]["y0"], bands[last_c]["y1"]
                reg = comp[y0:y1, :]
                corridor = max(3.0, 0.75 * self._g_ref)
                right_m = left_m = 0.0
                for row in range(reg.shape[0]):
                    nz = np.nonzero(reg[row])[0]
                    if nz.size == 0:
                        continue
                    diff = nz - (eg * (y0 + row) + ke)
                    right_m += float(np.count_nonzero(diff > corridor))
                    left_m += float(np.count_nonzero(diff < -corridor))
                tot_m = right_m + left_m
                if tot_m >= max(8.0, 0.15 * self._g_ref):
                    share = abs(right_m - left_m) / tot_m
                    if share >= c.corner_min_dir_share:
                        self._corner_prev = True
                        res.corner_detected = True
                        res.corner_dir = 1 if right_m > left_m else -1
                        res.corner_proximity = float((last_c + 1) / float(nb))
                        w_ratio = max(bands[j]["w"] for j in range(first_c, last_c + 1)) / self._g_ref
                        res.corner_confidence = float(np.clip(share * min(1.0, (w_ratio - 1.0) / 1.5), 0.0, 1.0))
            else:
                self._corner_prev = False
                if not c_idx and len(clean_w) >= 3:
                    val = float(np.median(clean_w[: max(2, nb // 3)]))
                    self._g_ref += 0.15 * (val - self._g_ref)

        usable = [b for b in bands if b["i"] > corner_cut and b["full"] and not b["edge"]]
        if len(usable) < c.min_valid_bands:
            res.reason = f"yetersiz bant ({len(usable)}/{nb})"
            if draw_debug:
                res.debug_image = self._draw(frame, res, [], scale, roi_top_px, m_red)
            return res

        pts = [(b["x"], b["y"]) for b in usable]
        slope, intercept, residual = self._fit_x_of_y(pts)
        if residual > c.max_residual_px:
            res.reason = f"dogru degil (artik={residual:.1f}px)"
            if draw_debug:
                res.debug_image = self._draw(frame, res, pts, scale, roi_top_px, m_red)
            return res

        x_bottom = slope * (rh - 1) + intercept
        lateral = float(np.clip((x_bottom - sw / 2.0) / (sw / 2.0), -1.5, 1.5))
        angle_deg, alt = self._ground_angle_and_alt(
            pts, (sh, sw), roi_top_px, [b["w"] for b in usable]
        )
        if angle_deg is None or abs(angle_deg) > 55.0:
            res.reason = "perspektif/aci disi"
            if draw_debug:
                res.debug_image = self._draw(frame, res, pts, scale, roi_top_px, m_red)
            return res

        band_score = len(usable) / float(nb)
        line_score = math.exp(-residual / max(1e-6, c.max_residual_px))
        res.detected = True
        res.state = "tracking"
        res.angle_deg = angle_deg
        res.lateral_norm = lateral
        res.confidence = float(np.clip(band_score * line_score, 0.0, 1.0))
        res.altitude_est_m = alt
        if draw_debug:
            res.debug_image = self._draw(frame, res, pts, scale, roi_top_px, m_red)
        return res

    @staticmethod
    def _draw(
        frame: np.ndarray,
        res: LaneMeasurement,
        pts,
        scale: float,
        roi_top_px: int,
        m_red: np.ndarray | None = None,
    ) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        inv = 1.0 / scale
        y_roi = int(roi_top_px * inv)
        cv2.line(img, (0, y_roi), (w, y_roi), (120, 120, 120), 1)

        # Doğrulanan kırmızı güvenlik çerçevesini ince konturla göster
        if m_red is not None and cv2.countNonZero(m_red) > 0:
            contours, _ = cv2.findContours(m_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            scaled_cnts = []
            for cnt in contours:
                sc = cnt.astype(np.float32)
                sc[:, :, 0] *= inv
                sc[:, :, 1] = (sc[:, :, 1] + roi_top_px) * inv
                scaled_cnts.append(sc.astype(np.int32))
            cv2.drawContours(img, scaled_cnts, -1, (0, 255, 100), 1)

        for bx, by in pts:
            cv2.circle(img, (int(bx * inv), int((by + roi_top_px) * inv)), 4, (0, 220, 255), -1)
        color = (0, 220, 90) if res.detected else (60, 60, 255)
        txt = (
            f"[KIRMIZI+SIYAH OK] aci={res.angle_deg:+.1f} yanal={res.lateral_norm:+.2f} g={res.confidence:.2f}"
            if res.detected
            else f"[GUVENLIK ENGELI] {res.reason}"
        )
        if res.corner_detected:
            txt += f" KOSE({res.corner_dir:+d}, {res.corner_proximity:.2f})"
        cv2.rectangle(img, (0, h - 30), (w, h), (15, 22, 32), -1)
        cv2.putText(img, txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
        return img
