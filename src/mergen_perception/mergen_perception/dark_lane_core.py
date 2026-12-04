"""Siyah kulvar şeridi algılama çekirdeği (ROS 2 bağımsız).

Kaynak: ~/dev/auv-telemetri/backend/app/serit.py
Hat: LAB L karanlık maskesi + top-hat derz/karo elemesi + bağlı bileşen seçimi + Huber doğru uydurma.

İşaret sözleşmesi (alt kamera, görüntü yukarısı = aracın önü):
  angle_deg > 0   -> şeridin ön ucu sağa yatık -> araç sağa dönmeli
  lateral_norm > 0 -> şerit görüntünün sağında  -> araç sağa ötelemeli
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DarkLaneConfig:
    dark_threshold: int = 70
    grout_threshold: int = 22
    texture_threshold: float = 0.06
    min_area: float = 0.006
    min_elongation: float = 1.8
    min_confidence: float = 0.25
    hold_frames: int = 10
    smoothing_alpha: float = 0.4
    angle_gate_deg: float = 35.0
    angle_confirm_frames: int = 6
    process_width: int = 480


@dataclass
class LaneMeasurement:
    detected: bool = False
    mode: str = "dark_lane"
    state: str = "searching"       # "tracking" | "holding" | "searching"
    angle_deg: float = 0.0
    lateral_norm: float = 0.0
    confidence: float = 0.0
    area_ratio: float = 0.0
    altitude_est_m: float = 0.0
    corner_detected: bool = False
    corner_dir: int = 0            # +1 sağ, -1 sol, 0 yok
    corner_proximity: float = 0.0
    corner_confidence: float = 0.0
    reason: str = ""
    debug_image: np.ndarray | None = None


def _pca(xs, ys):
    c = np.cov(np.vstack([xs, ys]).astype(np.float32))
    ev, evec = np.linalg.eigh(c)
    return ev[::-1], evec[:, ::-1]


class DarkLaneDetector:
    def __init__(self, cfg: DarkLaneConfig | None = None):
        self.cfg = cfg or DarkLaneConfig()
        self._prev_line: tuple[float, float, float, float] | None = None
        self._last_meas: dict | None = None
        self._angle: float | None = None
        self._lateral: float | None = None
        self._outlier_count = 0
        self._lost_count = 0

    def reset(self) -> None:
        self._prev_line = None
        self._last_meas = None
        self._angle = None
        self._lateral = None
        self._outlier_count = 0
        self._lost_count = 0

    def _masks(self, small: np.ndarray):
        c = self.cfg
        L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
        # Bulanık su sisi siyah kulvar şeridinin parlaklığını hafif yükseltirse eşiği zemin medyanına göre uyarla
        l_med = float(np.median(L))
        dark_thresh = max(c.dark_threshold, min(88, int(l_med * 0.48))) if l_med >= 150.0 else c.dark_threshold
        dark = cv2.GaussianBlur(L, (3, 3), 0) < dark_thresh
        tophat = cv2.morphologyEx(
            L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        )
        grout = (tophat > c.grout_threshold).astype(np.float32)
        texture = cv2.blur(grout, (21, 21)) >= c.texture_threshold
        cand = (dark & ~texture).astype(np.uint8) * 255
        cand = cv2.morphologyEx(
            cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        cand = cv2.morphologyEx(
            cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        return L, cand

    def _select_and_fit(self, cand: np.ndarray, L: np.ndarray):
        c = self.cfg
        h, w = cand.shape[:2]
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(cand)
        total = float(cand.size)
        candidates = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / total
            if area < c.min_area:
                continue
            x, y, bw, bh = stats[i, :4]
            patch = labels[y : y + bh, x : x + bw] == i
            ys, xs = np.nonzero(patch)
            if len(xs) < 6:
                continue
            ev, evec = _pca(xs, ys)
            elong = math.sqrt(ev[0] / max(ev[1], 1e-6))
            candidates.append(
                {
                    "i": i,
                    "area": area,
                    "elong": elong,
                    "dir": evec[:, 0],
                    "center": centroids[i],
                }
            )

        valid = [a for a in candidates if a["elong"] >= c.min_elongation]
        if not valid:
            return None

        def score(a):
            p = a["area"] * min(a["elong"], 8.0)
            if self._prev_line is not None:
                ux, uy, px, py = self._prev_line
                dx, dy = a["center"][0] - px, a["center"][1] - py
                perp = abs(-uy * dx + ux * dy) / (0.15 * w)
                align = abs(ux * a["dir"][0] + uy * a["dir"][1])
                p *= 1.0 + 1.5 * math.exp(-perp * perp) * align
            return p

        main = max(valid, key=score)
        vx, vy = main["dir"]
        px, py = main["center"]
        width_est = math.sqrt(main["area"] * total / max(main["elong"], 1.0)) * 1.5
        members = [main]
        for a in candidates:
            if a is main:
                continue
            dx, dy = a["center"][0] - px, a["center"][1] - py
            perp = abs(-vy * dx + vx * dy)
            align = abs(vx * a["dir"][0] + vy * a["dir"][1])
            if perp < width_est and (align > 0.9 or a["elong"] < c.min_elongation):
                members.append(a)

        sel = np.zeros(n, dtype=bool)
        sel[[m["i"] for m in members]] = True
        mask = sel[labels]
        pts_all = cv2.findNonZero(mask.astype(np.uint8))
        if pts_all is None or len(pts_all) < 10:
            return None
        pts_all = pts_all.reshape(-1, 2)
        area_ratio = len(pts_all) / float(w * h)
        pts = pts_all[:: max(1, len(pts_all) // 1000)].astype(np.float32)
        ux, uy, x0, y0 = (
            float(v) for v in cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        )

        if self._prev_line is not None:
            if ux * self._prev_line[0] + uy * self._prev_line[1] < 0:
                ux, uy = -ux, -uy
        elif uy > 0:
            ux, uy = -ux, -uy

        nx, ny = -uy, ux
        cx, cy = w / 2.0, h / 2.0
        angle = math.degrees(math.atan2(ux, -uy))
        lateral = ((x0 - cx) * nx + (y0 - cy) * ny) / (w / 2.0)

        along = (pts[:, 0] - x0) * ux + (pts[:, 1] - y0) * uy
        across = np.abs((pts[:, 0] - x0) * nx + (pts[:, 1] - y0) * ny)
        t0, t1 = np.percentile(along, [2, 98])
        endpoints = (x0 + t0 * ux, y0 + t0 * uy, x0 + t1 * ux, y0 + t1 * uy)
        width_px = 2.0 * float(np.percentile(across, 90))
        length_px = float(t1 - t0)
        elong = length_px / max(width_px, 1.0)
        conf = min(1.0, max(0.0, (elong - 1.5) / 4.0)) * min(1.0, area_ratio / 0.03)
        return {
            "ux": ux,
            "uy": uy,
            "x0": x0,
            "y0": y0,
            "angle": angle,
            "lateral": lateral,
            "endpoints": endpoints,
            "confidence": conf,
            "area_ratio": area_ratio,
        }

    def process(self, frame: np.ndarray, draw_debug: bool = True) -> LaneMeasurement:
        c = self.cfg
        h, w = frame.shape[:2]
        scale = min(1.0, c.process_width / float(w))
        small = (
            cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame
        )

        L, cand = self._masks(small)
        meas = self._select_and_fit(cand, L)
        if meas is not None and meas["confidence"] < c.min_confidence:
            meas = None

        relock = False
        if meas is not None and self._angle is not None:
            diff = (meas["angle"] - self._angle + 180.0) % 360.0 - 180.0
            if abs(diff) > c.angle_gate_deg:
                self._outlier_count += 1
                if self._outlier_count < c.angle_confirm_frames:
                    meas = None
                else:
                    relock = True
                    self._outlier_count = 0
            else:
                self._outlier_count = 0

        if meas is not None:
            if self._angle is None or relock:
                self._angle = meas["angle"]
                self._lateral = meas["lateral"]
            else:
                k = c.smoothing_alpha
                self._angle += k * (meas["angle"] - self._angle)
                self._lateral += k * (meas["lateral"] - self._lateral)
            self._prev_line = (meas["ux"], meas["uy"], meas["x0"], meas["y0"])
            self._last_meas = meas
            self._lost_count = 0
            state = "tracking"
        else:
            self._lost_count += 1
            if self._angle is not None and self._lost_count <= c.hold_frames:
                state = "holding"
                meas = self._last_meas
            else:
                state = "searching"
                self._angle = None
                self._lateral = None
                self._prev_line = None

        debug_img = None
        if draw_debug:
            debug_img = frame.copy()
            cx, cy = w // 2, h // 2
            cv2.line(debug_img, (cx, 0), (cx, h), (200, 200, 200), 1)
            if meas is not None and self._angle is not None and self._lateral is not None:
                inv = 1.0 / scale
                x1, y1, x2, y2 = (int(v * inv) for v in meas["endpoints"])
                color = (0, 140, 255) if state == "tracking" else (160, 160, 160)
                cv2.line(debug_img, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
                cv2.putText(
                    debug_img,
                    f"dark_lane {state} aci={self._angle:+.1f} yanal={self._lateral:+.2f}",
                    (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
            else:
                cv2.putText(
                    debug_img,
                    "dark_lane: serit araniyor",
                    (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (80, 80, 255),
                    2,
                )

        if state == "searching" or meas is None or self._angle is None or self._lateral is None:
            return LaneMeasurement(
                detected=False,
                mode="dark_lane",
                state="searching",
                reason="serit bulunamadi",
                debug_image=debug_img,
            )

        return LaneMeasurement(
            detected=True,
            mode="dark_lane",
            state=state,
            angle_deg=float(self._angle),
            lateral_norm=float(self._lateral),
            confidence=float(meas["confidence"]),
            area_ratio=float(meas["area_ratio"]),
            debug_image=debug_img,
        )
