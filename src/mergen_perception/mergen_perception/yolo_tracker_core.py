"""Saf Python (rclpy/ultralytics gerektirmez): YOLO tespitleri için hızlı IoU takipçisi ve anomali kataloğu."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RawDetection:
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class TrackedDetection:
    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    dx: float
    dy: float
    area_ratio: float


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


class SimpleIoUTracker:
    """Harici `lap` bağımlılığı gerektirmeyen hızlı çoklu-nesne IoU takipçisi + keşif sayacı."""

    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 15, lock_lost_frames: int = 20):
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.lock_lost_frames = lock_lost_frames

        self._next_id = 1
        self._tracks: dict[int, dict] = {}
        self.locked_id = -1
        self._lost_frames = 0
        # Keşfedilen anomali sınıfları: {class_name: en_yüksek_güven}
        self.discovered_classes: dict[str, float] = {}

    def update(
        self,
        dets: list[RawDetection],
        frame_w: int,
        frame_h: int,
    ) -> tuple[list[TrackedDetection], int, str, list[str]]:
        """Yeni kare tespitlerini eşler.

        Döndürür: (tracked_list, locked_id, lock_state, newly_discovered_classes)
        """
        matched_tids: set[int] = set()
        results: list[TrackedDetection] = []
        newly_discovered: list[str] = []

        # En yüksek güvenli tespitten başla
        ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
        for d in ordered:
            best_tid = -1
            best_iou = self.iou_thresh
            for tid, tr in self._tracks.items():
                if tid in matched_tids:
                    continue
                iou = bbox_iou(d.bbox, tr["bbox"])
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid < 0:
                best_tid = self._next_id
                self._next_id += 1

            matched_tids.add(best_tid)
            self._tracks[best_tid] = {
                "bbox": d.bbox,
                "class_name": d.class_name,
                "missed": 0,
            }

            if d.class_name not in self.discovered_classes:
                self.discovered_classes[d.class_name] = d.confidence
                newly_discovered.append(d.class_name)
            elif d.confidence > self.discovered_classes[d.class_name]:
                self.discovered_classes[d.class_name] = d.confidence

            x1, y1, x2, y2 = d.bbox
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            results.append(
                TrackedDetection(
                    track_id=best_tid,
                    class_name=d.class_name,
                    confidence=d.confidence,
                    bbox=d.bbox,
                    dx=(cx - frame_w / 2.0) / max(1.0, frame_w / 2.0),
                    dy=(cy - frame_h / 2.0) / max(1.0, frame_h / 2.0),
                    area_ratio=((x2 - x1) * (y2 - y1)) / max(1.0, float(frame_w * frame_h)),
                )
            )

        # Eşleşmeyen eski izleri yaşlandır ve temizle
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tids:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            self._tracks.pop(tid, None)

        # Hedef kilit güncelleme
        id_set = {r.track_id for r in results}
        if self.locked_id >= 0:
            if self.locked_id in id_set:
                self._lost_frames = 0
            else:
                self._lost_frames += 1
                if self._lost_frames > self.lock_lost_frames:
                    self.locked_id = -1
                    self._lost_frames = 0

        if self.locked_id < 0 and results:
            best = max(results, key=lambda r: (round(r.confidence, 2), -abs(r.dx) - abs(r.dy)))
            self.locked_id = best.track_id

        lock_state = (
            "locked"
            if self.locked_id in id_set
            else ("lost" if self.locked_id >= 0 else "searching")
        )
        return results, self.locked_id, lock_state, newly_discovered
