"""Repair bag tracks in one recording, using only detector boxes, scores and class names.

Keep the confirmation wait. Once a bag gets an ID, recover its actual earlier detections
when the path back through the wait is unambiguous. Never fill a frame without a box.
After the clip, reconnect a stationary bag across a gap only with a unique spatial match.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    cls: str
    xyxy: tuple[float, float, float, float]
    score: float


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return float(w * h / (area - w * h))


class BagContinuity:
    def __init__(self, cfg: dict, fps: float, confirmation_frames: int):
        self.cfg = cfg
        self.max_gap = round(fps * cfg["max_gap_seconds"])
        self.history = deque(maxlen=max(0, confirmation_frames - 1))
        self.tracks = defaultdict(list)
        self.recovered = defaultdict(list)
        self.links = []
        self.frame = 0

    def observe(self, boxes: list[tuple[int, Box]]) -> None:
        """One call per sampled frame, including empty ones. Negative IDs are unconfirmed."""
        self.frame += 1
        for tid, box in boxes:
            if tid < 0:
                continue
            if tid not in self.tracks and self.cfg["recover_start"]:
                self._recover(tid, box, boxes)
            self.tracks[tid].append((self.frame, box))
        self.history.append(boxes)

    def _recover(self, tid, box, current):
        if not self.history or len(self.history) < self.history.maxlen:
            return
        threshold = self.cfg["start_iou"]
        path = []
        peak = box.score
        for earlier in reversed(self.history):
            # Mutual uniqueness, including rivals already assigned an ID. A collision at
            # any step cancels the entire recovery for this bag.
            hits = [(i, b) for i, b in earlier if _iou(b.xyxy, box.xyxy) >= threshold]
            if len(hits) != 1 or hits[0][0] >= 0 or hits[0][1].cls != box.cls:
                return
            prev = hits[0][1]
            if sum(_iou(prev.xyxy, b.xyxy) >= threshold for _, b in current) != 1:
                return
            peak = max(peak, prev.score)
            path.append(prev)
            current, box = earlier, prev
        if peak < self.cfg["min_peak_score"]:
            return
        for frame, seen in enumerate(reversed(path), self.frame - len(path)):
            self.recovered[frame].append((tid, seen))
            self.tracks[tid].append((frame, seen))

    def solve(self) -> dict[int, int]:
        """Return direct mappings to the earliest ID. No overlapping or branching chains."""
        self.links.clear()
        if not self.cfg["join_stationary"]:
            return {}
        window = self.cfg["window"]
        threshold = self.cfg["min_iou"]

        def anchor(rows):
            if len(rows) < window or len({box.cls for _, box in rows}) != 1:
                return None
            # Repeated low-confidence blobs on fixed backgrounds can otherwise
            # accumulate enough time to trigger spurious abandonment alerts.
            if max(box.score for _, box in rows) < self.cfg["min_peak_score"]:
                return None
            center = np.median([box.xyxy for _, box in rows], axis=0)
            if any(_iou(box.xyxy, center) < threshold for _, box in rows):
                return None
            return center

        starts = {i: anchor(rows[:window]) for i, rows in self.tracks.items()}
        ends = {i: anchor(rows[-window:]) for i, rows in self.tracks.items()}
        remap, used = {}, set()
        for tid, rows in sorted(self.tracks.items(), key=lambda item: item[1][0][0]):
            if starts[tid] is None:
                continue
            first, box = rows[0]
            # The latest bag occupying this spot must itself be a safe match. Never
            # skip over a moving bag, a different class, or a competing detection.
            candidates = []
            for old, past in self.tracks.items():
                last, prev = past[-1]
                if old == tid or past[0][0] > first or first - last > self.max_gap:
                    continue
                if _iou(prev.xyxy, starts[tid]) >= threshold:
                    candidates.append((last, old))
            if not candidates:
                continue
            last, old = max(candidates)
            past = self.tracks[old]
            if old in used or last >= first or ends[old] is None or past[-1][1].cls != box.cls:
                continue
            overlap = _iou(ends[old], starts[tid])
            if overlap < threshold:
                continue
            if any(
                _iou(other.xyxy, starts[tid]) >= self.cfg["conflict_iou"]
                for k, points in self.tracks.items()
                if k not in (tid, old) and points[0][0] <= first and points[-1][0] >= last
                for n, other in points
                if last <= n <= first
            ):
                continue
            used.add(old)
            remap[tid] = remap.get(old, old)
            self.links.append(
                dict(old=old, new=tid, gap_frames=first - last, iou=round(overlap, 3))
            )
        return remap
