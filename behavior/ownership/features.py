"""Per-frame features of every (person, object) pair, computed from tracks.jsonl only.

The rules baseline, the GRU and the pair transformer all use these, so the comparison is fair.
There is no floor calibration: metres are estimated from the person's box height
(`person_height_m` in configs/ownership/rules.yaml). Any track that is not a person is an object.

Per pair and frame (settings under `features:`):
- dist_m: person's foot point to the object's foot point.
- overlap: share of the object's box inside the person's box.
- wrist_m: nearest confident wrist to the object's box (0 when inside); None without keypoints.
- contact: a wrist within contact_m of the box; without keypoints, overlap >= contact_overlap.
- obj_motion_m: how far the object moved over the last window_s.
- comotion: 0..1, how closely the person's motion matches the object's over window_s; 0 when the
  object moved less than min_motion_m.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from behavior.ownership.nearest_person import foot, inside_fraction, px_per_m
from contracts.schemas import Track, TracksFrame

WRISTS = (9, 10)  # COCO left and right wrist


@dataclass
class PairFeatures:
    dist_m: float
    overlap: float
    wrist_m: float | None
    contact: bool
    obj_motion_m: float
    comotion: float

    def vector(self) -> list[float]:
        """Fixed-length numbers for the learned models (missing wrist -> -1 and a flag)."""
        return [
            self.dist_m,
            self.overlap,
            -1.0 if self.wrist_m is None else self.wrist_m,
            float(self.wrist_m is not None),
            float(self.contact),
            self.obj_motion_m,
            self.comotion,
        ]


def _box_distance(p: tuple[float, float], b) -> float:
    dx = max(b[0] - p[0], 0.0, p[0] - b[2])
    dy = max(b[1] - p[1], 0.0, p[1] - b[3])
    return float(np.hypot(dx, dy))


class PairFeatureExtractor:
    """Call once per frame, in time order, for one video."""

    def __init__(self, cfg: dict):
        self.f, self.h_m = cfg["features"], cfg["person_height_m"]
        self.history: dict[int, deque] = {}  # track id -> (t, foot point) over the last window

    def _motion(self, tid: int) -> np.ndarray:
        h = self.history[tid]
        return h[-1][1] - h[0][1]

    def __call__(
        self, fr: TracksFrame
    ) -> tuple[dict[int, Track], dict[int, Track], dict[tuple[int, int], PairFeatures]]:
        """(persons, objects, features[(object id, person id)]) for this frame."""
        for tr in fr.tracks:
            h = self.history.setdefault(tr.track_id, deque())
            h.append((fr.t, foot(tr.bbox)))
            while fr.t - h[0][0] > self.f["window_s"] + 1e-6:
                h.popleft()
        persons = {t.track_id: t for t in fr.tracks if t.cls == "person"}
        objects = {t.track_id: t for t in fr.tracks if t.cls != "person"}

        feats = {}
        for oid, obj in objects.items():
            d_obj = self._motion(oid)
            for pid, per in persons.items():
                scale = px_per_m(per.bbox, self.h_m)
                wrists = [
                    _box_distance(per.kpts[i][:2], obj.bbox) / scale
                    for i in WRISTS
                    if per.kpts is not None and per.kpts[i][2] >= self.f["wrist_conf"]
                ]
                wrist_m = min(wrists) if wrists else None
                overlap = inside_fraction(obj.bbox, per.bbox)
                contact = (
                    wrist_m <= self.f["contact_m"]
                    if wrist_m is not None
                    else overlap >= self.f["contact_overlap"]
                )
                moved = float(np.linalg.norm(d_obj)) / scale
                comotion = 0.0
                if moved >= self.f["min_motion_m"]:
                    miss = np.linalg.norm(d_obj - self._motion(pid)) / np.linalg.norm(d_obj)
                    comotion = float(max(0.0, 1.0 - miss))
                feats[(oid, pid)] = PairFeatures(
                    dist_m=float(np.linalg.norm(foot(obj.bbox) - foot(per.bbox))) / scale,
                    overlap=overlap,
                    wrist_m=wrist_m,
                    contact=contact,
                    obj_motion_m=moved,
                    comotion=comotion,
                )
        return persons, objects, feats
