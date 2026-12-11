"""What the learned and classic ownership models see per (object, person) pair and frame.

The 7 pair features of behavior/ownership/features.py (shared with the rules), clipped, and, with
`extra_features.enabled` in configs/ownership/learned.yaml, 6 more for the learned and classic
models only (the rules, the pipeline and the events do not change):
- foot_dy_m (D1): the object's bottom edge minus the person's foot line, image rows in metres
  at the person's scale. Above 0 the person stands behind the object (farther from the camera):
  their box overlaps it without touching it.
- contact_depth (D1): contact, and the person is not standing behind the object
  (foot_dy_m <= depth_tol_m).
- approach_mps (D2): how fast the person gets closer to the object (< 0: walks away), over
  approach_window_s. Pick up and put down happen while the object is still, so co-motion misses
  them; approach does not.
- brought_dist_m, brought_comotion, brought_present (D3): over the object's first
  bring_window_s in view, the person's smallest distance and largest co-motion, and whether they
  were there at all. Who was with the object when it appeared ("who brought it").
All are computed online, frame by frame, so training and inference see the same numbers.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from behavior.ownership.features import PairFeatureExtractor
from behavior.ownership.nearest_person import px_per_m
from contracts.schemas import TracksFrame

BASE = ("dist_m", "overlap", "wrist_m", "has_wrist", "contact", "obj_motion_m", "comotion")
EXTRA = ("foot_dy_m", "contact_depth", "approach_mps",
         "brought_dist_m", "brought_comotion", "brought_present")  # fmt: skip


def feature_names(cfg: dict) -> tuple[str, ...]:
    """Feature order for a learned.yaml config (older configs: the 7 base features)."""
    return BASE + (EXTRA if cfg.get("extra_features", {}).get("enabled") else ())


def n_features(cfg: dict) -> int:
    return len(feature_names(cfg))


def clip_features(v: list[float], clip: dict) -> list[float]:
    """The 7 base features (order as PairFeatures.vector()) -> bounded numbers."""
    dist, overlap, wrist, has_wrist, contact, motion, comotion = v
    return [
        min(dist, clip["dist_m"]),
        overlap,
        min(wrist, clip["wrist_m"]) if has_wrist else -1.0,
        has_wrist,
        contact,
        min(motion, clip["obj_motion_m"]),
        comotion,
    ]


class PairInputs:
    """Call once per frame, in time order, for one video."""

    def __init__(self, rules_cfg: dict, cfg: dict):
        self.extract = PairFeatureExtractor(rules_cfg)
        self.h_m, self.clip = rules_cfg["person_height_m"], cfg["features_clip"]
        xf = cfg.get("extra_features", {})
        self.xf = xf if xf.get("enabled") else None
        self.dist: dict[tuple[int, int], deque] = {}  # pair -> (t, dist) over approach window
        self.first_t: dict[int, float] = {}  # object -> first time in view
        self.brought: dict[tuple[int, int], list[float]] = {}  # pair -> [min dist, max comotion]

    def __call__(self, fr: TracksFrame):
        """(persons, objects, features, x): x[(object id, person id)] = the model's input list."""
        persons, objects, feats = self.extract(fr)
        x = {}
        for oid, obj in objects.items():
            t0 = self.first_t.setdefault(oid, fr.t)
            for pid, per in persons.items():
                f = feats[(oid, pid)]
                v = clip_features(f.vector(), self.clip)
                if self.xf is not None:
                    v += self._extra(oid, pid, obj.bbox, per.bbox, f, fr.t, t0)
                x[(oid, pid)] = v
        return persons, objects, feats, x

    def _extra(self, oid, pid, obox, pbox, f, t, t0) -> list[float]:
        xf, c = self.xf, self.xf["clip"]
        scale = px_per_m(pbox, self.h_m)
        dy = float(np.clip((obox[3] - pbox[3]) / scale, -c["foot_dy_m"], c["foot_dy_m"]))
        contact_depth = float(f.contact and dy <= xf["depth_tol_m"])

        h = self.dist.setdefault((oid, pid), deque())
        if h and t - h[-1][0] > xf["approach_window_s"]:
            h.clear()  # the person was away: no speed across the gap
        h.append((t, f.dist_m))
        while t - h[0][0] > xf["approach_window_s"] + 1e-6:
            h.popleft()
        span = t - h[0][0]
        approach = (h[0][1] - f.dist_m) / span if span >= xf["approach_min_span_s"] else 0.0
        approach = float(np.clip(approach, -c["approach_mps"], c["approach_mps"]))

        b = self.brought.get((oid, pid))
        if t - t0 <= xf["bring_window_s"] + 1e-6:
            if b is None:
                b = self.brought[(oid, pid)] = [f.dist_m, f.comotion]
            b[0], b[1] = min(b[0], f.dist_m), max(b[1], f.comotion)
        brought = [min(b[0], self.clip["dist_m"]), b[1], 1.0] if b else [self.clip["dist_m"], 0, 0]
        return [dy, contact_depth, approach, *brought]
