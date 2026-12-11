"""Offline tracklet stitching (P4): join the pieces of one person's track once the clip is over.

ByteTrack links boxes by position and forgets a person after `lost_track_seconds`, so someone who
leaves the picture and comes back gets a new id (MEVA G331: one woman got ids 12, 18 and 26, and
her bag stayed "abandoned" after she came back). The online re-linker (`reid_relink.py`) decides
once, on the new id's first crop, which is usually the worst one (cut off at the picture's edge,
half hidden in a door). Because the system processes recorded clips, this step waits for the end of
the clip:

1. While the clip runs, `observe()` keeps, for every track id ("tracklet"), its first and last frame
   and the mean re-ID embedding of its good crops (every `sample_every_frames`-th sighting, tall
   enough, not cut off by the picture's edge). Crops come from head-blurred frames only.
2. `solve()` joins an earlier tracklet A to a later tracklet B when
   - they are never on screen at the same time (one person cannot be in two places), and B starts
     at most `max_gap_seconds` after A ends;
   - cosine similarity(A, B) >= `min_similarity`; and
   - similarity(A, B) beats, by at least `min_margin`, how alike A and B each look to someone they
     surely are not: any tracklet on screen at the same time as them, in this same video. In a
     crowd where blurred strangers look alike (MEVA G423: up to 0.90), that bar rises by itself.
   Candidates are taken from the most similar down; a tracklet gets at most one successor and one
   predecessor, and two chains are joined only if no piece of one overlaps a piece of the other.
3. Every tracklet in a chain takes the chain's first id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Tracklet:
    start: int  # first sampled frame number
    end: int  # last sampled frame number
    sightings: int = 0
    good_sum: np.ndarray | None = None  # sum of embeddings of crops not cut off by the edge
    good_n: int = 0
    any_sum: np.ndarray | None = None  # sum of embeddings of all sampled crops
    any_n: int = 0
    feature: np.ndarray | None = field(default=None, repr=False)


class TrackletStitcher:
    def __init__(self, cfg: dict[str, Any], classes, min_box_height: float, fps: float, embedder):
        """`cfg`: the `tracking.stitch` block. `embedder`: `embed(list of BGR crops) -> (N, D)`
        unit vectors (the re-ID model of `tracking.reid`)."""
        self.embedder = embedder
        self.classes = set(classes)
        self.min_height = min_box_height
        self.min_similarity = cfg["min_similarity"]
        self.min_margin = cfg["min_margin"]
        self.max_gap = round(cfg["max_gap_seconds"] * fps)
        self.every = cfg["sample_every_frames"]
        self.edge = cfg["edge_margin_px"]
        self.min_good = cfg["min_good_crops"]
        self.frame_no = 0
        self.tracklets: dict[int, Tracklet] = {}
        self.links: list[dict] = []  # every join made, for inspection

    def observe(self, tracked, frame: np.ndarray) -> None:
        """Call once per sampled frame, after the tracker, with the head-blurred frame."""
        self.frame_no += 1
        if tracked is None or len(tracked) == 0:
            return
        h, w = frame.shape[:2]
        rows, crops, at_edge = [], [], []
        for i in np.flatnonzero(np.isin(tracked.data["cls"], list(self.classes))):
            tid = int(tracked.tracker_id[i])
            t = self.tracklets.setdefault(tid, Tracklet(self.frame_no, self.frame_no))
            t.end = self.frame_no
            t.sightings += 1
            x1, y1, x2, y2 = tracked.xyxy[i]
            if (t.sightings - 1) % self.every or y2 - y1 < self.min_height:
                continue
            rows.append(tid)
            crops.append(_crop(frame, tracked.xyxy[i]))
            e = self.edge
            at_edge.append(x1 < e or y1 < e or x2 > w - e or y2 > h - e)
        if not rows:
            return
        for tid, f, edge in zip(rows, self.embedder.embed(crops), at_edge, strict=True):
            t = self.tracklets[tid]
            t.any_sum = f if t.any_sum is None else t.any_sum + f
            t.any_n += 1
            if not edge:
                t.good_sum = f if t.good_sum is None else t.good_sum + f
                t.good_n += 1

    def solve(self) -> dict[int, int]:
        """Return {track id: id to write} for every id that changes (empty dict: no joins)."""
        T = self.tracklets
        for t in T.values():
            s = t.good_sum if t.good_n >= self.min_good else t.any_sum
            t.feature = None if s is None else s / max(float(np.linalg.norm(s)), 1e-12)
        ids = sorted(k for k, t in T.items() if t.feature is not None)
        if not ids:
            return {}
        F = np.stack([T[k].feature for k in ids])
        sim = F @ F.T
        start = np.array([T[k].start for k in ids])
        end = np.array([T[k].end for k in ids])
        together = (start[:, None] <= end[None, :]) & (start[None, :] <= end[:, None])
        np.fill_diagonal(together, False)
        # how alike each tracklet looks to the people it surely is not (on screen at the same time)
        stranger = np.where(together, sim, -np.inf).max(axis=1)
        stranger = np.where(np.isfinite(stranger), stranger, 0.0)

        cands = []
        for a in range(len(ids)):
            for b in range(len(ids)):
                gap = start[b] - end[a]
                if not 0 < gap <= self.max_gap:
                    continue
                s = float(sim[a, b])
                bar = max(stranger[a], stranger[b])
                if s >= self.min_similarity and s - bar >= self.min_margin:
                    cands.append((s, a, b, float(bar)))

        chain = {a: [a] for a in range(len(ids))}  # member indices, shared list per chain
        has_next, has_prev = set(), set()
        for s, a, b, bar in sorted(cands, key=lambda c: (-c[0], c[1], c[2])):
            if a in has_next or b in has_prev or chain[a] is chain[b]:
                continue
            if together[np.ix_(chain[a], chain[b])].any():
                continue
            has_next.add(a)
            has_prev.add(b)
            merged = chain[a] + chain[b]
            for m in merged:
                chain[m] = merged
            gap = int(start[b] - end[a])
            self.links.append(
                {"old": ids[a], "new": ids[b], "sim": round(s, 3), "stranger": round(bar, 3),
                 "gap_frames": gap}
            )  # fmt: skip

        remap = {}
        for members in {id(c): c for c in chain.values()}.values():
            first = ids[min(members, key=lambda m: (start[m], ids[m]))]
            for m in members:
                if ids[m] != first:
                    remap[ids[m]] = first
        return remap


def _crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return frame[max(y1, 0) : max(y2, y1 + 1), max(x1, 0) : max(x2, x1 + 1)]
