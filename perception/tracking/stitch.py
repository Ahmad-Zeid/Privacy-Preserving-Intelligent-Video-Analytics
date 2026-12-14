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
   - they are never on screen at the same time (one person cannot be in two places; an overlap of
     at most `max_overlap_seconds` is allowed only for overlapping boxes), and B starts at most
     `max_gap_seconds` after A ends;
   - cosine similarity(A, B) >= `min_similarity`; and
   - similarity(A, B) beats, by at least `min_margin`, how alike A and B each look to someone they
     surely are not: any tracklet on screen at the same time as them, in this same video. In a
     crowd where blurred strangers look alike (MEVA G423: up to 0.90), that bar rises by itself.
   If A matches both B and C, and B also matches C, try A-B and B-C before the shortcut A-C.
   Otherwise take the strongest match first. A tracklet gets at most one successor and one
   predecessor, and two chains are joined only if no piece of one overlaps a piece of the other.
3. Every tracklet in a chain takes the chain's first id.

Before step 2, with `split.enabled`, a tracklet is cut where its look changes (`_split`): ByteTrack
matches boxes by position only, so when two people cross or one hides behind a pillar the id can
jump from one person to the other (MEVA G506: id 165 went from a man crouching behind a pillar to a
man in a red shirt walking past). Such a tracklet holds two people; it makes step 2 refuse correct
joins (it is "on screen together" with both). The cut point is where the mean embedding of the
`window` samples before and the `window` after are least alike, if below `split.min_similarity`.

`near` adds a second kind of join for a piece B that starts within `near.max_gap_seconds` of A's
end, its feet within `near.max_distance` box heights of A's last feet: the tracker lost someone who
never left (they sat down, a pillar cut their box; MEVA G506: 37 of 154 ids started like that).
Where B appears already rules out most strangers, so the look only has to agree loosely
(`near.min_similarity`) and the stranger margin is not needed. These joins are tried first.
The pieces then go through step 2 like any tracklet, so a cut through one person (a bad crop, a
pose change) is joined back when the two sides still look alike. `relabel(id, frame)` gives the id
to write for a sighting.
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
    samples: list = field(default_factory=list, repr=False)  # (frame, embedding, at edge, box)
    boxes: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    first_box: np.ndarray | None = field(default=None, repr=False)
    last_box: np.ndarray | None = field(default=None, repr=False)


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
        self.overlap = round(cfg.get("max_overlap_seconds", 0.0) * fps)  # frames
        self.every = cfg["sample_every_frames"]
        self.edge = cfg["edge_margin_px"]
        self.min_good = cfg["min_good_crops"]
        self.frame_no = 0
        self.max_id = -1
        self.tracklets: dict[int, Tracklet] = {}
        self.links: list[dict] = []  # every join made, for inspection
        split = cfg.get("split") or {}
        self.split_on = bool(split.get("enabled"))
        self.split_window = split.get("window", 6)
        self.split_min_sim = split.get("min_similarity", 0.4)
        self.splits: dict[int, list[tuple[int, int]]] = {}  # id: [(first frame, piece id)]
        self.cuts: list[dict] = []  # every cut made, for inspection
        self.remap: dict[int, int] = {}
        near = cfg.get("near") or {}
        self.near_on = bool(near.get("enabled"))
        self.near_gap = round(near.get("max_gap_seconds", 0.0) * fps)
        self.near_dist = near.get("max_distance", 0.0)
        self.near_sim = near.get("min_similarity", 1.0)

    def observe(self, tracked, frame: np.ndarray) -> None:
        """Call once per sampled frame, after the tracker, with the head-blurred frame."""
        self.frame_no += 1
        if tracked is None or len(tracked) == 0:
            return
        # Split pieces must not reuse a bag ID, even if the bag disappeared long ago.
        self.max_id = max(self.max_id, int(tracked.tracker_id.max()))
        h, w = frame.shape[:2]
        rows, crops, at_edge, boxes = [], [], [], []
        for i in np.flatnonzero(np.isin(tracked.data["cls"], list(self.classes))):
            tid = int(tracked.tracker_id[i])
            t = self.tracklets.setdefault(tid, Tracklet(self.frame_no, self.frame_no))
            t.end = self.frame_no
            t.sightings += 1
            if t.first_box is None:
                t.first_box = tracked.xyxy[i].copy()
            t.last_box = tracked.xyxy[i].copy()
            t.boxes[self.frame_no] = t.last_box
            x1, y1, x2, y2 = tracked.xyxy[i]
            if (t.sightings - 1) % self.every or y2 - y1 < self.min_height:
                continue
            rows.append(tid)
            crops.append(_crop(frame, tracked.xyxy[i]))
            e = self.edge
            at_edge.append(x1 < e or y1 < e or x2 > w - e or y2 > h - e)
            boxes.append(tracked.xyxy[i].copy())
        if not rows:
            return
        feats = self.embedder.embed(crops)
        for tid, f, edge, box in zip(rows, feats, at_edge, boxes, strict=True):
            t = self.tracklets[tid]
            if self.split_on:
                t.samples.append((self.frame_no, f, edge, box))
            t.any_sum = f if t.any_sum is None else t.any_sum + f
            t.any_n += 1
            if not edge:
                t.good_sum = f if t.good_sum is None else t.good_sum + f
                t.good_n += 1

    def solve(self) -> dict[int, int]:
        """Return {track id: id to write} for every id that changes (empty dict: no joins).
        With splitting on, keys are piece ids: write `relabel(id, frame)` instead."""
        if self.split_on:
            self._split()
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
        # on screen together for more than `overlap` frames (a shorter overlap is a hand-over: for a
        # frame or two ByteTrack can show the old and the new id of one person)
        shared = np.minimum(end[:, None], end[None, :]) - np.maximum(start[:, None], start[None, :])
        together = shared + 1 > self.overlap
        # A short overlap is not a hand-over if the boxes are in different places.
        # Mark these pairs as strangers too, including across a chain of joins.
        for a, b in zip(*np.triu((shared >= 0) & ~together, k=1).nonzero(), strict=True):
            left, right = T[ids[a]], T[ids[b]]
            if not _handover(left, right):
                together[a, b] = together[b, a] = True
        np.fill_diagonal(together, False)
        # how alike each tracklet looks to the people it surely is not (on screen at the same time)
        stranger = np.where(together, sim, -np.inf).max(axis=1)
        stranger = np.where(np.isfinite(stranger), stranger, 0.0)

        cands = []
        for a in range(len(ids)):
            for b in range(len(ids)):
                gap = start[b] - end[a]  # < 1: they share 1 - gap frames
                if not -self.overlap < gap <= self.max_gap:
                    continue
                if start[a] >= start[b] or end[a] >= end[b]:
                    continue
                s = float(sim[a, b])
                bar = max(stranger[a], stranger[b])
                if s >= self.min_similarity and s - bar >= self.min_margin:
                    cands.append((s, a, b, float(bar), "look"))
                elif self.near_on and s >= self.near_sim:
                    left, right = T[ids[a]], T[ids[b]]
                    if not _near(left.last_box, right.first_box, self.near_dist):
                        continue
                    if gap <= self.near_gap:
                        cands.append((s, a, b, float(bar), "place"))
                    elif s >= self.min_similarity and self._agree(left, right, F, a, b):
                        cands.append((s, a, b, float(bar), "views"))

        chain = {a: [a] for a in range(len(ids))}  # member indices, shared list per chain
        has_next, has_prev = set(), set()
        for s, a, b, bar, why in _join_order(cands):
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
                 "gap_frames": gap, "by": why}
            )  # fmt: skip

        remap = {}
        for members in {id(c): c for c in chain.values()}.values():
            first = ids[min(members, key=lambda m: (start[m], ids[m]))]
            for m in members:
                if ids[m] != first:
                    remap[ids[m]] = first
        self.remap = remap
        return remap

    def _agree(self, left, right, features, a, b) -> bool:
        """Long gap at the same spot. Require independent, reciprocal matches in both halves.

        A similar bystander can block the whole-track margin. Only rescue the pair if every
        early/late view prefers BOTH views of its partner to every other track in the clip.
        Ties, edge crops, short pieces and inconsistent views give no extra evidence.
        """
        views = []
        for t in (left, right):
            good = [f for _, f, edge, _ in t.samples if not edge]
            if len(good) < 2 * self.split_window:
                return False
            for half in np.array_split(good, 2):
                mean = half.mean(axis=0)
                views.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
        v = np.stack(views)
        scores = v[:2] @ v[2:].T
        weakest = np.concatenate([scores.min(axis=1), scores.min(axis=0)])
        competitors = v @ features.T
        competitors[:, [a, b]] = -np.inf
        rival = competitors.max(axis=1)
        return bool(
            (weakest >= self.min_similarity).all()
            and (weakest > rival).all()
            and not np.isclose(weakest, rival).any()
        )

    def relabel(self, track_id: int, frame: int) -> int:
        """Id to write for `track_id` seen at sampled frame `frame` (1 = first), after `solve()`."""
        piece = track_id
        for first, pid in self.splits.get(track_id, ()):
            if frame >= first:
                piece = pid
        return self.remap.get(piece, piece)

    def _split(self) -> None:
        """Cut tracklets where their look changes; each piece gets a new, unused id."""
        w, T = self.split_window, self.tracklets
        next_id = self.max_id + 1
        for tid in sorted(T):
            todo = [T[tid].samples]
            pieces = []
            while todo:
                smp = todo.pop()
                cut = _cut_point(smp, w, self.split_min_sim)
                if cut is None:
                    pieces.append(smp)
                    continue
                sim = round(cut_sim(smp, cut, w), 3)
                self.cuts.append({"id": tid, "frame": smp[cut][0], "sim": sim})
                todo += [smp[cut:], smp[:cut]]
            if len(pieces) < 2:
                continue
            pieces.sort(key=lambda p: p[0][0])
            orig = T[tid]
            bounds = [p[0][0] for p in pieces[1:]] + [orig.end + 1]
            self.splits[tid] = []
            for k, (p, nxt) in enumerate(zip(pieces, bounds, strict=True)):
                start = orig.start if k == 0 else p[0][0]
                t = Tracklet(start, nxt - 1, samples=p)
                t.boxes = {f: orig.boxes[f] for f in range(start, nxt) if f in orig.boxes}
                t.end = max(t.boxes)
                t.first_box, t.last_box = t.boxes[start], t.boxes[t.end]
                for _, f, edge, _ in p:
                    t.any_sum = f if t.any_sum is None else t.any_sum + f
                    t.any_n += 1
                    if not edge:
                        t.good_sum = f if t.good_sum is None else t.good_sum + f
                        t.good_n += 1
                if k == 0:
                    T[tid] = t
                else:
                    T[next_id] = t
                    self.splits[tid].append((start, next_id))
                    next_id += 1


def _handover(a: Tracklet, b: Tracklet) -> bool:
    """Require positive box intersection whenever both IDs are actually visible."""
    for frame in range(max(a.start, b.start), min(a.end, b.end) + 1):
        if frame in a.boxes and frame in b.boxes:
            x, y = a.boxes[frame], b.boxes[frame]
            if (np.minimum(x[2:], y[2:]) <= np.maximum(x[:2], y[:2])).any():
                return False
    return True


def _join_order(candidates):
    """Keep a strong first-to-last match from stranding a valid middle appearance."""
    successors, predecessors = {}, {}
    for _, a, b, _, _ in candidates:
        successors.setdefault(a, set()).add(b)
        predecessors.setdefault(b, set()).add(a)

    def priority(candidate):
        similarity, a, b, _, reason = candidate
        shortcut = not successors[a].isdisjoint(predecessors[b])
        return shortcut, reason != "place", reason == "views", -similarity, a, b

    return sorted(candidates, key=priority)


def cut_sim(samples, i: int, w: int) -> float:
    a = np.mean([s[1] for s in samples[i - w : i]], axis=0)
    b = np.mean([s[1] for s in samples[i : i + w]], axis=0)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _near(a, b, max_dist: float) -> bool:
    """Box b starts within `max_dist` box heights of where box a ended (feet to feet)."""
    if a is None or b is None:
        return False
    h = max(a[3] - a[1], b[3] - b[1], 1.0)
    feet = np.array([(a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, a[3] - b[3]])
    return float(np.linalg.norm(feet)) / h <= max_dist


def _cut_point(samples, w: int, min_sim: float) -> int | None:
    """Index where the `w` samples before and after are least alike, if below `min_sim`."""
    if len(samples) < 2 * w:
        return None
    best = min(range(w, len(samples) - w + 1), key=lambda i: cut_sim(samples, i, w))
    return best if cut_sim(samples, best, w) < min_sim else None


def _crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return frame[max(y1, 0) : max(y2, y1 + 1), max(x1, 0) : max(x2, x1 + 1)]
