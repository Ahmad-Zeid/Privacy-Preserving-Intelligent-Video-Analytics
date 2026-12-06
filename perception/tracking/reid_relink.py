"""Appearance re-linking on top of ByteTrack (P4): give a lost person back their old ID.

ByteTrack links boxes by position only. When a person is hidden for longer than its memory
(`lost_track_seconds`), they come back with a NEW id, which breaks ownership. This step keeps an
appearance vector (re-ID embedding of the head-blurred crop) for every person id. When ByteTrack
starts a new id, its crop is compared with ids that ByteTrack has given up on (unseen for longer
than its own memory, `min_lost_seconds`) and that disappeared at most `max_lost_seconds` ago; if the
best cosine similarity is at least `similarity_threshold`, the new id is mapped to the old one.
Waiting until ByteTrack gives up matters: otherwise ByteTrack can bring the old id back while the
new person already carries it, and two people share one id.

Only sees head-blurred frames: run.py calls it after the blur, like every other downstream model.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class ReidRelinker:
    def __init__(self, cfg: dict[str, Any], fps: float, min_lost_seconds: float, embedder=None):
        """`min_lost_seconds`: ByteTrack's `lost_track_seconds`. `embedder`: anything with
        `embed(list of BGR crops) -> (N, D)` unit vectors."""
        if embedder is None:
            from perception.reid.dinov2 import DINOv2Embedder

            embedder = DINOv2Embedder(name=cfg["model"], image_size=tuple(cfg["image_size"]))
        self.embedder = embedder
        self.classes = set(cfg["classes"])
        self.threshold = cfg["similarity_threshold"]
        self.min_lost_frames = round(min_lost_seconds * fps)
        self.max_lost_frames = round(cfg["max_lost_seconds"] * fps)
        self.update_every = cfg["update_every_frames"]
        self.momentum = cfg["momentum"]
        self.min_height = cfg["min_box_height_px"]
        self.frame_no = 0
        self.remap: dict[int, int] = {}  # ByteTrack id -> id written to tracks.jsonl
        self.gallery: dict[int, np.ndarray] = {}  # written id -> appearance (unit vector)
        self.last_seen: dict[int, int] = {}  # written id -> frame number
        self.links: list[dict] = []  # every re-link made, for inspection

    def _update(self, pid: int, feat: np.ndarray) -> None:
        old = self.gallery.get(pid)
        f = feat if old is None else self.momentum * old + (1 - self.momentum) * feat
        self.gallery[pid] = f / max(np.linalg.norm(f), 1e-12)

    def __call__(self, tracked, frame: np.ndarray):
        """Rewrite `tracked.tracker_id` in place for the configured classes; return `tracked`."""
        self.frame_no += 1
        if tracked is None or len(tracked) == 0:
            return tracked
        ids = tracked.tracker_id.copy()
        sel = np.isin(tracked.data["cls"], list(self.classes))
        new_rows = [i for i in np.flatnonzero(sel) if int(ids[i]) not in self.remap]
        refresh = self.frame_no % self.update_every == 0
        rows = np.flatnonzero(sel) if refresh else np.array(new_rows, dtype=int)
        rows = [i for i in rows if tracked.xyxy[i, 3] - tracked.xyxy[i, 1] >= self.min_height]
        crops = [_crop(frame, tracked.xyxy[i]) for i in rows]
        feats = dict(zip(rows, self.embedder.embed(crops), strict=True)) if rows else {}

        active = {self.remap[int(t)] for t in ids[sel] if int(t) in self.remap}
        lost = [
            p
            for p, seen in self.last_seen.items()
            if p not in active
            and p in self.gallery
            and self.min_lost_frames < self.frame_no - seen <= self.max_lost_frames
        ]
        for i in new_rows:
            raw, target = int(ids[i]), int(ids[i])
            if i in feats and lost:
                sims = np.array([float(self.gallery[p] @ feats[i]) for p in lost])
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold:
                    target = lost.pop(best)  # one lost person can be claimed only once
                    self.links.append(
                        {"frame": self.frame_no, "new": raw, "old": target, "sim": sims[best]}
                    )
            self.remap[raw] = target

        used = set()
        for i in np.flatnonzero(sel):
            raw = int(ids[i])
            pid = self.remap[raw]
            if pid in used:  # safety net: never two people with one id in the same frame
                pid = self.remap[raw] = raw
            used.add(pid)
            ids[i] = pid
            self.last_seen[pid] = self.frame_no
            if i in feats:
                self._update(pid, feats[i])
        tracked.tracker_id = ids
        return tracked


def _crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return frame[max(y1, 0) : max(y2, y1 + 1), max(x1, 0) : max(x2, x1 + 1)]
