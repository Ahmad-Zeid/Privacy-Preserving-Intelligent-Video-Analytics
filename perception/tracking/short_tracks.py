"""Drop "ghost" tracks: an id seen for less than `tracking.min_track_seconds` in the whole clip.

Why (MEVA G331, Dec 12): while a woman bent down to put her bag down, the detector drew a second,
partial box on her for 0.2 s. ByteTrack gave it its own id (28), seen in one sampled frame. The
ownership model then made that one-frame "person" the bag's owner: since 28 never came back, the bag
was reported unattended/abandoned under the wrong owner. A real person on screen for under half a
second cannot matter to any event (the shortest event timer is 10 s), so such ids are removed from
tracks.jsonl. Runs after stitching, so a person cut in short pieces that stitching joins is kept.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable


def short_track_ids(
    sightings: Iterable[tuple[int, str]],
    min_track_seconds: dict[str, float] | None,
    groups: dict[str, list[str]],
    fps: float,
) -> set[int]:
    """Ids whose group has a minimum duration and that were seen in fewer sampled frames than it.

    `sightings`: one (track id, class name) per track per sampled frame, after stitching.
    `min_track_seconds`: {group: seconds}, e.g. {"person": 0.5}; groups not named are kept whole.
    `groups`: tracking.groups ({group: [class names]}); `fps`: sampled frames per second."""
    if not min_track_seconds:
        return set()
    group_of = {c: g for g, classes in groups.items() for c in classes}
    counts: Counter[int] = Counter()
    group_by_id: dict[int, str] = {}
    for track_id, cls in sightings:
        counts[track_id] += 1
        group_by_id.setdefault(track_id, group_of.get(cls, cls))
    need = {g: math.ceil(s * fps - 1e-9) for g, s in min_track_seconds.items()}
    return {i for i, n in counts.items() if n < need.get(group_by_id[i], 0)}


def duplicate_person_ids(frames: Iterable[list[dict]], cfg: dict | None) -> set[int]:
    """A weaker ID must duplicate the SAME stronger body pose on every single sighting.

    A partial person box can survive the duration filter and steal a bag. One independent
    sighting, missing pose or tie is enough to keep the ID. Ignore all five COCO head points.
    """
    if not cfg:
        return set()
    import numpy as np

    candidates: dict[int, set[int]] = {}
    for tracks in frames:
        people = [t for t in tracks if t["cls"] == "person"]
        for t in people:
            tid = t["track_id"]
            if tid in candidates and not candidates[tid]:
                continue
            matches = set()
            for other in people:
                oid = other["track_id"]
                if other["score"] <= t["score"] or (
                    tid in candidates and oid not in candidates[tid]
                ):
                    continue
                if t.get("kpts") is None or other.get("kpts") is None:
                    continue
                a, b = np.asarray(t["kpts"])[5:], np.asarray(other["kpts"])[5:]
                good = np.minimum(a[:, 2], b[:, 2]) >= cfg["min_score"]
                if good.sum() < cfg["min_joints"]:
                    continue
                height = min(p["bbox"][3] - p["bbox"][1] for p in (t, other))
                distances = np.linalg.norm(a[good, :2] - b[good, :2], axis=1)
                if np.median(distances) <= height * cfg["max_distance"]:
                    matches.add(oid)
            candidates[tid] = matches
    return {tid for tid, matches in candidates.items() if matches}
