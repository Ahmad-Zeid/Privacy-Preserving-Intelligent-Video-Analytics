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


def same_body_merges(frames: Iterable[list[dict]], cfg: dict | None, fps: float) -> dict[int, int]:
    """{newer id: older id} for two person IDs that are one body handing over (MEVA G331, Dec 14).

    A seated man got a full box (id 3) and a partial box (id 29) for 17 s; the ids kept swapping
    between the two boxes, then 3 ended and 29 went on. His bag's owner (3) had "left", so the bag
    showed abandoned next to him. Stitching cannot join them (they overlap far longer than a
    hand-over) and the duplicate filter needs the SAME stronger body on every frame.

    A pair merges only if, over at least `min_shared_seconds` of frames where both are seen,
    the smaller box lies inside the larger (intersection / smaller area >= `min_contained`) in at
    least `min_share` of them, their non-head joints agree (median offset <= `max_distance` of the
    shorter box height, joints with score >= `min_score`, at least `min_joints`), and the older id
    ends while the newer one is still seen. Each id may pair with one other id only: a box inside
    two different people (a crowd) is never merged."""
    if not cfg:
        return {}
    import numpy as np

    def inside(a: list[float], b: list[float]) -> float:
        w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return w * h / small if small > 0 else 0.0

    def offset(a: dict, b: dict) -> float | None:
        if a.get("kpts") is None or b.get("kpts") is None:
            return None
        ka, kb = np.asarray(a["kpts"])[5:], np.asarray(b["kpts"])[5:]
        good = np.minimum(ka[:, 2], kb[:, 2]) >= cfg["min_score"]
        if good.sum() < cfg["min_joints"]:
            return None
        height = min(p["bbox"][3] - p["bbox"][1] for p in (a, b))
        return float(np.median(np.linalg.norm(ka[good, :2] - kb[good, :2], axis=1)) / height)

    first: dict[int, int] = {}
    last: dict[int, int] = {}
    shared: dict[tuple[int, int], list] = {}
    for n, tracks in enumerate(frames):
        people = [t for t in tracks if t["cls"] == "person"]
        for t in people:
            first.setdefault(t["track_id"], n)
            last[t["track_id"]] = n
        for i, a in enumerate(people):
            for b in people[i + 1 :]:
                if inside(a["bbox"], b["bbox"]) == 0.0:
                    continue
                key = tuple(sorted((a["track_id"], b["track_id"])))
                shared.setdefault(key, []).append((inside(a["bbox"], b["bbox"]), offset(a, b)))
    pairs = []
    for (a, b), rows in shared.items():
        old, new = sorted((a, b), key=lambda i: (first[i], i))
        offsets = [d for _, d in rows if d is not None]
        if (
            len(rows) >= math.ceil(cfg["min_shared_seconds"] * fps - 1e-9)
            and sum(c >= cfg["min_contained"] for c, _ in rows) >= cfg["min_share"] * len(rows)
            and len(offsets) >= cfg["min_share"] * len(rows)
            and float(np.median(offsets)) <= cfg["max_distance"]
            and last[old] < last[new]
        ):
            pairs.append((new, old))
    partners = Counter(i for pair in pairs for i in pair)
    return {new: old for new, old in pairs if partners[new] == 1 and partners[old] == 1}
