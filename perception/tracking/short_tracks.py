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
