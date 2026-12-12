"""Person-in-zone indicators driven by tracks + zone polygons: restricted-zone entry, loitering."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from behavior.events.common import Scene, duration_confidence, foot, long_runs, make_event
from behavior.events.common import point_in_polygon as in_poly
from behavior.events.zones import Zone, select_zones
from contracts.schemas import Event


def _presence_runs(
    scene: Scene, zones: list[Zone], min_s: float
) -> list[tuple[int, Zone, float, float, float]]:
    """(person, zone, t_start, t_end, mean detection score) for each stay of >= min_s. A person's
    track missing for up to `defaults.max_track_gap_s` does not end the stay."""
    samples: dict[tuple[int, str], list[tuple[float, bool]]] = defaultdict(list)
    scores: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)
    for t, persons in zip(scene.times, scene.persons, strict=True):
        for pid, tr in persons.items():
            pt = foot(tr.bbox)
            for z in zones:
                inside = in_poly(pt, z.polygon)
                samples[(pid, z.name)].append((t, inside))
                if inside:
                    scores[(pid, z.name)].append((t, tr.score))
    by_name = {z.name: z for z in zones}
    out = []
    for (pid, zname), s in samples.items():
        for a, b in long_runs(s, min_s, scene.max_track_gap_s, scene.min_off_s):
            sc = [v for t, v in scores[(pid, zname)] if a <= t <= b]
            out.append((pid, by_name[zname], a, b, float(np.mean(sc)) if sc else 0.0))
    return out


def restricted_zone_entry(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    """Fires on entry; the event lasts until the person leaves the zone (a re-entry after more than
    `min_off_s` seen outside, or `max_track_gap_s` unseen, is a new event). `entry_observed` is
    False when the person was already inside at their first observation, so the crossing itself
    was not seen."""
    zones = select_zones(spec, scene.zones)
    return [
        make_event(
            scene,
            "restricted_zone_entry",
            a,
            b,
            persons=[pid],
            zone=z.name,
            confidence=round(score, 2),
            rule="foot_point_in_polygon",
            values={
                "zone_kind": z.kind,
                "time_inside_s": round(b - a, 1),
                "entry_observed": a > scene.first_seen.get(pid, a),
            },
        )
        for pid, z, a, b, score in _presence_runs(scene, zones, 0.0)
    ]


def loitering(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s = spec["min_duration_s"]
    zones = select_zones(spec, scene.zones)
    return [
        make_event(
            scene,
            "loitering",
            a,
            b,
            persons=[pid],
            zone=z.name,
            confidence=duration_confidence(b - a, min_s),
            rule="foot_point_in_zone_for_min_duration",
            values={"zone_kind": z.kind, "duration_s": round(b - a, 1), "min_duration_s": min_s},
        )
        for pid, z, a, b, _ in _presence_runs(scene, zones, min_s)
    ]
