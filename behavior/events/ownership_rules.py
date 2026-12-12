"""Object-state indicators driven by ownership.jsonl + tracks: unattended, abandoned, left in zone.

Semantics (all thresholds from configs/indicators.yaml):
- unattended_object: the object has a known owner whose state is "unattended" or "abandoned" (owner
  beyond the unattended distance or out of view), NOBODY is touching it, and it stays within
  `still_max_motion_m` of where it rested, for at least `min_duration_s`. Starts at the first such
  observation and ends at the last one, so an owner returning, someone picking it up, or the object
  being moved ends it.
- abandoned_object: same, while the ownership state is "abandoned" (owner beyond the abandoned
  distance or out of view, for the ownership model's own duration). The event starts when the
  surrounding unattended period began, from the observations, not a fixed offset.
- object_left_in_zone: the base rule (unattended by default) whose resting point is inside a zone.
An object missing from the tracks for up to `defaults.max_track_gap_s` (the tracker keeps its ID
that long) does not end a still / unattended stretch; observed False ends it after `min_off_s`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from behavior.events.common import (
    Scene,
    duration_confidence,
    foot,
    make_event,
    runs,
    split_on_motion,
)
from behavior.events.common import point_in_polygon as in_poly
from behavior.events.zones import select_zones
from contracts.schemas import Event

AWAY_STATES = {"unattended", "abandoned"}


def _still_runs(
    scene: Scene, states: set[str], max_motion_m: float
) -> list[tuple[int, int | None, float, float]]:
    """(object, owner at start, t_start, t_end): owned object in `states`, untouched, still."""
    overlap = scene.defaults["contact_overlap"]
    samples: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for fr in scene.ownership:
        i = scene.index.get(fr.t)
        for o in fr.objects:
            on = (
                o.state in states
                and o.owner_track_id is not None
                and i is not None
                and not scene.touching(i, o.object_track_id, overlap)
            )
            samples[o.object_track_id].append((fr.t, on))
    out = []
    for obj, s in samples.items():
        for run in runs(s, scene.max_track_gap_s, scene.min_off_s):
            for a, b in split_on_motion(scene, obj, run, max_motion_m):
                out.append((obj, scene.owner(obj, a), a, b))
    return out


def unattended_runs(
    scene: Scene, spec: dict[str, Any]
) -> list[tuple[int, int | None, float, float]]:
    min_s = spec["min_duration_s"]
    still = _still_runs(scene, AWAY_STATES, spec["still_max_motion_m"])
    return [r for r in still if r[3] - r[2] >= min_s - 1e-9]


def unattended_object(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s = spec["min_duration_s"]
    return [
        make_event(
            scene,
            "unattended_object",
            a,
            b,
            persons=[own] if own is not None else [],
            objects=[obj],
            confidence=duration_confidence(b - a, min_s),
            rule="owned_object_untouched_still_owner_away_for_min_duration",
            values={
                "duration_s": round(b - a, 1),
                "min_duration_s": min_s,
                "owner_distance_m_threshold": spec["owner_distance_m"],
                "still_max_motion_m": spec["still_max_motion_m"],
            },
        )
        for obj, own, a, b in unattended_runs(scene, spec)
    ]


def abandoned_object(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s, motion = spec["min_duration_s"], spec["still_max_motion_m"]
    away = _still_runs(scene, AWAY_STATES, motion)
    events = []
    for obj, own, a, b in _still_runs(scene, {"abandoned"}, motion):
        # Start = beginning of the unattended stretch this abandonment belongs to.
        start = next((ra for o, _, ra, rb in away if o == obj and ra <= a <= rb), a)
        owner = scene.owner(obj, start)
        owner = own if owner is None else owner
        events.append(
            make_event(
                scene,
                "abandoned_object",
                start,
                b,
                persons=[owner] if owner is not None else [],
                objects=[obj],
                confidence=duration_confidence(b - start, min_s),
                rule="ownership_state_abandoned_untouched_still",
                values={
                    "duration_s": round(b - start, 1),
                    "abandoned_state_from_s": round(a, 2),
                    "min_duration_s": min_s,
                    "owner_distance_m_threshold": spec["owner_distance_m"],
                    "still_max_motion_m": motion,
                },
            )
        )
    return events


def object_left_in_zone(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    """The base rule (unattended by default), kept only when the object rests inside a zone."""
    zones = select_zones(spec, scene.zones)
    if not zones:
        return []
    base_name = spec.get("base_rule", "unattended_object")
    base = scene.indicators[base_name]
    events = []
    for obj, own, a, b in unattended_runs(scene, base):
        box = scene.object_box(obj, a)
        if box is None:
            continue
        for z in zones:
            if in_poly(foot(box), z.polygon):
                events.append(
                    make_event(
                        scene,
                        "object_left_in_zone",
                        a,
                        b,
                        persons=[own] if own is not None else [],
                        objects=[obj],
                        zone=z.name,
                        confidence=duration_confidence(b - a, base["min_duration_s"]),
                        rule="base_rule_with_resting_point_inside_zone",
                        values={
                            "base_rule": base_name,
                            "zone_kind": z.kind,
                            "duration_s": round(b - a, 1),
                            "min_duration_s": base["min_duration_s"],
                        },
                    )
                )
    return events
