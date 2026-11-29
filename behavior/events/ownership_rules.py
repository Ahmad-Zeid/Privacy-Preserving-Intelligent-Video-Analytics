"""Object-state indicators driven by ownership.jsonl: unattended, abandoned, left in zone."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from behavior.events.abandoned import abandoned_events
from behavior.events.common import Scene, duration_confidence, foot, long_runs, make_event
from behavior.events.common import point_in_polygon as in_poly
from behavior.events.zones import select_zones
from contracts.schemas import Event

AWAY_STATES = {"unattended", "abandoned"}


def _away_runs(scene: Scene, min_s: float) -> list[tuple[int, int | None, float, float]]:
    """(object, owner, t_start, t_end) for every stretch where an owned object is unattended or
    abandoned (owner beyond the unattended distance or out of view) for at least `min_s`."""
    samples: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    owner: dict[int, int | None] = {}
    for fr in scene.ownership:
        for o in fr.objects:
            away = o.state in AWAY_STATES and o.owner_track_id is not None
            samples[o.object_track_id].append((fr.t, away))
            if away:
                owner.setdefault(o.object_track_id, o.owner_track_id)
    return [
        (obj, owner.get(obj), a, b)
        for obj, s in samples.items()
        for a, b in long_runs(s, min_s, scene.max_gap_s)
    ]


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
            rule="owner_beyond_distance_or_out_of_view_for_min_duration",
            values={
                "duration_s": round(b - a, 1),
                "min_duration_s": min_s,
                "owner_distance_m_threshold": spec["owner_distance_m"],
            },
        )
        for obj, own, a, b in _away_runs(scene, min_s)
    ]


def abandoned_object(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    return abandoned_events(scene.ownership, {"abandoned_object": spec})


def object_left_in_zone(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    """The base rule (unattended by default), kept only when the object rests inside a zone."""
    zones = select_zones(spec, scene.zones)
    if not zones:
        return []
    base = scene.indicators[spec.get("base_rule", "unattended_object")]
    min_s = base["min_duration_s"]
    events = []
    for obj, own, a, b in _away_runs(scene, min_s):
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
                        confidence=duration_confidence(b - a, min_s),
                        rule="base_rule_with_object_inside_zone",
                        values={
                            "base_rule": spec.get("base_rule", "unattended_object"),
                            "zone_kind": z.kind,
                            "duration_s": round(b - a, 1),
                            "min_duration_s": min_s,
                        },
                    )
                )
    return events
