"""PLACEHOLDER event rule for the skeleton: `abandoned_object` only.

Fires once per continuous stretch in which a bag's ownership state is "abandoned" (owner more than
`owner_distance_m` away or out of view, bag still, for at least `min_duration_s`). Team 2 replaces
this with the full config-driven event engine.
"""

from __future__ import annotations

from typing import Any

from contracts.schemas import Event, Evidence, OwnershipFrame

TYPE = "abandoned_object"


def abandoned_events(ownership: list[OwnershipFrame], indicators: dict[str, Any]) -> list[Event]:
    spec = indicators[TYPE]
    if not spec["enabled"] or not ownership:
        return []
    min_s = spec["min_duration_s"]
    open_runs: dict[int, dict] = {}  # bag id -> {owner, first_t, last_t}
    closed: list[tuple[int, dict]] = []

    for fr in ownership:
        abandoned_now = set()
        for o in fr.objects:
            if o.state != "abandoned":
                continue
            abandoned_now.add(o.object_track_id)
            run = open_runs.setdefault(
                o.object_track_id, {"owner": o.owner_track_id, "first_t": fr.t}
            )
            run["last_t"] = fr.t
        # A bag present but no longer abandoned closes its run. (A bag missing from a frame keeps it
        # open: detections flicker.)
        present = {o.object_track_id for o in fr.objects}
        for bag in [b for b in open_runs if b in present and b not in abandoned_now]:
            closed.append((bag, open_runs.pop(bag)))
    closed.extend(open_runs.items())

    video_id = ownership[0].video_id
    events = []
    for bag, run in sorted(closed, key=lambda r: r[1]["first_t"]):
        t_start = max(0.0, run["first_t"] - min_s)  # the owner left min_s before state flipped
        duration = run["last_t"] - t_start
        events.append(
            Event(
                event_id=f"{video_id}-{TYPE}-{bag}-{t_start:.1f}",
                video_id=video_id,
                type=TYPE,
                t_start=round(t_start, 2),
                t_end=round(run["last_t"], 2),
                persons=[run["owner"]] if run["owner"] is not None else [],
                objects=[bag],
                confidence=round(min(1.0, duration / (2 * min_s)), 2),  # longer = surer
                evidence=Evidence(
                    rule="owner_away_or_out_of_view_and_object_still_for_min_duration",
                    values={
                        "duration_s": round(duration, 1),
                        "min_duration_s": min_s,
                        "owner_distance_m_threshold": spec["owner_distance_m"],
                        "ownership_rule": "nearest_person_at_first_sighting (placeholder)",
                    },
                ),
            )
        )
    return events
