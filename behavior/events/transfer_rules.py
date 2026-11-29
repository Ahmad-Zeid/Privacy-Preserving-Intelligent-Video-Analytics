"""Object-changes-hands indicators driven by tracks + ownership: handoff, taken by non-owner.

Contact = enough of the object's box lies inside a person's box (a 2D proxy for hand contact until
keypoint hand features and action probabilities are wired in).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from behavior.events.common import (
    Scene,
    duration_confidence,
    foot,
    inside_fraction,
    long_runs,
    make_event,
    px_per_m,
)
from contracts.schemas import Event


def _contacts(scene: Scene, overlap: float):
    """Yield (t, frame index, object id, owner id or None, set of persons touching the object)."""
    for i, (t, objs, persons) in enumerate(
        zip(scene.times, scene.objects, scene.persons, strict=True)
    ):
        owners = scene.owner_at.get(t, {})
        for oid, ob in objs.items():
            own = owners.get(oid)
            touching = {
                p for p, tr in persons.items() if inside_fraction(ob.bbox, tr.bbox) >= overlap
            }
            yield t, i, oid, (own.owner_track_id if own else None), touching


def _handoff_runs(scene: Scene, spec: dict[str, Any]) -> list[tuple[int, int, int, float, float]]:
    """(object, giver, receiver, t_start, t_end): the owner and another person touch the object
    at the same time for >= min_contact_overlap_s."""
    samples: dict[tuple[int, int, int], list[tuple[float, bool]]] = {}
    pairs_of: dict[int, set[tuple[int, int, int]]] = defaultdict(set)  # object -> its pair keys
    for t, _, oid, owner, touching in _contacts(scene, spec["contact_overlap"]):
        if owner is None:
            continue
        for other in touching - {owner}:
            pairs_of[oid].add((oid, owner, other))
        for key in pairs_of[oid]:
            _, giver, recv = key
            if giver == owner:  # once seen, a pair gets a sample every frame, so a stop ends it
                samples.setdefault(key, []).append((t, giver in touching and recv in touching))
    return [
        (oid, giver, recv, a, b)
        for (oid, giver, recv), s in samples.items()
        for a, b in long_runs(s, spec["min_contact_overlap_s"], scene.max_gap_s)
    ]


def handoff(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s = spec["min_contact_overlap_s"]
    return [
        make_event(
            scene,
            "handoff",
            a,
            b,
            persons=[giver, recv],
            objects=[oid],
            confidence=duration_confidence(b - a, min_s),
            rule="owner_and_other_person_touch_object_together",
            values={
                "giver": giver,
                "receiver": recv,
                "contact_s": round(b - a, 2),
                "min_contact_overlap_s": min_s,
                "contact_overlap": spec["contact_overlap"],
            },
        )
        for oid, giver, recv, a, b in _handoff_runs(scene, spec)
    ]


def taken_by_non_owner(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    """A non-owner touches the object without the owner touching it, for >= the minimum time, and
    the object moves at least `min_object_motion_m` meanwhile. Skipped when that person earlier
    received the object in a handoff."""
    min_s, h_m = spec["min_contact_and_comotion_s"], scene.cfg["person_height_m"]
    handoff_spec = {
        **scene.indicators.get("handoff", {}),
        "contact_overlap": spec["contact_overlap"],
    }
    received = defaultdict(list)  # (object, receiver) -> handoff end times
    if "min_contact_overlap_s" in handoff_spec:
        for oid, _, recv, _, b in _handoff_runs(scene, handoff_spec):
            received[(oid, recv)].append(b)

    samples: dict[tuple[int, int, int], list[tuple[float, bool]]] = defaultdict(list)
    for t, _, oid, owner, touching in _contacts(scene, spec["contact_overlap"]):
        if owner is None:
            continue
        for p in scene.persons[scene.index[t]]:
            if p == owner:
                continue
            key = (oid, owner, p)
            if p in touching or key in samples:
                samples[key].append((t, p in touching and owner not in touching))

    events = []
    for (oid, owner, taker), s in samples.items():
        for a, b in long_runs(s, min_s, scene.max_gap_s):
            if any(end <= b for end in received[(oid, taker)]):
                continue
            box_a, box_b = scene.object_box(oid, a), scene.object_box(oid, b)
            taker_box = scene.persons[scene.index[a]][taker].bbox
            moved = float(np.linalg.norm(foot(box_b) - foot(box_a))) / px_per_m(taker_box, h_m)
            if moved < spec["min_object_motion_m"]:
                continue
            events.append(
                make_event(
                    scene,
                    "taken_by_non_owner",
                    a,
                    b,
                    persons=[taker, owner],
                    objects=[oid],
                    confidence=duration_confidence(b - a, min_s),
                    rule="non_owner_contact_and_comotion_without_owner_or_handoff",
                    values={
                        "owner": owner,
                        "taker": taker,
                        "contact_s": round(b - a, 2),
                        "object_moved_m": round(moved, 2),
                        "min_contact_and_comotion_s": min_s,
                        "min_object_motion_m": spec["min_object_motion_m"],
                    },
                )
            )
    return events
