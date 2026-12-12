"""Object-changes-hands indicators: handoff and taken by non-owner.

Contact = enough of the object's box lies inside a person's box (`contact_overlap`), a 2D proxy for
hand contact. For each person P's continuous contact with an object, the reference owner is the
owner recorded *before* that contact began (the latest owner != P), so an ownership model that
switches the owner to P on pickup cannot hide who held the object before.

Interactions are classified as:
- pickup by the current owner: P is the reference owner -> no event;
- handoff: the reference owner A and P touch the object together for >= `min_contact_overlap_s`,
  AND the transfer is confirmed within `confirm_window_s` after that overlap, either by the
  ownership changing to P or by P moving the object >= `min_object_motion_m` while A no longer
  touches it;
- taken_by_non_owner: P touches the object without A touching it for >=
  `min_contact_and_comotion_s` and moves it >= `min_object_motion_m`, with no confirmed handoff from
  A to P before, and without the object's owner at that moment (if not P) touching it too: a
  passer-by whose box covers a bag its new owner carries away after a handoff takes nothing;
- anything else (joint contact without confirmation, brief touches, unknown owner) is uncertain and
  produces no event.
One exchange gives one handoff: when several people qualify as receivers of the same object from the
same giver at overlapping times (bystanders whose boxes also cover the object), the receiver is the
one the ownership model switched to, else the one holding the larger share of the object's box
after the joint contact; the others are listed as `other_candidates` and are not reported as
taken_by_non_owner for that exchange. Contact and joint-contact stretches tolerate dips shorter than
`defaults.min_off_s`.
These are visual descriptions only: the engine cannot tell consent, theft or intent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from behavior.events.common import (
    Scene,
    duration_confidence,
    foot,
    inside_fraction,
    long_runs,
    make_event,
    runs,
)
from contracts.schemas import Event


def _object_ids(scene: Scene) -> list[int]:
    return sorted({oid for objs in scene.objects for oid in objs})


def _ref_owner(scene: Scene, oid: int, person: int, t: float) -> int | None:
    """Latest recorded owner of `oid` that is not `person`, at or before time t."""
    for tt in reversed([x for x in scene.times if x <= t]):
        o = scene.owner(oid, tt)
        if o is not None and o != person:
            return o
    return None


def _moved_m(scene: Scene, oid: int, t_a: float, t_b: float) -> float:
    ia, ib = scene.index[t_a], scene.index[t_b]
    a, b = scene.objects[ia].get(oid), scene.objects[ib].get(oid)
    if a is None or b is None:
        return 0.0
    scale = scene.px_per_m_near(ia, foot(a.bbox))
    return float(np.linalg.norm(foot(b.bbox) - foot(a.bbox))) / scale if scale else 0.0


def _contact_runs(scene: Scene, oid: int, overlap: float) -> list[tuple[int, float, float]]:
    """(person, t_start, t_end) for every continuous contact of a person with the object."""
    samples: dict[int, list[tuple[float, bool]]] = {}
    for i, t in enumerate(scene.times):
        if oid not in scene.objects[i]:
            continue
        touching = scene.touching(i, oid, overlap)
        for p in touching:
            samples.setdefault(p, [])
        for p, s in samples.items():
            s.append((t, p in touching))
    return [
        (p, a, b) for p, s in samples.items() for a, b in runs(s, scene.max_gap_s, scene.min_off_s)
    ]


def _samples_in(scene: Scene, oid: int, t_a: float, t_b: float, cond) -> list[tuple[float, bool]]:
    return [
        (t, cond(i))
        for i, t in enumerate(scene.times)
        if t_a <= t <= t_b and oid in scene.objects[i]
    ]


def _hold(scene: Scene, oid: int, p: int, t_a: float, t_b: float) -> float:
    """Mean share of the object's box inside person p's box over [t_a, t_b] (0 when absent)."""
    vals = [
        inside_fraction(scene.objects[i][oid].bbox, scene.persons[i][p].bbox)
        if p in scene.persons[i]
        else 0.0
        for i, t in enumerate(scene.times)
        if t_a <= t <= t_b and oid in scene.objects[i]
    ]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _one_per_exchange(scene: Scene, cands: list[dict], win: float) -> list[dict]:
    """Keep one receiver per exchange (same object and giver, overlapping times); see module doc."""
    out: list[dict] = []
    groups: list[list[dict]] = []
    for c in sorted(cands, key=lambda c: (c["object"], c["giver"], c["t_start"])):
        g = groups[-1] if groups else None
        if (
            g
            and g[0]["object"] == c["object"]
            and g[0]["giver"] == c["giver"]
            and c["t_start"] <= max(x["t_end"] for x in g)
        ):
            g.append(c)
        else:
            groups.append([c])
    for g in groups:
        for c in g:
            c["hold_after"] = _hold(
                scene, c["object"], c["receiver"], c["t_end"] - win, c["t_end"] + win
            )
        best = max(
            g,
            key=lambda c: (
                c["confirmation"] == "ownership_changed_to_receiver",
                c["hold_after"],
                c["joint_contact_s"],
                -c["receiver"],
            ),
        )
        best["other_candidates"] = sorted(c["receiver"] for c in g if c is not best)
        out.append(best)
    return out


def handoffs(scene: Scene, spec: dict[str, Any]) -> list[dict]:
    """Confirmed handoffs, one per exchange: dicts with object, giver, receiver, t_start, t_end,
    confirmation, other_candidates."""
    ov, win = spec["contact_overlap"], spec["confirm_window_s"]
    out = []
    for oid in _object_ids(scene):
        for p, a, b in _contact_runs(scene, oid, ov):
            giver = _ref_owner(scene, oid, p, a)
            if giver is None:
                continue

            def both_touch(i, p=p, giver=giver, oid=oid):
                return {p, giver} <= scene.touching(i, oid, ov)

            joint = long_runs(
                _samples_in(scene, oid, a, b, both_touch),
                spec["min_contact_overlap_s"],
                scene.max_gap_s,
                scene.min_off_s,
            )
            if not joint:
                continue
            ja, jb = joint[0]
            confirmation, t_conf = None, None
            for i, t in enumerate(scene.times):
                if t < ja or t > jb + win or oid not in scene.objects[i]:
                    continue
                if scene.owner(oid, t) == p:
                    confirmation, t_conf = "ownership_changed_to_receiver", t
                    break
                touch = scene.touching(i, oid, ov)
                if t > jb and p in touch and giver not in touch:
                    if _moved_m(scene, oid, jb, t) >= spec["min_object_motion_m"]:
                        confirmation, t_conf = "receiver_moved_object_alone", t
                        break
            if confirmation:
                out.append(
                    {
                        "object": oid,
                        "giver": giver,
                        "receiver": p,
                        "t_start": ja,
                        "t_end": max(jb, t_conf),
                        "joint_contact_s": jb - ja,
                        "confirmation": confirmation,
                    }
                )
    return _one_per_exchange(scene, out, win)


def handoff(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s = spec["min_contact_overlap_s"]
    return [
        make_event(
            scene,
            "handoff",
            h["t_start"],
            h["t_end"],
            persons=[h["giver"], h["receiver"]],
            objects=[h["object"]],
            confidence=duration_confidence(h["joint_contact_s"], min_s),
            rule="owner_and_receiver_touch_together_then_transfer_confirmed",
            values={
                "giver": h["giver"],
                "receiver": h["receiver"],
                "joint_contact_s": round(h["joint_contact_s"], 2),
                "confirmation": h["confirmation"],
                "other_candidates": h["other_candidates"],
                "min_contact_overlap_s": min_s,
                "confirm_window_s": spec["confirm_window_s"],
            },
        )
        for h in handoffs(scene, spec)
    ]


def taken_by_non_owner(scene: Scene, spec: dict[str, Any]) -> list[Event]:
    min_s, ov = spec["min_contact_and_comotion_s"], spec["contact_overlap"]
    hspec = scene.indicators.get("handoff")
    received = [] if hspec is None else handoffs(scene, hspec)
    events = []
    for oid in _object_ids(scene):
        for p, a, b in _contact_runs(scene, oid, ov):
            owner = _ref_owner(scene, oid, p, a)
            if owner is None:
                continue  # unknown ownership: no claim about who should hold it
            if any(
                h["object"] == oid
                and p in (h["receiver"], *h["other_candidates"])
                and h["giver"] == owner
                and h["t_start"] <= b
                for h in received
            ):
                continue  # the owner handed it over (to p, or in an exchange p was part of)

            def alone(i, p=p, owner=owner, oid=oid):
                touch = scene.touching(i, oid, ov)
                now = scene.owner(oid, scene.times[i])  # who owns it at this moment
                held_by_owner = now is not None and now != p and now in touch
                return p in touch and owner not in touch and not held_by_owner

            alone_runs = long_runs(
                _samples_in(scene, oid, a, b, alone), min_s, scene.max_gap_s, scene.min_off_s
            )
            for ta, tb in alone_runs:
                moved = _moved_m(scene, oid, ta, tb)
                if moved < spec["min_object_motion_m"]:
                    continue
                events.append(
                    make_event(
                        scene,
                        "taken_by_non_owner",
                        ta,
                        tb,
                        persons=[p, owner],
                        objects=[oid],
                        confidence=duration_confidence(tb - ta, min_s),
                        rule="non_owner_moves_object_without_owner_contact_or_handoff",
                        values={
                            "taker": p,
                            "owner_before_contact": owner,
                            "contact_s": round(tb - ta, 2),
                            "object_moved_m": round(moved, 2),
                            "min_contact_and_comotion_s": min_s,
                            "min_object_motion_m": spec["min_object_motion_m"],
                            "note": "visual description only; does not establish theft or intent",
                        },
                    )
                )
    return events
