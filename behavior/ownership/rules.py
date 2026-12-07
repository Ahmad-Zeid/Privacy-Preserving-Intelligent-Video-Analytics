"""Ownership rules baseline: tracks.jsonl -> ownership.jsonl from pair evidence collected over time.

Replaces the placeholder (nearest person at the bag's first frame, never changed). Settings in
configs/ownership/rules.yaml; unattended/abandoned thresholds from configs/indicators.yaml.

For every object, each person collects evidence while visible: touching it (w_contact), moving
with it (w_comotion) and standing near it (w_near), per second. Evidence fades slowly while the
person is visible and is frozen while they are out of view, so an owner who walks away or leaves
the picture keeps the bag.
- Owner: the first person whose evidence reaches min_score; until the owner has confirm_score,
  anyone who leads by switch_margin takes over (fixes early wrong guesses).
- After that the owner changes only in a handoff: the owner and person B touch the object within
  handoff_window_s, then within handoff_confirm_s B moves with it and the owner does not. A
  stranger who picks the bag up without the owner touching it never becomes the owner.
- State: carried (the owner moves with it, or touches it with carried_overlap of it inside their
  box); abandoned (it rests within still_max_motion_m while the owner is out of view or farther
  than abandoned_object.owner_distance_m, for abandoned_object.min_duration_s); unattended
  (owner out of view or farther than unattended_object.owner_distance_m); otherwise attended.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from behavior.ownership.features import PairFeatureExtractor
from behavior.ownership.nearest_person import foot, owner_distance_m, px_per_m
from contracts.schemas import ObjectOwnership, OwnershipFrame, TracksFrame


@dataclass
class _Object:
    score: dict[int, float] = field(default_factory=dict)  # person -> evidence
    last_contact: dict[int, float] = field(default_factory=dict)  # person -> last touch time
    joint_contact: dict[int, float] = field(default_factory=dict)  # person -> touched with owner
    owner: int | None = None
    owner_box: tuple | None = None  # last box of the owner (kept while they are out of view)
    owner_last_t: float = -1e9
    away_since: float | None = None
    away_pos: np.ndarray | None = None
    state: str = "unknown"  # last state, kept while the owner's box flickers out


def compute_ownership(
    frames: list[TracksFrame], cfg: dict[str, Any], indicators: dict[str, Any]
) -> list[OwnershipFrame]:
    """One OwnershipFrame per tracks frame of one video. `cfg` = configs/ownership/rules.yaml,
    `indicators` = the `indicators` section of configs/indicators.yaml."""
    r, h_m = cfg["rules"], cfg["person_height_m"]
    near_m = indicators["unattended_object"]["owner_distance_m"]
    far_m = indicators["abandoned_object"]["owner_distance_m"]
    min_s = indicators["abandoned_object"]["min_duration_s"]
    extract = PairFeatureExtractor(cfg)
    objs: dict[int, _Object] = {}
    out, prev_t = [], None

    for fr in frames:
        dt = 0.1 if prev_t is None else min(max(fr.t - prev_t, 0.0), 1.0)
        prev_t = fr.t
        fade = math.exp(-dt / r["decay_s"])
        persons, objects, feats = extract(fr)
        records = []
        for oid, obj in objects.items():
            st = objs.setdefault(oid, _Object())
            pf = {pid: feats[(oid, pid)] for pid in persons}

            for pid, f in pf.items():  # evidence; people out of view keep theirs unchanged
                e = (
                    r["w_contact"] * f.contact
                    + r["w_comotion"] * f.comotion
                    + r["w_near"] * (f.dist_m <= r["near_m"])
                )
                st.score[pid] = st.score.get(pid, 0.0) * fade + e * dt
                if f.contact:
                    st.last_contact[pid] = fr.t
            if st.owner is not None:  # owner and pid both touched it within handoff_window_s
                t_own = st.last_contact.get(st.owner, -1e9)
                for pid in pf:
                    t_c = st.last_contact.get(pid, -1e9)
                    together = min(t_c, t_own) >= fr.t - r["handoff_window_s"]
                    if pid != st.owner and together and fr.t in (t_c, t_own):
                        st.joint_contact[pid] = fr.t

            _choose_owner(st, pf, fr.t, r)

            if st.owner is None:
                records.append(ObjectOwnership(object_track_id=oid, owner_track_id=None,
                                               owner_score=0.0, state="unknown"))  # fmt: skip
                continue
            if st.owner in persons:
                st.owner_box, st.owner_last_t = persons[st.owner].bbox, fr.t
            if st.owner in persons or fr.t - st.owner_last_t > r["owner_grace_s"]:
                st.state = _state(
                    st, obj.bbox, pf.get(st.owner), fr.t, r, h_m, near_m, far_m, min_s
                )
            state = st.state  # owner missed for less than owner_grace_s: keep the last state
            total = sum(st.score.values())
            share = st.score.get(st.owner, 0.0) / total if total > 0 else 0.0
            records.append(
                ObjectOwnership(
                    object_track_id=oid,
                    owner_track_id=st.owner,
                    owner_score=round(min(max(share, 0.0), 1.0), 3),
                    state=state,
                )
            )
        out.append(OwnershipFrame(video_id=fr.video_id, t=fr.t, objects=records))
    return out


def _choose_owner(st: _Object, pf: dict, t: float, r: dict) -> None:
    others = {p: s for p, s in st.score.items() if p != st.owner}
    best = max(others, key=others.get, default=None)
    if best is None:
        return
    if st.owner is None:
        if others[best] >= r["min_score"]:
            st.owner = best
        return
    own = st.score.get(st.owner, 0.0)
    if own < r["confirm_score"] and others[best] >= own + r["switch_margin"]:
        st.owner = best  # early guess, not confirmed yet
        return
    for pid, f in pf.items():  # handoff: touched together, then pid leaves with it, owner doesn't
        if pid == st.owner or t - st.joint_contact.get(pid, -1e9) > r["handoff_confirm_s"]:
            continue
        owner_f = pf.get(st.owner)
        owner_moves = owner_f is not None and owner_f.comotion >= r["moving_with"]
        if f.comotion >= r["moving_with"] and not owner_moves:
            st.score[pid] = max(st.score[pid], own)
            st.owner = pid
            return


def _state(st, box, f, t, r, h_m, near_m, far_m, min_s) -> str:
    visible = t - st.owner_last_t <= r["owner_grace_s"]
    dist = owner_distance_m(box, st.owner_box, h_m)
    scale = px_per_m(st.owner_box, h_m)
    if (
        visible
        and f is not None
        and (f.comotion >= r["moving_with"] or (f.contact and f.overlap >= r["carried_overlap"]))
    ):
        st.away_since = None
        return "carried"
    if not visible or dist > far_m:  # the abandoned clock, restarted if the object moves
        drift = 0.0 if st.away_since is None else np.linalg.norm(foot(box) - st.away_pos) / scale
        if st.away_since is None or drift > r["still_max_motion_m"]:
            st.away_since, st.away_pos = t, foot(box)
    else:
        st.away_since = None
    if st.away_since is not None and t - st.away_since >= min_s - 1e-6:
        return "abandoned"
    return "unattended" if not visible or dist > near_m else "attended"
