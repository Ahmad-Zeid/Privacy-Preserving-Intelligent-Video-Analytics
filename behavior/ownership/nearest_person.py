"""PLACEHOLDER ownership rule for the skeleton: a bag's owner is the nearest person when it appears.

No handoffs: the owner never changes. Team 2 replaces this with real ownership models.
Reads only contract records (tracks.jsonl), never perception code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from contracts.schemas import ObjectOwnership, OwnershipFrame, TracksFrame


def foot(b) -> np.ndarray:
    """Bottom-centre of a box: roughly where a person stands or a bag rests."""
    return np.array([(b[0] + b[2]) / 2, b[3]])


def px_per_m(person_box, person_height_m: float) -> float:
    return max(person_box[3] - person_box[1], 1.0) / person_height_m


def inside_fraction(inner, outer) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return w * h / area if area > 0 else 0.0


@dataclass
class BagState:
    owner: int | None
    owner_score: float
    owner_box: tuple | None = None  # last seen owner box (kept when the owner leaves view)
    owner_last_t: float = -1e9
    away_since: float | None = (
        None  # since when: owner > abandoned distance / out of view, bag still
    )
    away_pos: np.ndarray | None = None  # where the bag was when that clock started
    history: list = field(default_factory=list)  # (t, foot point) of the bag, last ~1 s


def owner_distance_m(bag_box, owner_box, person_height_m: float) -> float:
    return float(np.linalg.norm(foot(bag_box) - foot(owner_box))) / px_per_m(
        owner_box, person_height_m
    )


def compute_ownership(
    frames: list[TracksFrame], cfg: dict[str, Any], indicators: dict[str, Any]
) -> list[OwnershipFrame]:
    """One OwnershipFrame per tracks frame. `cfg` = behavior_skeleton.yaml, `indicators` =
    the `indicators` section of indicators.yaml."""
    oc, h_m = cfg["ownership"], cfg["person_height_m"]
    near_m = indicators["unattended_object"]["owner_distance_m"]
    far_m = indicators["abandoned_object"]["owner_distance_m"]
    min_s = indicators["abandoned_object"]["min_duration_s"]
    bags: dict[int, BagState] = {}
    out = []

    for fr in frames:
        persons = {t.track_id: t.bbox for t in fr.tracks if t.cls == "person"}
        objects = []
        for obj in (t for t in fr.tracks if t.cls != "person"):
            st = bags.get(obj.track_id)
            if st is None:  # first sighting: assign the nearest person
                dists = {p: owner_distance_m(obj.bbox, b, h_m) for p, b in persons.items()}
                best = min(dists, key=dists.get) if dists else None
                if best is not None and dists[best] <= oc["max_assign_distance_m"]:
                    score = 1.0 - dists[best] / oc["max_assign_distance_m"]
                    st = BagState(best, round(score, 3))
                else:
                    st = BagState(None, 0.0)
                bags[obj.track_id] = st

            st.history = [(t, p) for t, p in st.history if fr.t - t <= 1.0]
            st.history.append((fr.t, foot(obj.bbox)))
            if st.owner is None:
                objects.append(ObjectOwnership(object_track_id=obj.track_id, owner_track_id=None,
                                               owner_score=0.0, state="unknown"))  # fmt: skip
                continue
            if st.owner in persons:
                st.owner_box, st.owner_last_t = persons[st.owner], fr.t
            visible = fr.t - st.owner_last_t <= oc["owner_grace_s"]
            dist = owner_distance_m(obj.bbox, st.owner_box, h_m)

            scale = px_per_m(st.owner_box, h_m)
            # "Away" clock: owner far or out of view AND the bag stays where it was left.
            if not visible or dist > far_m:
                drift = (
                    np.linalg.norm(foot(obj.bbox) - st.away_pos) / scale
                    if st.away_since is not None
                    else 0.0
                )
                if st.away_since is None or drift > cfg["events"]["still_max_motion_m"]:
                    st.away_since, st.away_pos = fr.t, foot(obj.bbox)
            else:
                st.away_since = None
            moved = np.linalg.norm(st.history[-1][1] - st.history[0][1]) / scale

            if st.away_since is not None and fr.t - st.away_since >= min_s:
                state = "abandoned"
            elif not visible or dist > near_m:
                state = "unattended"
            elif (
                persons.get(st.owner) is not None
                and inside_fraction(obj.bbox, st.owner_box) >= oc["carried_overlap"]
                and moved >= oc["carried_motion_m"]
            ):
                state = "carried"
            else:
                state = "attended"
            objects.append(
                ObjectOwnership(
                    object_track_id=obj.track_id,
                    owner_track_id=st.owner,
                    owner_score=st.owner_score,
                    state=state,
                )  # fmt: skip
            )
        out.append(OwnershipFrame(video_id=fr.video_id, t=fr.t, objects=objects))
    return out
