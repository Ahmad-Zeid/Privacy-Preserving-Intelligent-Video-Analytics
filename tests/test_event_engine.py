"""Event engine: one firing and one non-firing synthetic scene per indicator (CPU, no data)."""

import warnings
from pathlib import Path

import numpy as np
import yaml

from behavior.events.common import point_in_polygon, runs
from behavior.events.engine import run_events
from behavior.events.zones import Zone, load_zones, select_zones
from behavior.ownership.nearest_person import compute_ownership
from behavior.run import run as run_behavior
from contracts.schemas import ObjectOwnership, OwnershipFrame, Track, TracksFrame
from contracts.validate import validate_file

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/behavior_skeleton.yaml").read_text())
IND_CFG = yaml.safe_load((ROOT / "configs/indicators.yaml").read_text())
IND = IND_CFG["indicators"]
FPS = 10
PERSON_H = 170  # px, so 100 px = 1 m


def person(pid, x):
    return Track(track_id=pid, cls="person", bbox=(x - 30, 330 - PERSON_H, x + 30, 330), score=0.9)


def bag(x, oid=2):
    return Track(track_id=oid, cls="backpack", bbox=(x - 15, 290, x + 15, 320), score=0.9)


def scene(seconds, tracks_at):
    """tracks_at(t) -> list[Track] for each sampled frame."""
    return [
        TracksFrame(video_id="synthetic", frame=i, t=i / FPS, tracks=tracks_at(i / FPS))
        for i in range(int(seconds * FPS))
    ]


def owned_by(frames, owner, oid=2, state="attended"):
    """Hand-written ownership: object `oid` belongs to `owner` throughout."""
    return [
        OwnershipFrame(
            video_id=fr.video_id,
            t=fr.t,
            objects=[
                ObjectOwnership(
                    object_track_id=oid, owner_track_id=owner, owner_score=1.0, state=state
                )
            ],
        )
        for fr in frames
    ]


def events(frames, ownership=None, zones=None, only=None):
    ownership = compute_ownership(frames, CFG, IND) if ownership is None else ownership
    evs = run_events(frames, ownership, IND_CFG, CFG, zones)
    return [e for e in evs if only is None or e.type == only]


ZONE = {
    "zone_a": Zone("zone_a", "restricted", np.array([[400, 0], [800, 0], [800, 400], [400, 400]]))
}


# ------------------------------------------------------------------ helpers


def test_runs_tolerate_short_gaps_but_not_false_samples():
    s = [(0.0, True), (0.5, True), (1.2, True), (1.3, False), (1.4, True)]
    assert runs(s, max_gap_s=1.0) == [(0.0, 1.2), (1.4, 1.4)]
    assert runs([(0.0, True), (3.0, True)], max_gap_s=1.0) == [(0.0, 0.0), (3.0, 3.0)]


def test_point_in_polygon_and_zone_selection():
    poly = ZONE["zone_a"].polygon
    assert point_in_polygon(np.array([500, 100]), poly)
    assert not point_in_polygon(np.array([100, 100]), poly)
    zones = load_zones(ROOT / "configs/zones/example_cam.yaml")
    assert [z.name for z in select_zones(IND["restricted_zone_entry"], zones)] == ["zone_a"]
    assert [z.name for z in select_zones(IND["object_left_in_zone"], zones)] == ["aircraft_bay"]
    assert len(select_zones(IND["loitering"], zones)) == len(zones)


# ------------------------------------------------------------------ zone indicators


def test_restricted_zone_entry_fires_on_entry():
    frames = scene(10, lambda t: [person(1, 200 if t < 3 else 600)])
    (ev,) = events(frames, zones=ZONE, only="restricted_zone_entry")
    assert ev.persons == [1] and ev.zone == "zone_a" and abs(ev.t_start - 3.0) < 0.15


def test_restricted_zone_entry_silent_outside_or_without_zones():
    assert (
        events(scene(10, lambda t: [person(1, 200)]), zones=ZONE, only="restricted_zone_entry")
        == []
    )
    assert events(scene(10, lambda t: [person(1, 600)]), only="restricted_zone_entry") == []


def test_loitering_needs_min_duration():
    min_s = IND["loitering"]["min_duration_s"]
    long_stay = scene(min_s + 5, lambda t: [person(1, 600)])
    (ev,) = events(long_stay, zones=ZONE, only="loitering")
    assert ev.persons == [1] and ev.t_end - ev.t_start >= min_s
    short = scene(min_s / 2, lambda t: [person(1, 600)])
    assert events(short, zones=ZONE, only="loitering") == []


# ------------------------------------------------------------------ ownership indicators


def owner_walks_off(t):
    """Bag resting at x=500; its owner stands next to it, then leaves view at t=5."""
    return [bag(500)] + ([person(1, 560)] if t < 5 else [])


def test_unattended_fires_when_owner_leaves():
    (ev,) = events(scene(30, owner_walks_off), only="unattended_object")
    assert ev.persons == [1] and ev.objects == [2]
    assert ev.t_end - ev.t_start >= IND["unattended_object"]["min_duration_s"]


def test_unattended_silent_while_owner_stays():
    frames = scene(30, lambda t: [bag(500), person(1, 560)])
    assert events(frames, only="unattended_object") == []
    assert events(frames, only="abandoned_object") == []


def test_abandoned_still_fires_through_engine():
    (ev,) = events(scene(30, owner_walks_off), only="abandoned_object")
    assert ev.objects == [2] and ev.persons == [1]


def test_object_left_in_zone_only_inside_zone():
    bay = {
        "bay": Zone(
            "bay", "tool_control", np.array([[400, 200], [700, 200], [700, 400], [400, 400]])
        )
    }
    (ev,) = events(scene(30, owner_walks_off), zones=bay, only="object_left_in_zone")
    assert ev.zone == "bay" and ev.objects == [2]
    elsewhere = {
        "bay": Zone("bay", "tool_control", np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))
    }
    assert events(scene(30, owner_walks_off), zones=elsewhere, only="object_left_in_zone") == []


# ------------------------------------------------------------------ transfer indicators


def test_handoff_when_owner_and_other_touch_together():
    # Owner 1 holds the bag at x=500; person 3 joins and both touch it from t=2 to t=4.
    frames = scene(
        6, lambda t: [bag(500), person(1, 500)] + ([person(3, 505)] if 2 <= t < 4 else [])
    )
    (ev,) = events(frames, owned_by(frames, 1), only="handoff")
    assert ev.persons == [1, 3] and ev.objects == [2]
    assert ev.t_end - ev.t_start >= IND["handoff"]["min_contact_overlap_s"]


def test_no_handoff_when_only_owner_touches():
    frames = scene(6, lambda t: [bag(500), person(1, 500), person(3, 900)])
    assert events(frames, owned_by(frames, 1), only="handoff") == []


def taker_walks_off(t):
    """Owner 1 stands far away at x=100. Person 3 reaches the bag at x=500 at t=2 and carries it
    to the right at 0.5 m/s from t=3."""
    x = 500 if t < 3 else 500 + 50 * (t - 3)
    tracks = [bag(x), person(1, 100)]
    if t >= 2:
        tracks.append(person(3, x))
    return tracks


def test_taken_by_non_owner_fires():
    frames = scene(8, taker_walks_off)
    (ev,) = events(frames, owned_by(frames, 1, state="unattended"), only="taken_by_non_owner")
    assert ev.persons == [3, 1] and ev.objects == [2]
    assert ev.evidence.values["object_moved_m"] >= IND["taken_by_non_owner"]["min_object_motion_m"]


def test_taken_needs_the_object_to_move():
    frames = scene(8, lambda t: [bag(500), person(1, 100)] + ([person(3, 500)] if t >= 2 else []))
    assert events(frames, owned_by(frames, 1), only="taken_by_non_owner") == []


def test_no_taken_after_a_handoff_to_the_same_person():
    def scene_fn(t):  # owner 1 hands the bag to 3 (both touch for 1 s), then 3 walks off with it
        x = 500 if t < 3 else 500 + 50 * (t - 3)
        tracks = [bag(x), person(3, x)]
        tracks.append(person(1, 500 if t < 3 else 100))
        return tracks

    frames = scene(8, scene_fn)
    own = owned_by(frames, 1)
    assert len(events(frames, own, only="handoff")) == 1
    assert events(frames, own, only="taken_by_non_owner") == []


# ------------------------------------------------------------------ engine and CLI


def test_disabled_indicator_produces_nothing_and_unknown_one_warns():
    cfg = yaml.safe_load(yaml.safe_dump(IND_CFG))
    cfg["indicators"]["unattended_object"]["enabled"] = False
    cfg["indicators"]["made_up"] = {"enabled": True}
    frames = scene(30, owner_walks_off)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        evs = run_events(frames, compute_ownership(frames, CFG, IND), cfg, CFG)
    assert not any(e.type == "unattended_object" for e in evs)
    assert any("made_up" in str(x.message) for x in w)
    assert {e.type for e in evs} <= set(cfg["indicators"])


def test_cli_writes_valid_files_on_fixture(tmp_path):
    run_behavior(
        ROOT / "contracts/fixtures/tracks.sample.jsonl",
        tmp_path,
        ROOT / "configs/zones/example_cam.yaml",
    )
    validate_file("ownership", tmp_path / "ownership.jsonl")
    validate_file("events", tmp_path / "events.jsonl")


def test_supporting_action_scores_land_in_evidence():
    frames = scene(
        6, lambda t: [bag(500), person(1, 500)] + ([person(3, 505)] if 2 <= t < 4 else [])
    )
    own = owned_by(frames, 1)
    actions = {
        3: [(2.5, {"transfer": 0.8, "carry": 0.1}), (5.9, {"transfer": 0.99})],  # 2nd after t_end
        1: [(1.0, {"transfer": 0.6})],
    }
    evs = run_events(frames, own, IND_CFG, CFG, None, actions)
    (ev,) = [e for e in evs if e.type == "handoff"]
    assert ev.evidence.model_scores == {"action:transfer": 0.8}
    (plain,) = events(frames, own, only="handoff")
    assert plain.evidence.model_scores == {}
