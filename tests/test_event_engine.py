"""Event engine: one firing and one non-firing synthetic scene per indicator (CPU, no data)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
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


def handover(t):
    """Owner 1 holds the bag at x=500; person 3 joins at t=2 (both touch it until t=4); then 1 walks
    away and 3 carries the bag right at 0.5 m/s."""
    x = 500 if t < 4 else 500 + 50 * (t - 4)
    tracks = [bag(x), person(1, 500 if t < 4 else 100)]
    if t >= 2:
        tracks.append(person(3, x + 5))
    return tracks


def test_handoff_needs_joint_contact_then_confirmed_transfer():
    frames = scene(8, handover)
    (ev,) = events(frames, owned_by(frames, 1), only="handoff")
    assert ev.persons == [1, 3] and ev.objects == [2]
    assert ev.evidence.values["confirmation"] == "receiver_moved_object_alone"
    assert ev.evidence.values["joint_contact_s"] >= IND["handoff"]["min_contact_overlap_s"]
    assert events(frames, owned_by(frames, 1), only="taken_by_non_owner") == []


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
    frames = scene(8, handover)
    own = owned_by(frames, 1)
    actions = {
        3: [(2.5, {"transfer": 0.8, "carry": 0.1}), (7.9, {"transfer": 0.99})],  # 2nd after t_end
        1: [(1.0, {"transfer": 0.6})],
    }
    evs = run_events(frames, own, IND_CFG, CFG, None, actions)
    (ev,) = [e for e in evs if e.type == "handoff"]
    assert ev.evidence.model_scores == {"action:transfer": 0.8}
    (plain,) = events(frames, own, only="handoff")
    assert plain.evidence.model_scores == {}


# ------------------------------------------------------------ audit regressions and edge cases


def owner_timeline(frames, owner_at, oid=2, state="attended"):
    """Hand-written ownership whose owner changes over time: owner_at(t) -> id or None."""
    return [
        OwnershipFrame(
            video_id=fr.video_id,
            t=fr.t,
            objects=[
                ObjectOwnership(
                    object_track_id=oid, owner_track_id=owner_at(fr.t), owner_score=1.0, state=state
                )
            ],
        )
        for fr in frames
    ]


def stranger_takes_it(t):
    """Owner 1 leaves at t=5; at t=24 stranger 3 reaches the bag and from t=25 walks off with it."""
    x = 500 if t < 25 else 500 + 60 * (t - 25)
    tracks = [bag(x)] + ([person(1, 560)] if t < 5 else [])
    if t >= 24:
        tracks.append(person(3, x))
    return tracks


def test_unattended_ends_when_someone_picks_the_object_up():
    evs = events(scene(35, stranger_takes_it))
    (un,) = [e for e in evs if e.type == "unattended_object"]
    assert un.t_end < 24.0  # not "unattended" once someone holds it or while it is carried away
    assert all(e.t_end < 24.0 for e in evs if e.type == "abandoned_object")
    (taken,) = [e for e in evs if e.type == "taken_by_non_owner"]
    assert taken.persons == [3, 1] and taken.t_start >= 24.0


def test_taken_survives_an_ownership_switch_to_the_taker():
    frames = scene(8, taker_walks_off)
    own = owner_timeline(frames, lambda t: 3 if t >= 2.5 else 1, state="carried")
    (ev,) = events(frames, own, only="taken_by_non_owner")
    assert ev.persons == [3, 1] and ev.evidence.values["owner_before_contact"] == 1
    assert events(frames, own, only="handoff") == []  # owner 1 never touched it


def helper_holds_briefly(t):
    """A helper (3) holds the bag together with its owner (1) from t=2 to t=4, then leaves."""
    return [bag(500), person(1, 500)] + ([person(3, 505)] if 2 <= t < 4 else [])


def test_joint_contact_without_transfer_is_not_a_handoff():
    frames = scene(8, helper_holds_briefly)
    assert events(frames, owned_by(frames, 1), only="handoff") == []
    assert events(frames, owned_by(frames, 1), only="taken_by_non_owner") == []


def test_handoff_confirmed_by_ownership_change():
    frames = scene(8, helper_holds_briefly)
    own = owner_timeline(frames, lambda t: 3 if t >= 3.5 else 1)
    (ev,) = events(frames, own, only="handoff")
    assert ev.persons == [1, 3]
    assert ev.evidence.values["confirmation"] == "ownership_changed_to_receiver"


def test_owner_picking_up_own_object_is_no_event():
    def owner_carries(t):
        x = 500 if t < 3 else 500 + 50 * (t - 3)
        return [bag(x), person(1, x)]

    frames = scene(8, owner_carries)
    evs = events(frames, owned_by(frames, 1, state="carried"))
    assert [e for e in evs if e.type in ("handoff", "taken_by_non_owner")] == []


def test_unknown_owner_produces_no_ownership_or_transfer_events():
    def nobody_owns(t):
        x = 500 if t < 15 else 500 + 60 * (t - 15)
        return [bag(x)] + ([person(3, x)] if t >= 14 else [])

    frames = scene(25, nobody_owns)
    assert events(frames, owner_timeline(frames, lambda t: None, state="unknown")) == []


def test_owner_returning_ends_unattended():
    frames = scene(40, lambda t: [bag(500)] + ([person(1, 560)] if t < 2 or t >= 25 else []))
    (ev,) = events(frames, only="unattended_object")
    assert ev.t_end < 25.0
    assert events(frames, only="abandoned_object")[0].t_end < 25.0


def test_brief_owner_absence_triggers_nothing():
    frames = scene(30, lambda t: [bag(500)] + ([person(1, 560)] if not 5 <= t < 9 else []))
    kinds = {e.type for e in events(frames)}
    assert not kinds & {"unattended_object", "abandoned_object"}


def without_bag(t0, t1):
    def scene_fn(t):
        return [b for b in owner_walks_off(t) if not (t0 <= t < t1 and b.cls != "person")]

    return scene_fn


def test_brief_object_occlusion_keeps_one_event():
    assert len(events(scene(30, without_bag(15, 15.5)), only="unattended_object")) == 1


def test_long_object_absence_is_not_counted_as_unattended_time():
    # The bag vanishes for 6 s (e.g. full occlusion): two stretches; the gap is not counted.
    evs = events(scene(50, without_bag(20, 26)), only="unattended_object")
    assert len(evs) == 2 and evs[0].t_end < 20.0 and evs[1].t_start >= 26.0


def test_irregular_timestamps_and_dropped_frames():
    rng = np.random.default_rng(0)
    frames = [
        TracksFrame(
            video_id="synthetic",
            frame=i,
            t=round(i / FPS + rng.uniform(-0.03, 0.03), 3),
            tracks=owner_walks_off(i / FPS),
        )
        for i in range(1, 300)
        if rng.random() > 0.3  # about 30% of frames dropped
    ]
    (ev,) = events(frames, only="unattended_object")
    assert ev.t_end - ev.t_start >= IND["unattended_object"]["min_duration_s"]


def test_multiple_objects_are_independent():
    def two_bags(t):
        return [bag(500, oid=2), bag(620, oid=4)] + ([person(1, 560)] if t < 5 else [])

    evs = events(scene(30, two_bags), only="unattended_object")
    assert sorted(e.objects[0] for e in evs) == [2, 4]


def test_zone_entry_exit_reentry_and_unobserved_entry():
    frames = scene(30, lambda t: [person(1, 600 if 5 <= t < 10 or t >= 20 else 200)])
    evs = events(frames, zones=ZONE, only="restricted_zone_entry")
    assert [round(e.t_start) for e in evs] == [5, 20]
    assert all(e.evidence.values["entry_observed"] for e in evs)
    (inside,) = events(
        scene(5, lambda t: [person(1, 600)]), zones=ZONE, only="restricted_zone_entry"
    )
    assert inside.evidence.values["entry_observed"] is False


def test_sustained_loitering_is_one_event_and_walking_through_is_none():
    min_s = IND["loitering"]["min_duration_s"]
    stay = scene(2.5 * min_s, lambda t: [person(1, 600)])
    assert len(events(stay, zones=ZONE, only="loitering")) == 1
    walk = scene(20, lambda t: [person(1, 100 + 60 * t)])  # crosses the zone in a few seconds
    assert events(walk, zones=ZONE, only="loitering") == []
    assert len(events(walk, zones=ZONE, only="restricted_zone_entry")) == 1


def test_event_still_running_at_video_end_is_flagged():
    (ev,) = events(scene(30, owner_walks_off), only="unattended_object")
    assert ev.evidence.values["ongoing_at_video_end"] is True
    frames = scene(30, lambda t: [person(1, 600 if 5 <= t < 10 else 200)])
    (entry,) = events(frames, zones=ZONE, only="restricted_zone_entry")
    assert "ongoing_at_video_end" not in entry.evidence.values


def test_zone_resolution_mismatch_warns():
    poly = np.array([[0, 0], [50, 0], [50, 50], [0, 50]])
    small = {"z": Zone("z", "restricted", poly, (100, 100))}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        events(scene(2, lambda t: [person(1, 600)]), zones=small)
    assert any("zones were drawn on" in str(x.message) for x in w)


# -------------------------------------------- audit fixes: one handoff per exchange, hysteresis


def test_runs_hysteresis_bridges_short_false_dips_only():
    s = [(t / 10, not 1.0 <= t / 10 < 1.2) for t in range(30)]  # False for 0.2 s
    assert runs(s, max_gap_s=1.0) == [(0.0, 0.9), (1.2, 2.9)]
    assert runs(s, max_gap_s=1.0, min_off_s=0.5) == [(0.0, 2.9)]
    long_dip = [(t / 10, not 1.0 <= t / 10 < 2.0) for t in range(30)]  # False for 1 s
    assert runs(long_dip, max_gap_s=1.0, min_off_s=0.5) == [(0.0, 0.9), (2.0, 2.9)]


def two_receivers(t):
    """Like handover, but two people (3 and 4) stand over the bag and move off with it."""
    x = 500 if t < 4 else 500 + 50 * (t - 4)
    tracks = [bag(x), person(1, 500 if t < 4 else 100)]
    if t >= 2:
        tracks += [person(3, x + 5), person(4, x - 5)]
    return tracks


def test_one_handoff_per_exchange_and_bystanders_are_not_takers():
    frames = scene(8, two_receivers)
    (ev,) = events(frames, owned_by(frames, 1), only="handoff")
    assert ev.persons[0] == 1 and ev.persons[1] in (3, 4)
    assert ev.evidence.values["other_candidates"] == [7 - ev.persons[1]]
    assert events(frames, owned_by(frames, 1), only="taken_by_non_owner") == []


def test_ownership_confirmed_receiver_wins_the_exchange():
    frames = scene(8, two_receivers)
    (ev,) = events(frames, owner_timeline(frames, lambda t: 4 if t >= 4.5 else 1), only="handoff")
    assert ev.persons == [1, 4]
    assert ev.evidence.values["confirmation"] == "ownership_changed_to_receiver"


def test_handoff_survives_a_one_frame_contact_dip():
    def jittery(t):
        tracks = handover(t)
        if abs(t - 3.0) < 0.05:  # receiver box jumps away for one frame mid-exchange
            tracks = [person(3, 900) if tr.track_id == 3 else tr for tr in tracks]
        return tracks

    frames = scene(8, jittery)
    (ev,) = events(frames, owned_by(frames, 1), only="handoff")
    assert ev.persons == [1, 3]


def test_one_frame_zone_exit_does_not_split_loitering_or_add_an_entry():
    min_s = IND["loitering"]["min_duration_s"]
    frames = scene(2 * min_s, lambda t: [person(1, 600 if abs(t - 30) > 0.05 else 300)])
    (loit,) = events(frames, zones=ZONE, only="loitering")
    assert loit.t_start == 0.0 and loit.t_end > 2 * min_s - 1
    assert len(events(frames, zones=ZONE, only="restricted_zone_entry")) == 1


def test_one_frame_attended_dip_keeps_one_unattended_event():
    # The ownership stream flips to "attended" for one sample (e.g. a passer-by mis-linked as
    # owner); the unattended stretch must not split. (The placeholder ownership model itself
    # holds a real owner sighting for owner_grace_s, so a genuine return still ends it.)
    frames = scene(40, owner_walks_off)
    own = compute_ownership(frames, CFG, IND)
    for fr in own:
        if abs(fr.t - 20) < 0.05:
            fr.objects[0].state = "attended"
    assert len(events(frames, own, only="unattended_object")) == 1
    assert len(events(frames, own, only="abandoned_object")) == 1


def test_cli_runs_a_learned_ownership_model(tmp_path):
    pytest.importorskip("torch")
    from behavior.ownership import learned
    from behavior.ownership.pair_inputs import n_features

    cfg = yaml.safe_load((ROOT / "configs/ownership/learned.yaml").read_text())
    ckpt = tmp_path / "model.pt"
    net = learned.OwnershipNet("gru", cfg["model"], n_features(cfg))
    learned.save_checkpoint(ckpt, net, cfg, {})
    tracks = ROOT / "contracts/fixtures/tracks.sample.jsonl"
    run_behavior(tracks, tmp_path / "a", ownership_model=ckpt)
    validate_file("ownership", tmp_path / "a/ownership.jsonl")
    validate_file("events", tmp_path / "a/events.jsonl")
    run_behavior(tracks, tmp_path / "b", ownership_model=ckpt, ownership_threshold=1.01)
    lines = (tmp_path / "b/ownership.jsonl").read_text().splitlines()
    owners = [o["owner_track_id"] for line in lines for o in json.loads(line)["objects"]]
    assert owners and all(o is None for o in owners)  # no probability reaches 1.01


# ------------------------------------------------------------------ fixes found on synthetic scenes


def handover_with_passerby(t):
    """Giver 1 and receiver 4 hold the bag together at x=500 until t=2 (ownership moves to 4 at
    t=2); passer-by 3 reaches the bag at t=1.8 and walks along while 4 carries it to the right."""
    x = 500 if t < 2 else 500 + 50 * (t - 2)
    tracks = [bag(x), person(4, x)]
    tracks.append(person(1, 500 if t < 2 else 100))
    if t >= 1.8:
        tracks.append(person(3, x))
    return tracks


def test_passerby_next_to_the_new_owner_takes_nothing():
    frames = scene(5, handover_with_passerby)
    own = owner_timeline(frames, lambda t: 1 if t < 2 else 4)
    assert [e.persons for e in events(frames, own, only="handoff")] == [[1, 4]]
    assert events(frames, own, only="taken_by_non_owner") == []


def flickering(gap_s):
    """Person 1 stands in zone_a for 70 s; the detector misses them for `gap_s` every 10 s."""
    return lambda t: [] if t % 10 >= 10 - gap_s else [person(1, 600)]


def test_zone_stays_survive_missed_boxes_within_a_track():
    gap = IND_CFG["defaults"]["max_track_gap_s"]
    short = scene(70, flickering(gap - 0.5))
    assert len(events(short, zones=ZONE, only="loitering")) == 1
    assert len(events(short, zones=ZONE, only="restricted_zone_entry")) == 1
    long = scene(70, flickering(gap + 1.0))  # longer than the tracker keeps an ID: a new stay
    assert events(long, zones=ZONE, only="loitering") == []
    assert len(events(long, zones=ZONE, only="restricted_zone_entry")) == 7


def bag_seen_in_bursts(t):
    """Owner 1 leaves view at t=5; after that the resting bag is detected 1 s out of every 3 s."""
    seen = t < 5 or (t % 3) < 1.0
    return ([bag(500)] if seen else []) + ([person(1, 560)] if t < 5 else [])


def test_unattended_survives_a_bag_detector_missing_it_within_the_track_gap():
    frames = scene(30, bag_seen_in_bursts)
    own = [fr for fr in compute_ownership(frames, CFG, IND)]
    (ev,) = events(frames, own, only="unattended_object")
    assert ev.objects == [2] and ev.t_end - ev.t_start >= IND["unattended_object"]["min_duration_s"]
    assert len(events(frames, own, only="abandoned_object")) == 1
