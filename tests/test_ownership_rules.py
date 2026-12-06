"""Pair features and the ownership rules baseline, on hand-made frames and synthetic scenes."""

import copy
from pathlib import Path

import pytest
import yaml

from behavior.ownership import nearest_person, rules
from behavior.ownership.features import PairFeatureExtractor
from behavior.ownership.synthetic import generate_scene, load_config
from contracts.schemas import Track, TracksFrame

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "ownership" / "rules.yaml").read_text())
SYN, IND = load_config()


def person(tid, x, wrist=None):
    kpts = [(x, 250.0, 0.9)] * 17
    if wrist is not None:
        kpts[10] = (*wrist, 0.9)
    return Track(track_id=tid, cls="person", bbox=(x - 30, 160, x + 30, 330), score=0.9, kpts=kpts)


def bag(x, tid=2):
    return Track(track_id=tid, cls="backpack", bbox=(x - 15, 300, x + 15, 330), score=0.9)


def test_wrist_on_the_bag_is_contact_and_moving_together_is_comotion():
    ex = PairFeatureExtractor(CFG)
    for i in range(11):  # both move 100 px (1 m at 100 px per metre) to the right in 1 s
        x = 400 + 10 * i
        _, _, f = ex(TracksFrame(video_id="v", frame=i, t=i / 10, tracks=[
            person(1, x, wrist=(x + 20, 305)), person(5, 900), bag(x + 20)]))  # fmt: skip
    owner, other = f[(2, 1)], f[(2, 5)]
    assert owner.contact and owner.wrist_m == 0.0 and owner.comotion == pytest.approx(1.0)
    assert not other.contact and other.comotion == 0.0 and other.dist_m == pytest.approx(3.8)
    assert len(owner.vector()) == len(other.vector())


def scene(story, new_id_prob=0.0, index=1):
    cfg = copy.deepcopy(SYN)
    cfg["tracker"]["new_id_on_return_prob"] = new_id_prob
    return generate_scene(0, index, cfg, IND, [story], 0)


def owner_accuracy(pred, true):
    ok = n = 0
    for p, t in zip(pred, true, strict=True):
        got = {o.object_track_id: o.owner_track_id for o in p.objects}
        for o in t.objects:
            if o.owner_track_id is not None:
                n += 1
                ok += got.get(o.object_track_id) == o.owner_track_id
    return ok / n


def final_owner(own):
    return [fr.objects[0].owner_track_id for fr in own if fr.objects][-1]


@pytest.mark.parametrize(
    "story", ["carry_through", "drop_leave", "drop_return", "drop_step_away", "drop_stay"]
)
def test_owner_is_found_and_kept(story):
    s = scene(story)
    own = rules.compute_ownership(s.tracks, CFG, IND["indicators"])
    assert owner_accuracy(own, s.ownership) >= 0.9
    assert final_owner(own) == s.meta["track_ids"]["person"]["0"][0]


def test_handoff_moves_ownership_but_a_stranger_does_not_get_it():
    s = scene("handoff")
    own = rules.compute_ownership(s.tracks, CFG, IND["indicators"])
    assert final_owner(own) == s.meta["track_ids"]["person"]["1"][0]  # the receiver
    s = scene("taken_by_stranger")
    own = rules.compute_ownership(s.tracks, CFG, IND["indicators"])
    assert final_owner(own) == s.meta["track_ids"]["person"]["0"][0]  # still the owner


def test_left_bag_ends_abandoned():
    s = scene("drop_leave")
    own = rules.compute_ownership(s.tracks, CFG, IND["indicators"])
    states = [fr.objects[0].state for fr in own if fr.objects]
    assert states[0] == "unknown"  # until enough evidence (min_score) has been collected
    assert "carried" in states and states[-1] == "abandoned"


def test_rules_beat_the_placeholder_on_random_scenes():
    skel = yaml.safe_load((ROOT / "configs" / "behavior_skeleton.yaml").read_text())
    for i in range(3):
        s = generate_scene(1, i, SYN, IND)
        r = owner_accuracy(rules.compute_ownership(s.tracks, CFG, IND["indicators"]), s.ownership)
        p = owner_accuracy(
            nearest_person.compute_ownership(s.tracks, skel, IND["indicators"]), s.ownership
        )
        assert r >= 0.8 and r >= p
