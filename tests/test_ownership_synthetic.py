"""Synthetic ownership scenes: valid records, reproducible, and the right labels per story."""

import copy
import json

import pytest

from behavior.ownership import synthetic
from contracts.schemas import OwnershipFrame, TracksFrame

CFG, IND = synthetic.load_config()
MIN_S = IND["indicators"]["abandoned_object"]["min_duration_s"]


def scene(story=None, new_id_prob=None, index=1, **scene_cfg):
    cfg = copy.deepcopy(CFG)
    cfg["scene"].update(scene_cfg)
    if new_id_prob is not None:
        cfg["tracker"]["new_id_on_return_prob"] = new_id_prob
    stories = None if story is None else [story]
    return synthetic.generate_scene(0, index, cfg, IND, stories, None if story is None else 0)


def timeline(s):
    """[(t, owner, state)] each time the (single) bag's owner or state changes."""
    out = []
    for fr in s.ownership:
        for o in fr.objects:
            if not out or out[-1][1:] != (o.owner_track_id, o.state):
                out.append((fr.t, o.owner_track_id, o.state))
    return out


def test_records_follow_the_contracts_and_stay_in_the_image():
    s = scene()
    w, h = CFG["camera"]["image_wh"]
    for fr in s.tracks:
        TracksFrame.model_validate_json(fr.model_dump_json())
        for tr in fr.tracks:
            assert 0 <= tr.bbox[0] < tr.bbox[2] <= w and 0 <= tr.bbox[1] < tr.bbox[3] <= h
            assert (tr.kpts is not None) == (tr.cls == "person")
    for fr in s.ownership:
        OwnershipFrame.model_validate_json(fr.model_dump_json())
    assert len(s.tracks) == len(s.ownership)


def test_same_seed_and_index_give_the_same_scene():
    a, b = scene(index=3), scene(index=3)
    assert [f.model_dump() for f in a.tracks] == [f.model_dump() for f in b.tracks]
    assert a.meta == b.meta
    assert a.meta != scene(index=4).meta


def test_left_bag_goes_carried_attended_unattended_abandoned():
    tl = timeline(scene("drop_leave"))
    assert [state for _, _, state in tl] == ["carried", "attended", "unattended", "abandoned"]
    assert len({owner for _, owner, _ in tl}) == 1
    assert tl[3][0] - tl[2][0] >= MIN_S - 1e-6  # abandoned only after min_duration_s away


@pytest.mark.parametrize("new_id_prob", [0.0, 1.0])
def test_owner_back_after_15_s_keeps_the_bag(new_id_prob):
    s = scene("drop_return", new_id_prob, return_gap_s=[15.0])
    ids = s.meta["track_ids"]["person"]["0"]
    tl = timeline(s)
    assert tl[-1][2] == "carried"  # picked the bag up again
    if new_id_prob == 0.0:  # hand-corrected IDs: one owner throughout
        assert ids == [ids[0]] and {o for _, o, _ in tl} == {ids[0]}
    else:  # tracker gave a new ID on return: the truth follows the person to the new ID
        assert len(ids) == 2
        assert tl[0][1] == ids[0] and tl[-1][1] == ids[1]


def test_handoff_moves_ownership_to_the_receiver():
    s = scene("handoff")
    giver = s.meta["track_ids"]["person"]["0"][0]
    receiver = s.meta["track_ids"]["person"]["1"][0]
    tl = timeline(s)
    assert (tl[0][1], tl[-1][1]) == (giver, receiver)
    assert tl[-1][0] == pytest.approx(s.meta["stories"][0]["t_transfer"], abs=0.1)


def test_bag_taken_by_stranger_keeps_its_owner():
    s = scene("taken_by_stranger")
    owner = s.meta["track_ids"]["person"]["0"][0]
    tl = timeline(s)
    assert {o for _, o, _ in tl} == {owner}
    assert [st for _, _, st in tl].count("carried") == 1  # only before the put-down


def test_cli_writes_one_folder_per_scene(tmp_path, capsys):
    synthetic.main(["--n", "2", "--seed", "7", "--out-dir", str(tmp_path)])
    metas = [json.loads(line) for line in (tmp_path / "scenes.jsonl").read_text().splitlines()]
    assert [m["video_id"] for m in metas] == ["syn-7-00000", "syn-7-00001"]
    for m in metas:
        for name in ("tracks.jsonl", "true_ownership.jsonl"):
            assert (tmp_path / m["video_id"] / name).stat().st_size > 0
    assert "2 scenes" in capsys.readouterr().out
