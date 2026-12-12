"""annotation_audit on files in MEVA's real KPF format: lower-case types, objects listed as actors,
and an object listed BEFORE the person (as in 2018-03-05.14-00-00.14-05-00.school.G421)."""

import csv

from behavior.actions.annotation_audit import audit, person_actor, read_split

CLIP = "2018-03-05.14-00-00.14-05-00.school.G421"
TYPES = (
    "- {'types': {'cset3': {'other': 1.0}, 'id1': 14}}\n"
    "- {'types': {'cset3': {'person': 1.0}, 'id1': 13}}\n"
    "- {'types': {'cset3': {'person': 1.0}, 'id1': 20}}\n"
    "- {'types': {'cset3': {'person': 1.0}, 'id1': 21}}\n"
    "- {'types': {'cset3': {'bag': 1.0}, 'id1': 30}}\n"
)
ACTS = (
    "- {'meta': 'x'}\n"
    "- {'act': {'act2': {'person_picks_up_object': 1.0}, 'actors': [{'id1': 14, 'timespan': "
    "[{'tsr0': [10, 20]}]}, {'id1': 13, 'timespan': [{'tsr0': [10, 20]}]}], 'id2': 3, "
    "'timespan': [{'tsr0': [10, 20]}]}}\n"
    "- {'act': {'act2': {'person_transfers_object': 1.0}, 'actors': [{'id1': 20, 'timespan': "
    "[{'tsr0': [30, 60]}]}, {'id1': 21, 'timespan': [{'tsr0': [30, 60]}]}], 'id2': 4, "
    "'timespan': [{'tsr0': [30, 60]}]}}\n"
    "- {'act': {'act2': {'person_puts_down_object': 1.0}, 'actors': [{'id1': 30, 'timespan': "
    "[{'tsr0': [70, 80]}]}], 'id2': 5, 'timespan': [{'tsr0': [70, 80]}]}}\n"
)


def test_object_listed_first_is_replaced_by_the_person(tmp_path):
    ann = tmp_path / "ann" / "kitware" / "2018-03-05" / "14"
    ann.mkdir(parents=True)
    (ann / f"{CLIP}.types.yml").write_text(TYPES)
    (ann / f"{CLIP}.activities.yml").write_text(ACTS)
    splits = tmp_path / "splits"
    splits.mkdir()
    cols = ["window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label"]
    rows = {
        "train": [["w0", CLIP, 3, 14, 10, 20, "pick_up"], ["w1", CLIP, 4, 20, 30, 60, "transfer"]],
        "val": [["w2", CLIP, 5, 30, 70, 80, "put_down"]],
        "test": [],
    }
    for s, rs in rows.items():
        with open(splits / f"{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rs)
    r = audit(tmp_path / "ann", read_split(splits))
    assert r["corrected_actor"] == {"w0": 13, "w1": 20, "w2": None}
    assert r["rows_actor_changed"] == 1
    assert r["rows_without_person_actor"] == ["w2"]
    assert r["kept_actor_not_person_by_split"]["train"] == {"n": 2, "not_person": 1}
    assert r["kept_actor_type_by_class"]["pick_up"] == {"other": 1}
    assert r["person_actors_per_activity"]["transfer"] == {2: 1}


def test_person_actor_is_case_insensitive_to_file_order_only():
    assert person_actor([5, 6], {5: "bag", 6: "person"}) == 6
    assert person_actor([5], {5: "other"}) is None
