"""MEVA person-object pairs: tiny hand-written KPF files in MEVA's real layout, no downloads."""

import json

import pytest

from behavior.ownership import meva_pairs
from contracts.schemas import TracksFrame

CFG = meva_pairs.load_config()
TRAIN_CLIP = "2018-03-05.14-00-00.14-05-00.school.G421"  # hour 2018-03-05.14 -> train
VAL_CLIP = "2018-03-05.13-10-00.13-15-00.hospital.G341"  # hour 2018-03-05.13 -> val
TEST_CLIP = "2018-03-11.13-55-00.14-00-00.school.G330"  # golden, hour in test

# id 1, 2, 3: people; 10: bag; 11: "other" object; 20: vehicle
TYPES = {1: "person", 2: "person", 3: "person", 10: "bag", 11: "other", 20: "vehicle"}


def write_clip(root, clip, acts):
    d = root / "DIVA-phase-2" / "MEVA" / "kitware" / clip.split(".")[0] / clip
    d.mkdir(parents=True)
    types = [f"- {{'types': {{'cset3': {{'{t}': 1.0}}, 'id1': {i}}}}}\n" for i, t in TYPES.items()]
    (d / f"{clip}.types.yml").write_text("".join(types))
    geom = []
    for f in range(0, 120):
        boxes = {1: (100, 100, 160, 300), 2: (400, 100, 460, 300), 10: (150, 260, 180, 300),
                 11: (440, 260, 470, 300), 20: (600, 100, 900, 300)}  # fmt: skip
        if f >= 90:
            boxes[3] = (700, 100, 760, 300)  # person 3 arrives after the activities + 2 s context
        for tid, (x1, y1, x2, y2) in boxes.items():
            geom.append(f"- {{'geom': {{'g0': '{x1} {y1} {x2} {y2}', 'id0': 0, 'id1': {tid}, "
                        f"'keyframe': True, 'ts0': {f}}}}}\n")  # fmt: skip
    (d / f"{clip}.geom.yml").write_text("".join(geom))
    lines = ["- {'meta': 'fake'}\n"]
    for i, (name, actors, (s, e)) in enumerate(acts):
        al = ", ".join(f"{{'id1': {a}, 'timespan': [{{'tsr0': [{s}, {e}]}}]}}" for a in actors)
        lines.append(f"- {{'act': {{'act2': {{'{name}': 1.0}}, 'actors': [{al}], 'id2': {i}, "
                     f"'timespan': [{{'tsr0': [{s}, {e}]}}]}}}}\n")  # fmt: skip
    (d / f"{clip}.activities.yml").write_text("".join(lines))


@pytest.fixture
def ann(tmp_path):
    root = tmp_path / "annotation"
    write_clip(root, TRAIN_CLIP, [
        ("person_picks_up_object", [10, 1], (0, 20)),  # object listed first, as in half of MEVA
        ("person_transfers_object", [1, 11, 2], (21, 40)),
        ("person_carries_heavy_object", [20, 2], (0, 30)),  # vehicle: not a belonging
        ("person_sits_down", [1], (0, 10)),  # not an object activity
    ])  # fmt: skip
    write_clip(root, VAL_CLIP, [("person_puts_down_object", [2, 11], (0, 30))])
    write_clip(root, TEST_CLIP, [("person_puts_down_object", [1, 10], (0, 30))])
    return root


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_train_pairs_find_the_person_by_type_and_skip_vehicles(ann, tmp_path):
    out = tmp_path / "out"
    stats = meva_pairs.build(ann, "train", out, CFG, golden={TEST_CLIP})
    rows = read_jsonl(out / "train" / "pairs.jsonl")
    assert {r["video_id"] for r in rows} == {TRAIN_CLIP}  # val and test clips not included
    pick = [r for r in rows if r["label"] == "pick_up"]
    assert [(r["person_id"], r["object_id"], r["role"]) for r in pick] == [(1, 10, "actor")]
    assert pick[0]["distractors"] == [2]  # person 3 only appears later
    transfer = sorted((r["person_id"], r["object_id"], r["role"])
                      for r in rows if r["label"] == "transfer")  # fmt: skip
    assert transfer == [(1, 11, "party"), (2, 11, "party")]
    assert not any(r["label"] == "carry" for r in rows)
    assert stats["skipped_no_kept_object (vehicle)"] == 1
    assert stats["clips"] == 1 and stats["activities"] == 3


def test_tracks_are_contract_valid_at_sample_fps_without_vehicles(ann, tmp_path):
    out = tmp_path / "out"
    meva_pairs.build(ann, "val", out, CFG, golden={TEST_CLIP})
    frames = [
        TracksFrame.model_validate(r) for r in read_jsonl(out / "val" / VAL_CLIP / "tracks.jsonl")
    ]
    step = CFG["video_fps"] // CFG["sample_fps"]
    assert [fr.frame for fr in frames] == list(range(0, 120, step))
    assert frames[1].t == pytest.approx(step / CFG["video_fps"])
    assert {t.cls for fr in frames for t in fr.tracks} == {"person", "bag", "other"}


def test_test_split_and_golden_clips_need_final_eval(ann, tmp_path):
    with pytest.raises(SystemExit):
        meva_pairs.build(ann, "test", tmp_path / "out", CFG, golden={TEST_CLIP})
    stats = meva_pairs.build(ann, "test", tmp_path / "out", CFG, golden={TEST_CLIP},
                             final_eval=True)  # fmt: skip
    assert stats["clips"] == 1


def test_a_golden_clip_outside_test_is_an_error(ann, tmp_path):
    with pytest.raises(ValueError, match="golden"):
        meva_pairs.build(ann, "train", tmp_path / "out", CFG, golden={TRAIN_CLIP})


def test_split_groups_match_the_frozen_csvs():
    groups = meva_pairs.split_of_groups()
    assert groups["2018-03-05.14"] == "train" and groups["2018-03-05.13"] == "val"
    assert groups["2018-03-11.13"] == "test"
