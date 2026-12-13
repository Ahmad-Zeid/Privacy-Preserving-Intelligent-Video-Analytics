"""D6 failure analysis: object presence per label, false-positive profile, near misses, D5 vs D6."""

import json
from collections import Counter

import pytest

from contracts.schemas import Event
from evaluation.team2 import golden_d6_analysis as ga

TYPES = ["abandoned_object", "handoff", "taken_by_non_owner", "unattended_object"]


def frame(t, tracks):
    return json.dumps({"video_id": "v", "frame": int(t * 10), "t": t, "tracks": tracks})


def box(i, cls):
    return {"track_id": i, "cls": cls, "bbox": [0, 0, 10, 10], "score": 0.9}


def test_object_presence_and_fp_profile(tmp_path):
    p = tmp_path / "tracks.jsonl"
    rows = [frame(t / 10, [box(1, "person"), box(7, "backpack")] if t < 30 else [box(1, "person")])
            for t in range(60)]  # fmt: skip
    p.write_text("\n".join(rows) + "\n")
    info, frames = ga.object_tracks(p)
    assert set(info) == {7} and info[7]["cls"] == Counter({"backpack": 30})
    ev = Event(event_id="e", video_id="v", type="unattended_object", t_start=2.0, t_end=4.0,
               confidence=1.0, evidence={"rule": "human_label"})  # fmt: skip
    assert ga.label_presence(ev, frames)["share_frames_with_object"] == pytest.approx(0.476, 1e-2)
    prof = ga.fp_profile({"video_id": "v", "type": "handoff", "t_start": 1.0, "objects": [7]}, info)
    assert prof["object_cls"] == ["backpack"] and prof["object_from_first_frame"]
    assert prof["object_track_s"] == 2.9


def test_near_misses_keep_only_same_type_within_30s():
    f = {"missed": [
        {"video_id": "v", "type": "handoff", "t_start": 10.0,
         "nearest_same_type": {"offset_s": -12.0}},
        {"video_id": "v", "type": "handoff", "t_start": 90.0,
         "nearest_same_type": {"offset_s": 45.0}},
        {"video_id": "v", "type": "handoff", "t_start": 99.0, "nearest_same_type": None},
    ]}  # fmt: skip
    assert [m["t_start"] for m in ga.near_misses(f)] == [10.0]


def run(tp):
    per = {t: {"n_true": 1, "tp": tp, "fp": 2, "fn": 1 - tp, "f1": 0.5 * tp} for t in TYPES}
    return {"per_type": per}


def test_compare_marks_only_handoff_types_comparable():
    d5 = {"results": {"gt/transformer": run(0), "gt/rules": run(0)}}
    d6 = {"results": {"team1/transformer": run(0), "team1/rules": run(1)}}
    rows = {r["type"]: r for r in ga.compare(d5, d6, TYPES)}
    assert rows["handoff"]["comparable"] and not rows["abandoned_object"]["comparable"]
    assert rows["abandoned_object"]["d6_rules"]["tp"] == 1


def test_refuses_runs_on_different_labels(tmp_path):
    for name, n in (("d5", 11), ("d6", 12)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "golden_eval.json").write_text(
            json.dumps({"truth": {"n": n}, "clips": ["v"], "results": {}})
        )
    with pytest.raises(SystemExit, match="not comparable"):
        ga.analyse(tmp_path / "d6", tmp_path / "d5", tmp_path / "t.jsonl", tmp_path)
