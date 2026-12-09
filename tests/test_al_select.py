"""Active-learning selection: top N per strategy, 1 frame per clip, shared frames labeled once."""

import csv
import json

import pytest

from perception.active_learning.select import REUSED, combine, jobs, pick, write_round
from perception.labeling.sam3_labels import REPO

SCORES = {"a/0.jpg": 0.9, "a/1.jpg": 0.8, "b/0.jpg": 0.7, "c/0.jpg": 0.6, "c/1.jpg": 0.95}


def test_pick_takes_the_highest_scores_one_frame_per_clip():
    got = pick(SCORES, n=3, max_per_clip=1)
    assert [p["frame"] for p in got] == ["c/1.jpg", "a/0.jpg", "b/0.jpg"]
    assert [p["rank"] for p in got] == [1, 2, 3]
    assert [p["clip"] for p in got] == ["c", "a", "b"]


def test_pick_can_allow_more_frames_per_clip():
    got = pick(SCORES, n=3, max_per_clip=2)
    assert [p["frame"] for p in got] == ["c/1.jpg", "a/0.jpg", "a/1.jpg"]


def test_pick_refuses_when_the_pool_has_too_few_clips():
    with pytest.raises(ValueError, match="only 3"):
        pick(SCORES, n=4, max_per_clip=1)


def test_ties_are_broken_the_same_way_for_the_same_seed():
    flat = {f"{c}/0.jpg": 0.5 for c in "abcdefgh"}
    first = [p["frame"] for p in pick(flat, n=4, seed=0)]
    assert first == [p["frame"] for p in pick(flat, n=4, seed=0)]
    assert first != [p["frame"] for p in pick(flat, n=4, seed=1)]


def test_a_shared_frame_goes_in_the_first_strategy_job_only():
    picks = {
        "random": pick({"a/0.jpg": 0.9, "b/0.jpg": 0.1}, n=2),
        "least_confident": pick({"a/0.jpg": 0.9, "c/0.jpg": 0.5}, n=2),
    }
    rows = combine(picks, order=["random", "least_confident"])
    shared = [r for r in rows if r["frame"] == "a/0.jpg"]
    assert [(r["strategy"], r["job"]) for r in shared] == [
        ("random", "random"),
        ("least_confident", "random"),
    ]
    assert jobs(rows) == {"random": ["a/0.jpg", "b/0.jpg"], "least_confident": ["c/0.jpg"]}


def test_write_round_saves_picks_and_run_record(tmp_path):
    rows = combine({"random": pick(SCORES, n=2)}, order=["random"])
    cfg = {"name": "al-test", "seed": 3}
    write_round(tmp_path, 1, rows, cfg, inputs={"pool_frames": 5})
    with open(tmp_path / "picks.csv", newline="") as f:
        saved = list(csv.DictReader(f))
    assert [r["frame"] for r in saved] == ["c/1.jpg", "a/0.jpg"]
    assert saved[0]["round"] == "1" and saved[0]["job"] == "random"
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["config"] == cfg and run["seed"] == 3 and run["round"] == 1
    assert run["inputs"] == {"pool_frames": 5}
    assert run["to_label"] == {"random": 2}
    assert run["git_commit"]


def test_write_round_refuses_a_folder_inside_the_repo():
    with pytest.raises(ValueError, match="inside the repo"):
        write_round(REPO / "perception", 1, [], {"seed": 0})


def test_a_frame_labeled_in_an_earlier_round_is_reused_not_labeled_again():
    picks = {
        "random": pick({"a/0.jpg": 0.9, "b/0.jpg": 0.1}, n=2),
        "least_confident": pick({"a/0.jpg": 0.9, "c/0.jpg": 0.5}, n=2),
    }
    rows = combine(picks, ["random", "least_confident"], labeled={"a/0.jpg"})
    assert {r["job"] for r in rows if r["frame"] == "a/0.jpg"} == {REUSED}
    assert jobs(rows) == {"random": ["b/0.jpg"], "least_confident": ["c/0.jpg"]}
