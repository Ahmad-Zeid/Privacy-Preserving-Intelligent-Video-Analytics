"""Labeling-time log: one stopwatch time per CVAT job, split over its frames."""

import csv

import pytest

from perception.active_learning.select import REUSED, combine, pick
from perception.active_learning.timelog import (
    frame_minutes,
    read_frame_log,
    read_log,
    strategy_minutes,
    write_frame_log,
    write_template,
)


@pytest.fixture
def rows():
    picks = {  # a/0 is picked by both: it is in the random job only
        "random": pick({"a/0.jpg": 0.9, "b/0.jpg": 0.5}, n=2),
        "least_confident": pick({"a/0.jpg": 0.9, "c/0.jpg": 0.5, "d/0.jpg": 0.4}, n=3),
    }
    return combine(picks, ["random", "least_confident"])


def filled(tmp_path, rows, minutes):
    path = tmp_path / "timing_log.csv"
    write_template(path, 1, rows)
    with open(path, newline="") as f:
        lines = list(csv.DictReader(f))
    for line, m in zip(lines, minutes, strict=True):
        line["minutes"] = m
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    return path


def test_template_has_one_row_per_job_with_its_frame_count(tmp_path, rows):
    write_template(tmp_path / "t.csv", 1, rows)
    with open(tmp_path / "t.csv", newline="") as f:
        got = [(r["round"], r["job"], r["frames"]) for r in csv.DictReader(f)]
    assert got == [("1", "random", "2"), ("1", "least_confident", "2")]


def test_job_time_is_split_evenly_over_its_frames(tmp_path, rows):
    log = read_log(filled(tmp_path, rows, ["10", "6"]), rows)
    per_frame = {r["frame"]: r for r in frame_minutes(log, rows)}
    assert per_frame["a/0.jpg"]["minutes"] == 5.0 and per_frame["c/0.jpg"]["minutes"] == 3.0
    assert per_frame["a/0.jpg"]["strategies"] == "random;least_confident"


def test_a_shared_frame_counts_for_both_strategies(tmp_path, rows):
    log = read_log(filled(tmp_path, rows, ["10", "6"]), rows)
    assert strategy_minutes(log, rows) == {"random": 10.0, "least_confident": 11.0}  # 5 + 3 + 3


def test_frame_log_is_written(tmp_path, rows):
    log = read_log(filled(tmp_path, rows, ["10", "6"]), rows)
    write_frame_log(tmp_path / "frame_minutes.csv", frame_minutes(log, rows))
    with open(tmp_path / "frame_minutes.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4  # every picked frame once


@pytest.mark.parametrize(("minutes", "error"), [(["10", ""], "minutes"), (["10", "0"], "minutes")])
def test_missing_or_zero_minutes_are_refused(tmp_path, rows, minutes, error):
    with pytest.raises(ValueError, match=error):
        read_log(filled(tmp_path, rows, minutes), rows)


def test_a_job_with_the_wrong_frame_count_is_refused(tmp_path, rows):
    path = filled(tmp_path, rows, ["10", "6"])
    text = path.read_text().replace("least_confident,2", "least_confident,3")
    path.write_text(text)
    with pytest.raises(ValueError, match="least_confident"):
        read_log(path, rows)


@pytest.fixture
def reused_rows():
    """Round 2: a/0 was labeled in round 1 and is picked again by both strategies."""
    picks = {
        "random": pick({"a/0.jpg": 0.9, "b/0.jpg": 0.5}, n=2),
        "least_confident": pick({"a/0.jpg": 0.9, "c/0.jpg": 0.5}, n=2),
    }
    return combine(picks, ["random", "least_confident"], labeled={"a/0.jpg"})


EARLIER = {"a/0.jpg": {"round": 1, "minutes": 4.0}}


def test_a_reused_frame_counts_its_original_minutes_for_each_strategy(tmp_path, reused_rows):
    log = read_log(filled(tmp_path, reused_rows, ["2", "3"]), reused_rows)  # jobs: b/0, c/0
    assert strategy_minutes(log, reused_rows, EARLIER) == {
        "random": 2.0 + 4.0,
        "least_confident": 3.0 + 4.0,
    }


def test_the_frame_log_marks_reused_frames_and_their_round(tmp_path, reused_rows):
    log = read_log(filled(tmp_path, reused_rows, ["2", "3"]), reused_rows)
    per_frame = frame_minutes(log, reused_rows, EARLIER, round_no=2)
    assert [(r["frame"], r["job"], r["reused_from_round"]) for r in per_frame] == [
        ("b/0.jpg", "random", ""),
        ("c/0.jpg", "least_confident", ""),
        ("a/0.jpg", REUSED, 1),
    ]
    reused = per_frame[-1]
    assert reused["round"] == 2 and reused["minutes"] == 4.0
    assert reused["strategies"] == "random;least_confident"


def test_reading_a_frame_log_back_gives_only_the_frames_labeled_in_it(tmp_path, reused_rows):
    log = read_log(filled(tmp_path, reused_rows, ["2", "3"]), reused_rows)
    write_frame_log(tmp_path / "f.csv", frame_minutes(log, reused_rows, EARLIER, round_no=2))
    assert read_frame_log(tmp_path / "f.csv") == {  # `filled` writes a round-1 log
        "b/0.jpg": {"round": 1, "minutes": 2.0},
        "c/0.jpg": {"round": 1, "minutes": 3.0},
    }


def test_a_reused_frame_without_its_original_minutes_is_refused(tmp_path, reused_rows):
    log = read_log(filled(tmp_path, reused_rows, ["2", "3"]), reused_rows)
    with pytest.raises(ValueError, match="a/0.jpg"):
        strategy_minutes(log, reused_rows, {})
