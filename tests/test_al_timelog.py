"""Labeling-time log: one stopwatch time per CVAT job, split over its frames."""

import csv

import pytest

from perception.active_learning.select import combine, pick
from perception.active_learning.timelog import (
    frame_minutes,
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


def test_a_frame_reused_from_an_earlier_round_costs_nothing_this_round(tmp_path):
    picks = {
        "random": pick({"a/0.jpg": 0.9, "b/0.jpg": 0.5}, n=2),
        "least_confident": pick({"a/0.jpg": 0.9, "c/0.jpg": 0.5}, n=2),
    }
    rows = combine(picks, ["random", "least_confident"], labeled={"a/0.jpg"})
    log = read_log(filled(tmp_path, rows, ["2", "3"]), rows)
    assert strategy_minutes(log, rows) == {"random": 2.0, "least_confident": 3.0}
    assert [r["frame"] for r in frame_minutes(log, rows)] == ["b/0.jpg", "c/0.jpg"]
