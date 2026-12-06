"""Split-alternative helpers (decision 0008), on made-up clips and windows."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "simulate_split_alternatives", ROOT / "data/scripts/simulate_split_alternatives.py"
)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

CRIT = {
    "test_clip_share": [0.15, 0.40],
    "test_sites": ["school", "bus"],
    "min_windows_valid_and_test": {"transfer": 1},
}


def clip(date, start, end, site="school", cam="G1"):
    return f"2018-03-{date}.{start}.{end}.{site}.{cam}"


def test_halfday_blocks_split_only_with_a_big_enough_gap():
    far = [clip("07", "10-55-00", "11-00-00"), clip("07", "16-50-00", "16-55-00")]
    near = [clip("11", "11-55-00", "12-00-00"), clip("11", "13-30-00", "13-35-00")]
    groups = sim.halfday_groups(far + near, split_hour=13, min_gap_hours=2)
    assert [groups[c] for c in far] == ["2018-03-07.am", "2018-03-07.pm"]
    assert [groups[c] for c in near] == ["2018-03-11", "2018-03-11"]  # 1.5 h apart: one block


def test_buffer_drops_train_and_valid_next_to_a_test_hour_only():
    w = lambda c: {"clip_id": c, "label": "transfer"}  # noqa: E731
    split = {
        "train": [w(clip("07", "12-00-00", "12-05-00")), w(clip("07", "14-00-00", "14-05-00"))],
        "val": [w(clip("08", "11-00-00", "11-05-00"))],  # same hour, other date: kept
        "test": [w(clip("07", "11-00-00", "11-05-00"))],
    }
    out = sim.drop_buffer(split, hours=1)
    assert [r["clip_id"] for r in out["train"]] == [clip("07", "14-00-00", "14-05-00")]
    assert out["val"] == split["val"] and out["test"] == split["test"]


def test_best_by_date_meets_the_criteria_or_says_so():
    rows = []
    for date, site, n in (
        ("01", "school", 6),
        ("02", "bus", 2),
        ("03", "school", 2),
        ("04", "bus", 1),
    ):
        for k in range(n):
            c = clip(date, f"10-{k:02d}-00", f"10-{k + 5:02d}-00", site)
            rows += [{"clip_id": c, "label": "transfer"}, {"clip_id": c, "label": "carry"}]
    split = sim.best_by_date(rows, (0.7, 0.15, 0.15), CRIT)
    assert sim.meets(split, CRIT)
    test_dates = {sim.date_of(r["clip_id"]) for r in split["test"]}
    assert not test_dates & {sim.date_of(r["clip_id"]) for r in split["train"] + split["val"]}
    with pytest.raises(ValueError, match="no date assignment"):
        sim.best_by_date(rows, (0.7, 0.15, 0.15), CRIT | {"test_sites": ["hospital"]})
