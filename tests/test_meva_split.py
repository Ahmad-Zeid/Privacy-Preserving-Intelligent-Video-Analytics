"""Integrity tests for the MEVA split. Skipped if data/splits/*.csv are missing."""

import csv
import importlib
import sys
from pathlib import Path

import pytest

SPLITS_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"
SPLIT_FILES = {s: SPLITS_DIR / f"{s}.csv" for s in ("train", "val", "test")}

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in SPLIT_FILES.values()),
    reason="data/splits/*.csv not present",
)


def _load_rows() -> list[dict]:
    rows = []
    for split, path in SPLIT_FILES.items():
        with open(path, newline="") as f:
            rows.extend(dict(r, split=split) for r in csv.DictReader(f))
    return rows


def test_no_group_in_two_splits():
    group_split: dict[str, str] = {}
    for row in _load_rows():
        date, start = row["clip_id"].split(".")[:2]
        g = f"{date}.{start[:2]}"
        if g in group_split:
            assert (
                group_split[g] == row["split"]
            ), f"Group {g} appears in both {group_split[g]} and {row['split']}"
        group_split[g] = row["split"]


def test_window_ids_unique():
    ids = [row["window_id"] for row in _load_rows()]
    assert len(ids) == len(set(ids)), "Duplicate window_ids found"


def test_labels_match_classes():
    scripts_dir = str(Path(__file__).resolve().parents[1] / "data" / "scripts")
    sys.path.insert(0, scripts_dir)
    make_split = importlib.import_module("make_split")
    expected = set(make_split.CLASSES.values())
    actual = {row["label"] for row in _load_rows()}
    missing = expected - actual
    extra = actual - expected
    assert (
        actual == expected
    ), f"Labels in split do not match CLASSES.\n  missing: {missing}\n  extra: {extra}"


def test_no_golden_clips_in_train_or_val():
    golden_path = SPLITS_DIR / "golden_clips.txt"
    if not golden_path.exists():
        pytest.skip("golden_clips.txt not present")
    golden = {line.strip() for line in golden_path.read_text().splitlines() if line.strip()}
    for row in _load_rows():
        if row["split"] in ("train", "val"):
            assert (
                row["clip_id"] not in golden
            ), f"Golden clip {row['clip_id']} found in {row['split']}"
