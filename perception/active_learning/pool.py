"""The frames active learning may pick from: training frames SAM 3 already labeled (P2).

    from perception.active_learning.pool import load_pool
    pool, teacher = load_pool(cfg, data_root, exclude=frames_this_strategy_already_has)

The pool is the train split of the SAM 3 pseudo-labels (`pseudo_labels` in the config). A frame from
a golden, validation or test clip stops everything with an error instead of being skipped quietly.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from perception.active_learning.labels import as_frames, merge_classes
from perception.labeling.sam3_labels import REPO

SPLITS = REPO / "data/splits"
HELD_OUT_LISTS = ("golden_clips.txt", "detector_valid.txt", "detector_test.txt")
HELD_OUT_CSVS = ("golden_detection_frames.csv", "golden_tracking_windows.csv", "golden_events.csv")


def held_out_clips(splits: Path = SPLITS) -> set[str]:
    """Every clip that must never be trained on: golden A/B/C, validation and test."""
    held = {c for f in HELD_OUT_LISTS for c in (splits / f).read_text().split()}
    for name in HELD_OUT_CSVS:
        with open(splits / name, newline="") as f:
            held |= {row["clip"] for row in csv.DictReader(f)}
    return held


def clip_of(file_name: str) -> str:
    """SAM 3 saves frames as <clip>/<frame>.jpg: the clip is the folder."""
    parts = Path(file_name).parts
    if len(parts) < 2:
        raise ValueError(f"{file_name} is not in a clip folder")
    return parts[0]


def build_pool(
    file_names: Iterable[str],
    train_clips: set[str],
    held_out: set[str],
    exclude: Iterable[str] = (),
    every: int = 1,
) -> list[str]:
    """Frames of training clips, every `every`-th of each clip, minus `exclude`; sorted."""
    by_clip: dict[str, list[str]] = defaultdict(list)
    for name in file_names:
        clip = clip_of(name)
        if clip in held_out:
            raise ValueError(f"{name}: {clip} is a golden, validation or test clip")
        if clip not in train_clips:
            raise ValueError(f"{name}: {clip} is not a training clip")
        by_clip[clip].append(name)
    done = set(exclude)
    return sorted(
        name for names in by_clip.values() for name in sorted(names)[::every] if name not in done
    )


def load_pool(
    cfg: dict[str, Any],
    data_root: str | Path,
    held_out: set[str] | None = None,
    exclude: Iterable[str] = (),
) -> tuple[list[str], dict[str, dict[str, list]]]:
    """The pool, and SAM 3's boxes for every pool frame in the config's classes (the teacher)."""
    path = Path(data_root) / cfg["pseudo_labels"] / "train/_annotations.coco.json"
    coco = merge_classes(json.loads(path.read_text()), cfg["classes"], cfg["merge"])
    train = set((REPO / cfg["train_clips"]).read_text().split())
    held = held_out_clips() if held_out is None else held_out
    teacher = as_frames(coco)
    pool = build_pool(teacher, train, held, exclude, cfg["pool_every"])
    return pool, {f: teacher[f] for f in pool}
