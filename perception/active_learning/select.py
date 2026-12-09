"""Pick the frames to label this round, from each strategy's scores (P2).

    from perception.active_learning.select import combine, pick, write_round
    picks = {name: pick(scores[name], n=cfg["frames_per_round"], max_per_clip=cfg["max_per_clip"],
                        seed=f"{cfg['seed']}-{round}") for name in cfg["strategies"]}
    write_round(out_dir, round, combine(picks, cfg["strategies"]), cfg)

Each strategy takes its top N, at most `max_per_clip` frames from one clip. A frame two strategies
picked is labeled once: it goes in the CVAT job of the first strategy in `order` (its `job`), and
its labeling time counts for both.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from perception.active_learning.pool import clip_of
from perception.active_learning.strategies import random_scores
from perception.detector.train import git_commit
from perception.labeling.golden_prelabels import check_out_dir

COLUMNS = ["round", "strategy", "rank", "frame", "clip", "score", "job"]
REUSED = "reused"  # the `job` of a frame labeled in an earlier round: not labeled again


def pick(
    scores: dict[str, float], n: int, max_per_clip: int = 1, seed: int | str = 0
) -> list[dict[str, Any]]:
    """The n best frames, at most max_per_clip per clip; equal scores in a seeded random order."""
    tie = random_scores(scores, f"tie-{seed}")
    per_clip: Counter[str] = Counter()
    out = []
    for frame in sorted(scores, key=lambda f: (-scores[f], tie[f])):
        clip = clip_of(frame)
        if per_clip[clip] < max_per_clip:
            per_clip[clip] += 1
            out.append({"rank": len(out) + 1, "frame": frame, "clip": clip, "score": scores[frame]})
            if len(out) == n:
                return out
    raise ValueError(f"asked for {n} frames, only {len(out)} possible with {max_per_clip} per clip")


def combine(
    picks: dict[str, list[dict[str, Any]]], order: list[str], labeled: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """One row per (strategy, frame); `job` = the first strategy in `order` that picked it.

    `labeled`: frames already corrected in an earlier round (picked then by another strategy).
    Their `job` is REUSED: they go in no CVAT job and their earlier correction is used.
    """
    first: dict[str, str] = dict.fromkeys(labeled, REUSED)
    for name in order:
        for p in picks.get(name, []):
            first.setdefault(p["frame"], name)
    return [p | {"strategy": name, "job": first[p["frame"]]} for name in order for p in picks[name]]


def jobs(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The frames of each CVAT job: every picked frame once, in the job of its first strategy."""
    out: dict[str, list[str]] = {}
    for r in rows:
        if r["job"] == r["strategy"]:
            out.setdefault(r["job"], []).append(r["frame"])
    return out


def write_round(
    out_dir: str | Path,
    round_no: int,
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    inputs: dict[str, Any] | None = None,
) -> Path:
    """out_dir/picks.csv and out_dir/run.json (commit, config, seed, inputs, frames per job)."""
    out = Path(out_dir)
    check_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "picks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in COLUMNS if k != "round"} | {"round": round_no})
    run = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    run |= {"round": round_no, "seed": cfg["seed"], "config": cfg, "inputs": inputs or {}}
    run["picked"] = dict(Counter(r["strategy"] for r in rows))
    run["to_label"] = {job: len(frames) for job, frames in jobs(rows).items()}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return out
