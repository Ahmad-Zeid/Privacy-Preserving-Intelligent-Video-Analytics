"""Labeling time: one stopwatch time per CVAT job, turned into minutes per frame and per strategy.

cvat.export_round writes <round>/cvat/timing_log.csv with one row per job and `minutes` empty.
Record ACTIVE minutes only (pause for breaks), as for golden A (golden detection guide §7).
A job's minutes are split evenly over its frames. A frame picked by two strategies is labeled once,
in the first strategy's job, and its minutes count for both strategies.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from perception.active_learning.select import REUSED, jobs

LOG = ["round", "job", "frames", "minutes", "labeler", "date", "notes"]
FRAME_LOG = ["round", "frame", "job", "strategies", "minutes"]


def write_template(path: str | Path, round_no: int, rows: list[dict[str, Any]]) -> None:
    """One row per CVAT job of the round, with its frame count; minutes left to fill in."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, LOG)
        w.writeheader()
        for job, frames in jobs(rows).items():
            w.writerow({"round": round_no, "job": job, "frames": len(frames)})


def read_log(path: str | Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{job: row}, checked against the round's picks: every job once, right frame count, minutes."""
    with open(path, newline="") as f:
        log = list(csv.DictReader(f))
    expected = {job: len(frames) for job, frames in jobs(rows).items()}
    if sorted(r["job"] for r in log) != sorted(expected):
        raise ValueError(f"{path}: jobs {[r['job'] for r in log]}, expected {sorted(expected)}")
    out = {}
    for r in log:
        if int(r["frames"]) != expected[r["job"]]:
            raise ValueError(
                f"{r['job']}: {r['frames']} frames logged, the job has {expected[r['job']]}"
            )
        try:
            minutes = float(r["minutes"])
        except ValueError:
            minutes = 0.0
        if minutes <= 0:
            raise ValueError(f"{r['job']}: minutes must be a positive number, got {r['minutes']!r}")
        out[r["job"]] = r | {"minutes": minutes}
    return out


def frame_minutes(
    log: dict[str, dict[str, Any]], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Every picked frame once: its job's minutes / the job's frame count."""
    strategies: dict[str, list[str]] = {}
    for r in rows:
        strategies.setdefault(r["frame"], []).append(r["strategy"])
    out = []
    for job, frames in jobs(rows).items():
        for f in frames:
            out.append({"round": log[job]["round"], "frame": f, "job": job})
            out[-1] |= {"strategies": ";".join(strategies[f])}
            out[-1]["minutes"] = log[job]["minutes"] / len(frames)
    return out


def strategy_minutes(
    log: dict[str, dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, float]:
    """Labeling minutes of each strategy's picks; a shared frame counts for each strategy.

    A frame reused from an earlier round (job REUSED) costs nothing this round: its minutes are
    in the frame log of the round where it was labeled.
    """
    per_frame = {r["frame"]: r["minutes"] for r in frame_minutes(log, rows)}
    out: dict[str, float] = {}
    for r in rows:
        cost = 0.0 if r["job"] == REUSED else per_frame[r["frame"]]
        out[r["strategy"]] = out.get(r["strategy"], 0.0) + cost
    return {k: round(v, 4) for k, v in out.items()}


def write_frame_log(path: str | Path, per_frame: list[dict[str, Any]]) -> None:
    """frame_minutes as a CSV (round, frame, job, strategies, minutes)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FRAME_LOG)
        w.writeheader()
        w.writerows(per_frame)
