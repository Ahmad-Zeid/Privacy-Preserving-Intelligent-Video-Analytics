"""Labeling time: one stopwatch time per CVAT job, turned into minutes per frame and per strategy.

cvat.export_round writes <round>/cvat/timing_log.csv with one row per job and `minutes` empty.
Record ACTIVE minutes only (pause for breaks), as for golden A (golden detection guide §7).
A job's minutes are split evenly over its frames. A frame picked by two strategies is labeled once,
in the first strategy's job, and its minutes count for both strategies. The same holds across
rounds: a frame labeled in an earlier round is reused, and its original minutes count again for
the strategy that picks it later (the frame log marks it with `reused_from_round`).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from perception.active_learning.select import REUSED, jobs

LOG = ["round", "job", "frames", "minutes", "labeler", "date", "notes"]
FRAME_LOG = ["round", "frame", "job", "strategies", "minutes", "reused_from_round"]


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
    log: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    earlier: dict[str, dict[str, Any]] | None = None,
    round_no: int | None = None,
) -> list[dict[str, Any]]:
    """Every picked frame once: its job's minutes / the job's frame count.

    A frame reused from an earlier round (job REUSED) comes last with its ORIGINAL minutes from
    `earlier` ({frame: {round, minutes}}, read_frame_log of the earlier rounds) and the round it
    was labeled in (`reused_from_round`; empty for frames labeled this round). Summing human time
    over rounds: count only rows with an empty `reused_from_round`.
    """
    strategies: dict[str, list[str]] = {}
    for r in rows:
        strategies.setdefault(r["frame"], []).append(r["strategy"])
    out = []
    for job, frames in jobs(rows).items():
        for f in frames:
            out.append({"round": int(log[job]["round"]), "frame": f, "job": job})
            out[-1] |= {"strategies": ";".join(strategies[f])}
            out[-1] |= {"minutes": log[job]["minutes"] / len(frames), "reused_from_round": ""}
    if round_no is None and out:
        round_no = out[0]["round"]
    earlier = earlier or {}
    for f in dict.fromkeys(r["frame"] for r in rows if r["job"] == REUSED):
        if f not in earlier:
            raise ValueError(
                f"{f} is reused from an earlier round, but no round's log has its minutes"
            )
        out.append({"round": round_no, "frame": f, "job": REUSED})
        out[-1] |= {"strategies": ";".join(strategies[f]), "minutes": earlier[f]["minutes"]}
        out[-1]["reused_from_round"] = earlier[f]["round"]
    return out


def strategy_minutes(
    log: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    earlier: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Labeling minutes of each strategy's picks; a frame counts in full for every strategy that
    picked it: shared in this round, or reused from an earlier round (its original minutes)."""
    per_frame = {r["frame"]: r["minutes"] for r in frame_minutes(log, rows, earlier)}
    out: dict[str, float] = {}
    for r in rows:
        out[r["strategy"]] = out.get(r["strategy"], 0.0) + per_frame[r["frame"]]
    return {k: round(v, 4) for k, v in out.items()}


def read_frame_log(path: str | Path) -> dict[str, dict[str, Any]]:
    """{frame: {round, minutes}} of the frames LABELED in that round (reused rows are skipped)."""
    with open(path, newline="") as f:
        return {
            r["frame"]: {"round": int(r["round"]), "minutes": float(r["minutes"])}
            for r in csv.DictReader(f)
            if not r["reused_from_round"]
        }


def write_frame_log(path: str | Path, per_frame: list[dict[str, Any]]) -> None:
    """frame_minutes as a CSV (round, frame, job, strategies, minutes, reused_from_round)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FRAME_LOG)
        w.writeheader()
        w.writerows(per_frame)
