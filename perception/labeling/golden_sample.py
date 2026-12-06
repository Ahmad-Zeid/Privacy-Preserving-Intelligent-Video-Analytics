"""Draw the golden test set from the held-out MEVA clips, reproducibly from a seed (P2).

    uv run python -m perception.labeling.golden_sample --meva-root ../meva-data-repo

Writes (paths in configs/labeling/golden_sample.yaml):
  (A) detection frames: ~100 frames on the 20 s SAM 3 grid, sites in proportion to their clips,
      in labeling order (label_order): any first N rows are a proportional random sample;
  (B) tracking windows: 6 random 10 s windows at 5 fps that contain an annotated person;
  (C) event clips: chosen by hand, copied from the config and marked as such;
  plus golden_clips.txt, the union of the three.
Only (B) reads MEVA annotations (to check for people). Each part has its own random generator, so
changing one part never changes the others.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml

from perception.labeling.golden_candidates import (
    ANNOTATIONS,
    find_annotation,
    read_person_frames,
    read_types,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/labeling/golden_sample.yaml"

PersonFrames = Callable[[str], dict[int, set[int]]]  # clip -> frame -> person IDs


def site(clip: str) -> str:
    return clip.split(".")[3]


def duration(clip: str) -> int:
    """Seconds, from the clip name: 2018-03-07.11-00-01.11-05-01.school.G421 -> 300."""

    def secs(t: str) -> int:
        h, m, s = map(int, t.split("-"))
        return h * 3600 + m * 60 + s

    _, start, end = clip.split(".")[:3]
    return secs(end) - secs(start)


def by_site(clips: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for c in sorted(set(clips)):
        groups[site(c)].append(c)
    return dict(sorted(groups.items()))


def site_sequence(total: int, sizes: dict[str, int]) -> list[str]:
    """Which site each of the first `total` items goes to, in proportion to `sizes`.

    Webster / Sainte-Laguë: the next item goes to the site with the largest size / (2 * items + 1)
    (ties: site name). Any prefix is itself proportional, and asking for more items only appends."""
    have = dict.fromkeys(sizes, 0)
    seq = []
    for _ in range(total):
        s = max(sorted(sizes), key=lambda k: sizes[k] / (2 * have[k] + 1))
        have[s] += 1
        seq.append(s)
    return seq


def allocate(total: int, sizes: dict[str, int]) -> dict[str, int]:
    seq = site_sequence(total, sizes)
    return {k: seq.count(k) for k in sizes}


def site_frames(clips: list[str], every: int, rng: random.Random) -> Iterator[tuple[str, int]]:
    """Endless random (clip, second) stream for one site: every clip once, in a random order, at a
    random grid time, before any clip comes again (at a time it has not had yet)."""
    left = {c: list(range(0, duration(c), every)) for c in clips}
    while any(left.values()):
        order = sorted(clips)
        rng.shuffle(order)
        for clip in order:
            if left[clip]:
                t = rng.choice(left[clip])
                left[clip].remove(t)
                yield clip, t


def sample_detection(clips: list[str], cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Frames in the order they are drawn: `label_order` 1..N. The first N rows are what
    `frames: N` would give, so labeling can stop early and `frames` can grow without changing
    earlier rows. Each site has its own generator."""
    groups = by_site(clips)
    every, fps = cfg["detection"]["every_seconds"], cfg["fps"]
    streams = {
        s: site_frames(c, every, random.Random(f"{seed}-detection-{s}")) for s, c in groups.items()
    }
    rows = []
    sizes = {k: len(v) for k, v in groups.items()}
    for i, s in enumerate(site_sequence(cfg["detection"]["frames"], sizes), 1):
        clip, t = next(streams[s])
        rows.append({"label_order": i, "clip": clip, "site": s, "time_s": t, "frame": t * fps})
    return rows


def window_frames(start_s: int, cfg: dict[str, Any]) -> list[int]:
    t, fps = cfg["tracking"], cfg["fps"]
    step = fps // t["sample_fps"]
    return [start_s * fps + k * step for k in range(t["window_seconds"] * t["sample_fps"])]


def sample_tracking(
    clips: list[str], cfg: dict[str, Any], seed: int, person_frames: PersonFrames
) -> list[dict[str, Any]]:
    rng = random.Random(f"{seed}-tracking")
    t = cfg["tracking"]
    groups = by_site(clips)
    rows = []
    for s, n in allocate(t["clips"], {k: len(v) for k, v in groups.items()}).items():
        order = groups[s][:]
        rng.shuffle(order)
        skipped: list[str] = []
        for clip in order:
            if sum(r["site"] == s for r in rows) == n:
                break
            people = person_frames(clip)
            last = duration(clip) - t["window_seconds"]
            starts = [
                st
                for st in range(0, last + 1, t["start_step_seconds"])
                if any(people.get(f) for f in window_frames(st, cfg))
            ]
            if not starts:
                skipped.append(clip)
                continue
            start = rng.choice(starts)
            rows.append(
                {
                    "clip": clip,
                    "site": s,
                    "start_s": start,
                    "end_s": start + t["window_seconds"],
                    "sample_fps": t["sample_fps"],
                    "replaced": " ".join(skipped),  # clips drawn before it with no person
                }
            )
            skipped = []
        if sum(r["site"] == s for r in rows) < n:
            raise ValueError(f"{s}: not enough clips with an annotated person")
    return rows


def event_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{**e, "site": site(e["clip"]), "selection": "deliberate"} for e in cfg["events"]]


def draw(cfg: dict[str, Any], clips: list[str], person_frames: PersonFrames) -> dict[str, list]:
    events = event_rows(cfg)
    if bad := sorted({e["clip"] for e in events} - set(clips)):
        raise ValueError(f"event clips not in the held-out list: {bad}")
    parts = {
        "detection": sample_detection(clips, cfg, cfg["seed"]),
        "tracking": sample_tracking(clips, cfg, cfg["seed"], person_frames),
        "events": events,
    }
    parts["clips"] = sorted({r["clip"] for rows in parts.values() for r in rows})
    return parts


def meva_person_frames(meva_root: str | Path, sources: list[str]) -> PersonFrames:
    ann_root = Path(meva_root) / ANNOTATIONS

    def load(clip: str) -> dict[int, set[int]]:
        acts = find_annotation(ann_root, sources, clip)
        if acts is None:
            raise FileNotFoundError(f"{clip}: no MEVA annotation under {ann_root}")
        stem = str(acts)[: -len("activities.yml")]
        people = {i for i, t in read_types(Path(stem + "types.yml")).items() if t == "person"}
        return read_person_frames(Path(stem + "geom.yml"), people)

    return load


def write(parts: dict[str, list], outputs: dict[str, str], root: Path = REPO) -> None:
    for name in ("detection", "tracking", "events"):
        rows = parts[name]
        with open(root / outputs[name], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    (root / outputs["clips"]).write_text("".join(c + "\n" for c in parts["clips"]), newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--meva-root", required=True, help="clone of meva-data-repo")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    clips = (REPO / cfg["clips"]).read_text().split()
    parts = draw(cfg, clips, meva_person_frames(a.meva_root, cfg["sources"]))
    write(parts, cfg["outputs"])
    for name in ("detection", "tracking", "events"):
        counts = defaultdict(int)
        for r in parts[name]:
            counts[r["site"]] += 1
        print(f"{name}: {len(parts[name])} rows, by site {dict(sorted(counts.items()))}")
    print(f"golden_clips.txt: {len(parts['clips'])} clips")


if __name__ == "__main__":
    main()
