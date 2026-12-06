"""List held-out MEVA clips with how busy they are, to pick the golden test set (P2).

    uv run python -m perception.labeling.golden_candidates --meva-root ../meva-data-repo --out c.csv

Reads MEVA's annotation files only (no video, CPU, ~2 minutes). One row per clip in the config's
clip list: site, camera, person tracks, object interactions by type, yes/no flags, and the busiest
10-second stretch (for labeling a continuous stretch with track IDs). Rows with the most
interactions come first.

MEVA boxes a person or object only while it is part of an activity, and usually gives the same
person a new track ID for each activity. So the person counts are track counts: an unboxed person is
missed and a person in several activities is counted several times. Compare clips with them; don't
read them as head counts.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/labeling/golden_candidates.yaml"
ANNOTATIONS = "annotation/DIVA-phase-2/MEVA"  # inside a clone of meva-data-repo

# One box per line: {'geom': {'g0': 'x1 y1 x2 y2', 'id0': 1, 'id1': 144, ..., 'ts0': 5599}}
RE_ID1 = re.compile(r"'?id1'?: (\d+)")
RE_TS0 = re.compile(r"'?ts0'?: (\d+)")


def find_annotation(ann_root: Path, sources: list[str], clip: str) -> Path | None:
    """The clip's activities.yml in one of the sources. Raises if more than one exists."""
    hits = [p for s in sources for p in (ann_root / s).rglob(f"{clip}.activities.yml")]
    if len(hits) > 1:
        raise ValueError(f"{clip}: {len(hits)} annotation versions: {hits}")
    return hits[0] if hits else None


def read_entries(path: Path, key: str) -> list[dict[str, Any]]:
    docs = yaml.safe_load(path.read_text()) or []
    return [d[key] for d in docs if isinstance(d, dict) and key in d]


def read_types(path: Path) -> dict[int, str]:
    """Track ID -> type (person, bag, other, vehicle, bicycle)."""
    return {t["id1"]: next(iter(t["cset3"])).lower() for t in read_entries(path, "types")}


def read_activities(path: Path) -> list[tuple[str, int, int]]:
    """(activity name, first frame, last frame) per activity."""
    out = []
    for a in read_entries(path, "act"):
        name = next(iter(a.get("act2") or a.get("act3") or {}), None)
        if name:
            start, end = a["timespan"][0]["tsr0"]
            out.append((name, int(start), int(end)))
    return out


def read_person_frames(path: Path, people: set[int]) -> dict[int, set[int]]:
    """Frame -> IDs of the people boxed in it. Geometry files are large, so no YAML parser."""
    frames: dict[int, set[int]] = defaultdict(set)
    with open(path) as f:
        for line in f:
            a, t = RE_ID1.search(line), RE_TS0.search(line)
            if a and t and int(a.group(1)) in people:
                frames[int(t.group(1))].add(int(a.group(1)))
    return frames


def busiest_window(
    person_frames: dict[int, set[int]],
    interactions: list[tuple[int, int]],
    fps: int,
    seconds: float,
    step: float,
) -> tuple[float, float, int, int]:
    """(start s, end s, person tracks, interactions) of the window with the most interactions, then
    the most person tracks, then the earliest start. Person tracks = distinct IDs boxed in it;
    interactions = interaction activities overlapping it."""
    last = max([*person_frames, *(e for _, e in interactions), 0])
    length, hop = round(seconds * fps), max(1, round(step * fps))
    best = (-1, -1, 0)
    for start in range(0, max(1, last - length + 2), hop):
        end = start + length - 1
        people = set().union(*(person_frames.get(f, ()) for f in range(start, end + 1)))
        n_act = sum(s <= end and e >= start for s, e in interactions)
        best = max(best, (n_act, len(people), -start))
    n_act, n_people, start = best[0], best[1], -best[2]
    return start / fps, (start + length) / fps, n_people, n_act


def describe_clip(clip: str, ann_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    date, start, _, site, camera = clip.split(".")
    row: dict[str, Any] = {"clip": clip, "date": date, "start": start, "site": site}
    row["camera"] = camera
    acts_path = find_annotation(ann_root, cfg["sources"], clip)
    if acts_path is None:
        return {**row, "problem": "no annotation"}
    stem = str(acts_path)[: -len("activities.yml")]
    types = read_types(Path(stem + "types.yml"))
    people = {i for i, t in types.items() if t == "person"}
    person_frames = read_person_frames(Path(stem + "geom.yml"), people)
    groups = {name: col for col, names in cfg["interactions"].items() for name in names}
    acts = read_activities(acts_path)
    counts = Counter(groups[n] for n, _, _ in acts if n in groups)
    spans = [(s, e) for n, s, e in acts if n in groups]
    kinds = Counter(types.values())
    row |= {
        "person_tracks": len(people),
        "max_person_boxes_in_a_frame": max(map(len, person_frames.values()), default=0),
        "bags": kinds["bag"],
        "other_objects": kinds["other"],
        "interactions": len(spans),
        **{col: counts[col] for col in cfg["interactions"]},
        **{f: "yes" if any(counts[c] for c in cols) else "no" for f, cols in cfg["flags"].items()},
    }
    w = busiest_window(
        person_frames, spans, cfg["fps"], cfg["window_seconds"], cfg["window_step_seconds"]
    )
    keys = ["busy_start_s", "busy_end_s", "busy_person_tracks", "busy_interactions"]
    row |= dict(zip(keys, w, strict=True))
    return {**row, "problem": ""}


def list_candidates(meva_root: str | Path, config: str | Path = CONFIG) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(Path(config).read_text())
    clips = (REPO / cfg["clips"]).read_text().split()
    ann_root = Path(meva_root) / ANNOTATIONS
    if not ann_root.is_dir():
        raise FileNotFoundError(f"no MEVA annotations under {ann_root}")
    rows = [describe_clip(c, ann_root, cfg) for c in clips]
    return sorted(rows, key=lambda r: (-r.get("interactions", -1), -r.get("person_tracks", 0)))


def summary(rows: list[dict[str, Any]], flags: list[str]) -> str:
    lines = [f"{len(rows)} clips, {sum(bool(r['problem']) for r in rows)} with a problem"]
    lines += [f"{f}: {sum(r.get(f) == 'yes' for r in rows)} clips" for f in flags]
    by_site: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_site[r["site"]][r["camera"]] += 1
    for site, cams in sorted(by_site.items()):
        lines.append(f"{site}: {sum(cams.values())} clips, cameras {dict(sorted(cams.items()))}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--meva-root", default=os.environ.get("MEVA_ROOT"), help="meva-data-repo clone")
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--out", help="CSV path (default: print to the screen)")
    a = p.parse_args()
    if not a.meva_root:
        raise SystemExit("Give --meva-root (a clone of meva-data-repo) or set $MEVA_ROOT.")
    rows = list_candidates(a.meva_root, a.config)
    out = open(a.out, "w", newline="") if a.out else sys.stdout
    writer = csv.DictWriter(out, fieldnames=list(max(rows, key=len)))
    writer.writeheader()
    writer.writerows(rows)
    if a.out:
        out.close()
    flags = list(yaml.safe_load(Path(a.config).read_text())["flags"])
    print(summary(rows, flags), file=sys.stderr)


if __name__ == "__main__":
    main()
