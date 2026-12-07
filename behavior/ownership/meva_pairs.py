"""Person-object pairs from MEVA object activities, to train and check the ownership models.

For every MEVA clip of one split this writes:
- <out>/<split>/<clip>/tracks.jsonl: MEVA's ground-truth boxes in Team 1's format (persons and the
  object types in configs/ownership/meva_pairs.yaml, at sample_fps, no keypoints). The pair
  features, the rules baseline and the learned models read it exactly as they read Team 1's tracks,
  so these are the "hand-corrected tracks" of the work plan.
- <out>/<split>/pairs.jsonl: one line per (person, object) in each object activity (pick up, put
  down, carry, transfer): track IDs, frame span, and the other people seen near that time
  (distractors, i.e. negative pairs).
- <out>/<split>/summary.json: counts, and why activities were skipped.

The person and the object are told apart by their MEVA type (types.yml), never by their position in
the activity's actor list: MEVA lists the object first in about half of the object activities.
In a transfer MEVA does not say who gives and who receives, so both people get role "party".

Which clip is in which split comes from data/splits/{train,val,test}.csv: the split is by date and
hour, so a clip with no action window goes with the other clips of its hour. Golden clips and the
test split are refused unless --final-eval is given (final scoring only, never training or tuning).

python -m behavior.ownership.meva_pairs --split train \\
    --ann-root $DATA_ROOT/meva-annotation/annotation
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from contracts.schemas import Track, TracksFrame

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "ownership" / "meva_pairs.yaml"
SPLITS_DIR = ROOT / "data" / "splits"
SPLITS = ("train", "val", "test")

RE_ID1 = re.compile(r"'?id1'?: (\d+)")
RE_TS0 = re.compile(r"'?ts0'?: (\d+)")
RE_G0 = re.compile(r"'?g0'?: '?(\d+) (\d+) (\d+) (\d+)")
RE_TYPE = re.compile(r"'?cset3'?: \{\s*'?([A-Za-z_]+)'?")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def clip_group(clip: str) -> str:
    """2018-03-07.16-50-00.16-55-00.school.G330 -> 2018-03-07.16 (the split's date + hour unit)."""
    date, start = clip.split(".")[:2]
    return f"{date}.{start[:2]}"


def split_of_groups(splits_dir: Path = SPLITS_DIR) -> dict[str, str]:
    """date + hour group -> split, from the frozen split CSVs."""
    groups: dict[str, str] = {}
    for split in SPLITS:
        with open(splits_dir / f"{split}.csv", newline="") as f:
            for row in csv.DictReader(f):
                g = clip_group(row["clip_id"])
                if groups.setdefault(g, split) != split:
                    raise ValueError(f"group {g} is in both {groups[g]} and {split}")
    return groups


def read_types(path: Path) -> dict[int, str]:
    """MEVA track id -> type, lower case (person, bag, other, vehicle, ...)."""
    types = {}
    for line in path.open():
        a, t = RE_ID1.search(line), RE_TYPE.search(line)
        if a and t:
            types[int(a.group(1))] = t.group(1).lower()
    return types


def read_geom(path: Path, keep_frame) -> dict[int, list[tuple[int, tuple[int, ...]]]]:
    """frame -> [(track id, box)] for the frames where keep_frame(frame) is true."""
    per_frame = defaultdict(list)
    for line in path.open():
        a, t, g = RE_ID1.search(line), RE_TS0.search(line), RE_G0.search(line)
        if a and t and g and keep_frame(int(t.group(1))):
            per_frame[int(t.group(1))].append((int(a.group(1)), tuple(int(v) for v in g.groups())))
    return per_frame


def read_activities(path: Path, names: dict[str, str]) -> list[dict]:
    """The activities named in `names`: label, act_id, [start, end] frames and actor track ids."""
    acts = []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for entry in yaml.load(path.read_text(), Loader=loader) or []:
        act = entry.get("act") if isinstance(entry, dict) else None
        if not act:
            continue
        name = next(iter(act.get("act2") or {}), None)
        if name not in names:
            continue
        start, end = act["timespan"][0]["tsr0"]
        actors = [a["id1"] for a in act.get("actors", [])]
        acts.append({"label": names[name], "act_id": act.get("id2"), "span": (start, end),
                     "actors": actors})  # fmt: skip
    return acts


def clip_tracks(clip: str, types: dict, per_frame: dict, last_frame: int, cfg: dict):
    """tracks.jsonl records for one clip: one per sampled frame, persons and kept objects only."""
    step = cfg["video_fps"] // cfg["sample_fps"]
    keep = {"person", *cfg["object_types"]}
    frames, bad_boxes = [], 0
    for f in range(0, last_frame + 1, step):
        tracks = []
        for tid, (x1, y1, x2, y2) in sorted(per_frame.get(f, [])):
            cls = types.get(tid)
            if cls not in keep:
                continue
            if x2 <= x1 or y2 <= y1:
                bad_boxes += 1
                continue
            tracks.append(Track(track_id=tid, cls=cls, bbox=(x1, y1, x2, y2), score=1.0))
        frames.append(TracksFrame(video_id=clip, frame=f, t=round(f / cfg["video_fps"], 3),
                                  tracks=tracks))  # fmt: skip
    return frames, bad_boxes


def clip_pairs(clip: str, split: str, acts: list[dict], types: dict, frames, cfg: dict, stats):
    """pairs.jsonl rows for one clip's object activities; skipped activities counted in stats."""
    fps = cfg["video_fps"]
    ctx = round(cfg["distractor_context_s"] * fps)
    boxed = {fr.frame: {t.track_id for t in fr.tracks} for fr in frames}
    rows = []
    for act in acts:
        persons = [a for a in act["actors"] if types.get(a) == "person"]
        objects = [a for a in act["actors"] if types.get(a) in cfg["object_types"]]
        start, end = act["span"]
        if not persons:
            stats["skipped_no_person"] += 1
            continue
        if not objects:
            kinds = sorted({types.get(a, "unknown") for a in act["actors"]} - {"person"})
            stats[f"skipped_no_kept_object ({'/'.join(kinds) or 'none'})"] += 1
            continue
        near = set().union(*(ids for f, ids in boxed.items() if start - ctx <= f <= end + ctx))
        span_ids = [ids for f, ids in boxed.items() if start <= f <= end]
        distractors = sorted(t for t in near if types.get(t) == "person" and t not in persons)
        role = "party" if act["label"] == "transfer" and len(persons) > 1 else "actor"
        for p in persons:
            for o in objects:
                n_both = sum(p in ids and o in ids for ids in span_ids)
                if n_both == 0:
                    stats["skipped_pair_not_boxed_in_span"] += 1
                    continue
                rows.append({
                    "video_id": clip, "split": split, "act_id": act["act_id"],
                    "label": act["label"], "person_id": p, "object_id": o,
                    "object_type": types[o], "role": role,
                    "start_frame": start, "end_frame": end,
                    "t_start": round(start / fps, 3), "t_end": round(end / fps, 3),
                    "frames_both_boxed": n_both, "distractors": distractors,
                })  # fmt: skip
                stats[f"pairs_{act['label']}"] += 1
    return rows


def find_clips(ann_root: Path) -> dict[str, Path]:
    """clip name -> folder holding its activities/types/geom files."""
    clips = {}
    for p in sorted(ann_root.rglob("*.activities.yml")):
        name = p.name[: -len(".activities.yml")]
        if name in clips:
            raise ValueError(f"{name} has two annotation folders: {clips[name]} and {p.parent}")
        clips[name] = p.parent
    return clips


def build(
    ann_root: Path,
    split: str,
    out_dir: Path,
    cfg: dict,
    splits_dir: Path = SPLITS_DIR,
    golden: set[str] = frozenset(),
    final_eval: bool = False,
) -> Counter:
    if split == "test" and not final_eval:
        raise SystemExit("The test split is for final scoring only: pass --final-eval to build it.")
    groups = split_of_groups(splits_dir)
    clips = find_clips(ann_root)
    stats = Counter()
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    step = cfg["video_fps"] // cfg["sample_fps"]
    with open(split_dir / "pairs.jsonl", "w") as pairs_out:
        for clip, folder in clips.items():
            clip_split = groups.get(clip_group(clip))
            if clip_split is None:
                stats["clips_hour_not_in_split"] += 1
                continue
            if clip in golden and clip_split != "test":
                raise ValueError(f"golden clip {clip} is in {clip_split}, not test")
            if clip_split != split or (clip in golden and not final_eval):
                continue
            files = {k: folder / f"{clip}.{k}.yml" for k in ("activities", "types", "geom")}
            if not all(p.exists() for p in files.values()):
                stats["clips_missing_types_or_geom"] += 1
                continue
            types = read_types(files["types"])
            per_frame = read_geom(files["geom"], lambda f: f % step == 0)
            last = max(per_frame, default=0)
            frames, bad = clip_tracks(clip, types, per_frame, last, cfg)
            stats["invalid_boxes_dropped"] += bad
            acts = read_activities(files["activities"], cfg["activities"])
            rows = clip_pairs(clip, split, acts, types, frames, cfg, stats)
            (split_dir / clip).mkdir(exist_ok=True)
            with open(split_dir / clip / "tracks.jsonl", "w") as f:
                f.writelines(fr.model_dump_json() + "\n" for fr in frames)
            pairs_out.writelines(json.dumps(r) + "\n" for r in rows)
            stats["clips"] += 1
            stats["activities"] += len(acts)
    summary = {"split": split, "config": cfg, "counts": dict(sorted(stats.items()))}
    (split_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ann-root",
        type=Path,
        required=True,
        help="MEVA annotation folder (holds the *.activities/types/geom.yml files)",
    )
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "meva_pairs")
    ap.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    ap.add_argument("--golden", type=Path, default=SPLITS_DIR / "golden_clips.txt")
    ap.add_argument("--final-eval", action="store_true",
                    help="allow the test split and golden clips (final scoring only)")  # fmt: skip
    a = ap.parse_args(argv)
    golden = {s.strip() for s in a.golden.read_text().splitlines() if s.strip()}
    stats = build(a.ann_root, a.split, a.out_dir, load_config(), a.splits_dir, golden, a.final_eval)
    print(json.dumps(dict(sorted(stats.items())), indent=2))
    print("Wrote", a.out_dir / a.split)


if __name__ == "__main__":
    main()
