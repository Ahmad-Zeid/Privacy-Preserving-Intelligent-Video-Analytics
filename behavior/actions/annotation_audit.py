"""Real-data audit of the split's actor choice against MEVA's KPF annotations (P1 audit, gate G1).

python -m behavior.actions.annotation_audit --ann-dir DIR [--splits data/splits] [--out audit.json]

MEVA activities list every participating track in `actors`, people and objects alike, in no
defined order (KPF specification v4; MEVA Annotation Definitions: person_picks_up_object needs
"the person ... and the object(s)", person_carries_heavy_object "at least one person and one
object", person_transfers_object "two person tracks"). Track types are in <clip>.types.yml as
`cset3: {person: 1.0}` (lower case: person, vehicle, bicycle, bag, receptacle, other).

P2's split v1 (`make_split.read_activities`) keeps `actors[0]`, so a row's "person" can be the
object. This module reports, per split and class, how often the split's actor is not a person, and
gives the corrected actor for every row: the first actor whose type is `person` (rows with no
person actor have none). It reads annotations and split CSVs only; it never rewrites P2's files.
`ann_dir` may hold the KPF files in any sub-folder layout (searched recursively).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
PERSON = "person"
_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def read_types(path: str | Path) -> dict[int, str]:
    """track id -> lower-case type (`person`, `bag`, `other`, ...) from a KPF types.yml."""
    out = {}
    for d in yaml.load(Path(path).read_text(), Loader=_Loader) or []:
        t = d.get("types") if isinstance(d, dict) else None
        if t and t.get("cset3"):
            out[int(t["id1"])] = str(next(iter(t["cset3"]))).lower()
    return out


def read_actors(path: str | Path) -> dict[int, list[int]]:
    """activity id -> actor track ids, in file order, from a KPF activities.yml."""
    out = {}
    for d in yaml.load(Path(path).read_text(), Loader=_Loader) or []:
        a = d.get("act") if isinstance(d, dict) else None
        if a and a.get("id2") is not None:
            out[int(a["id2"])] = [int(x["id1"]) for x in a.get("actors", [])]
    return out


def person_actor(actors: list[int], types: dict[int, str]) -> int | None:
    """The first actor whose type is person, else None."""
    return next((i for i in actors if types.get(i) == PERSON), None)


def read_split(splits_dir: str | Path) -> list[dict]:
    rows = []
    for s in SPLITS:
        with open(Path(splits_dir) / f"{s}.csv", newline="") as f:
            rows += [dict(r, split=s) for r in csv.DictReader(f)]
    return rows


def audit(ann_dir: str | Path, rows: list[dict]) -> dict:
    """Actor-type report and corrected actors for split rows (see module docstring)."""
    files = {p.name: p for p in Path(ann_dir).rglob("*.yml")}
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)
    first_type: dict[str, Counter] = defaultdict(Counter)
    bad_by_split: Counter = Counter()
    n_by_split: Counter = Counter()
    persons_per_act: dict[str, Counter] = defaultdict(Counter)
    corrected, missing_files, changed = {}, [], 0
    for clip, rs in sorted(by_clip.items()):
        tp, ap = files.get(f"{clip}.types.yml"), files.get(f"{clip}.activities.yml")
        if tp is None or ap is None:
            missing_files.append(clip)
            continue
        types, acts = read_types(tp), read_actors(ap)
        for r in rs:
            actors = acts.get(int(r["act_id"]), [])
            kept = int(r["actor_id"]) if r["actor_id"] else None
            t = types.get(kept, "missing") if kept is not None else "none"
            first_type[r["label"]][t] += 1
            n_by_split[r["split"]] += 1
            bad_by_split[r["split"]] += t != PERSON
            persons_per_act[r["label"]][sum(types.get(i) == PERSON for i in actors)] += 1
            fix = corrected[r["window_id"]] = person_actor(actors, types)
            changed += fix is not None and fix != kept
    return {
        "rows": len(rows),
        "missing_annotation_files": missing_files,
        "kept_actor_type_by_class": {k: dict(v) for k, v in sorted(first_type.items())},
        "kept_actor_not_person_by_split": {
            s: {"n": n_by_split[s], "not_person": bad_by_split[s]} for s in SPLITS
        },
        "person_actors_per_activity": {
            k: dict(sorted(v.items())) for k, v in sorted(persons_per_act.items())
        },
        "rows_without_person_actor": sorted(w for w, a in corrected.items() if a is None),
        "rows_actor_changed": changed,
        "corrected_actor": corrected,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, help="write the full report (with corrected actors) here")
    a = p.parse_args(argv)
    r = audit(a.ann_dir, read_split(a.splits))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "corrected_actor"}, indent=1))


if __name__ == "__main__":
    main()
