"""Split v2: P2's split v1 with the activity's person as the actor (P1 audit C1; proposed to P2).

python -m behavior.actions.split_v2 --ann-dir DIR [--v1 data/splits] [--out data/splits/v2]

Split v1 (`make_split.read_activities`) keeps `actors[0]`, which is often the activity's object
(MEVA lists people and objects in `actors` in no defined order). v2 changes ONE column:
`actor_id` becomes the first actor whose type is `person` (`annotation_audit.person_actor`).
Rows whose activity has no person actor are dropped (2 in v1, both train). Everything else,
window_id, clip_id, act_id, start_frame, end_frame, label and the split, is copied unchanged, and
`check_invariance` proves it before anything is written.

Multi-person activities. MEVA defines no actor roles (KPF v4: actors are the participating
objects, unordered; person_transfers_object needs "two person tracks", no giver or receiver). Box
evidence agrees: on 162 train/val transfer rows in 34 clips, the object's box is held by the first
person at the start and by the second at the end in 43 activities, the reverse in 31 (the rest
have no object track or unclear boxes), so file order carries no role. A v2 transfer window
therefore follows one participant, giver or receiver, chosen by file order; the label means "takes
part in a transfer". One window per activity is kept so window IDs, counts and splits do not move.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from behavior.actions.annotation_audit import SPLITS, audit, read_split

FIELDS = ("window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label")
FIXED = tuple(f for f in FIELDS if f != "actor_id") + ("split",)


def derive(v1_rows: list[dict], corrected: dict[str, int | None]) -> tuple[list[dict], dict]:
    """v2 rows (same order) and a change summary; `corrected` = window_id -> person actor."""
    out, changed, dropped = [], [], []
    for r in v1_rows:
        a = corrected.get(r["window_id"])
        if a is None:
            dropped.append(r["window_id"])
            continue
        if str(a) != r["actor_id"]:
            changed.append(r["window_id"])
        out.append(dict(r, actor_id=str(a)))
    return out, {"changed_actor": changed, "dropped_no_person_actor": dropped}


def check_invariance(v1_rows: list[dict], v2_rows: list[dict], dropped: list[str]) -> dict:
    """v2 keeps every v1 window except `dropped`, with every column but actor_id unchanged."""
    v1 = {r["window_id"]: r for r in v1_rows}
    v2 = {r["window_id"]: r for r in v2_rows}
    problems = []
    if len(v2) != len(v2_rows):
        problems.append("duplicate window_id in v2")
    if set(v1) - set(v2) != set(dropped):
        problems.append(
            f"windows lost besides the dropped ones: {sorted(set(v1) - set(v2) - set(dropped))[:5]}"
        )
    if set(v2) - set(v1):
        problems.append(f"new windows: {sorted(set(v2) - set(v1))[:5]}")
    moved = [w for w in v2 if w in v1 and any(v1[w][k] != v2[w][k] for k in FIXED)]
    if moved:
        problems.append(f"{len(moved)} windows changed a fixed column, e.g. {moved[:5]}")
    return {
        "ok": not problems,
        "problems": problems,
        "v1_rows": len(v1_rows),
        "v2_rows": len(v2_rows),
        "dropped": sorted(dropped),
        "per_split": {
            s: {
                "v1": sum(r["split"] == s for r in v1_rows),
                "v2": sum(r["split"] == s for r in v2_rows),
            }
            for s in SPLITS
        },
    }


def write(v2_rows: list[dict], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        with open(out_dir / f"{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows({k: r[k] for k in FIELDS} for r in v2_rows if r["split"] == s)


def build(ann_dir: str | Path, v1_dir: str | Path, out_dir: str | Path | None = None) -> dict:
    """Derive, check and (if `out_dir`) write split v2. Raises if the invariance check fails."""
    v1 = read_split(v1_dir)
    rep = audit(ann_dir, v1)
    if rep["missing_annotation_files"]:
        raise FileNotFoundError(f"no KPF files for {rep['missing_annotation_files'][:5]}")
    v2, changes = derive(v1, rep["corrected_actor"])
    inv = check_invariance(v1, v2, changes["dropped_no_person_actor"])
    if not inv["ok"]:
        raise AssertionError(f"split v2 invariance failed: {inv['problems']}")
    if out_dir is not None:
        write(v2, out_dir)
    by_split = {s: 0 for s in SPLITS}
    split_of = {r["window_id"]: r["split"] for r in v1}
    for w in changes["changed_actor"]:
        by_split[split_of[w]] += 1
    return {
        "invariance": inv,
        "changed_actor_by_split": by_split,
        "changed_actor": len(changes["changed_actor"]),
        "kept_actor_not_person_by_split": rep["kept_actor_not_person_by_split"],
        "person_actors_per_activity": rep["person_actors_per_activity"],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--v1", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("data/splits/v2"))
    a = p.parse_args(argv)
    print(json.dumps(build(a.ann_dir, a.v1, a.out), indent=1))


if __name__ == "__main__":
    main()
