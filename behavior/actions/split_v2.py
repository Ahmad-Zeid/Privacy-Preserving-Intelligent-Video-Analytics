"""Independent check of split v2, the corrected split P1 and P2 share (P1 audit C1; gate G2).

python -m behavior.actions.split_v2 --ann-dir DIR [--v1-ref a0efef8] [--v2 data/splits]

Split v2 is P2's `data/splits/{train,val,test}.csv` from commit df71769 (mms161,
`make_split.read_activities` takes the first actor whose type is `person`); v1 is the same files at
commit a0efef8. This module re-derives v2 from v1 and the pinned MEVA annotations with P1's own
code (`annotation_audit.person_actor`), never with P2's, and requires the result to equal the
committed v2 exactly: every column, row order, per split. It also proves the change is confined to
`actor_id`: window ids, clips, activity ids, spans, labels and split membership equal v1.

Rows whose activity lists no person keep v1's actor, as in P2's rule (2 rows, MEVA annotation
errors: a vehicle as the actor). They stay in the split so its row counts are as frozen;
`build_manifest.py` skips them, so no window is built from them.

Multi-person activities. MEVA defines no actor roles (KPF v4: actors are the participating
objects, unordered; person_transfers_object needs "two person tracks", no giver or receiver). Box
evidence agrees: on 162 train/val transfer rows in 34 clips, the object's box is held by the first
person at the start and by the second at the end in 43 activities, the reverse in 31 (the rest
have no object track or unclear boxes), so file order carries no role. A v2 transfer window
therefore follows one participant, giver or receiver; the label means "takes part in a transfer".
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

from behavior.actions.annotation_audit import SPLITS, audit, read_split

FIELDS = ("window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label")
FIXED = tuple(f for f in FIELDS if f != "actor_id") + ("split",)
V1_REF = "a0efef8"  # mms161, "split v1 adds enter/exit (8 classes)"


def read_split_at(ref: str, splits_path: str = "data/splits") -> list[dict]:
    """Split rows as committed at git `ref` (e.g. v1 at a0efef8), read with `git show`."""
    rows = []
    for s in SPLITS:
        text = subprocess.run(
            ["git", "show", f"{ref}:{splits_path}/{s}.csv"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        rows += [dict(r, split=s) for r in csv.DictReader(io.StringIO(text))]
    return rows


def derive(v1_rows: list[dict], corrected: dict[str, int | None]) -> tuple[list[dict], dict]:
    """v2 rows (same order): actor = first person actor; activities without one keep v1's."""
    out, changed, no_person = [], [], []
    for r in v1_rows:
        a = corrected.get(r["window_id"])
        if a is None:
            no_person.append(r["window_id"])
            out.append(dict(r))
            continue
        if str(a) != r["actor_id"]:
            changed.append(r["window_id"])
        out.append(dict(r, actor_id=str(a)))
    return out, {"changed_actor": changed, "no_person_actor": no_person}


def check_invariance(v1_rows: list[dict], v2_rows: list[dict]) -> dict:
    """v2 has exactly v1's windows, in v1's order, with every column but actor_id unchanged."""
    problems = []
    if [r["window_id"] for r in v1_rows] != [r["window_id"] for r in v2_rows]:
        problems.append("window ids or their order differ from v1")
    v1 = {r["window_id"]: r for r in v1_rows}
    moved = [
        r["window_id"]
        for r in v2_rows
        if r["window_id"] in v1 and any(v1[r["window_id"]][k] != r[k] for k in FIXED)
    ]
    if moved:
        problems.append(f"{len(moved)} windows changed a fixed column, e.g. {moved[:5]}")
    return {
        "ok": not problems,
        "problems": problems,
        "per_split": {s: sum(r["split"] == s for r in v2_rows) for s in SPLITS},
        "actor_changed_by_split": {
            s: sum(
                r["split"] == s and v1.get(r["window_id"], r)["actor_id"] != r["actor_id"]
                for r in v2_rows
            )
            for s in SPLITS
        },
    }


def compare(rebuilt: list[dict], committed: list[dict]) -> dict:
    """Exact equality, row by row and column by column (split included)."""
    cols = FIELDS + ("split",)
    diffs = [
        (a["window_id"], c)
        for a, b in zip(rebuilt, committed, strict=False)
        for c in cols
        if a.get(c) != b.get(c)
    ]
    same_len = len(rebuilt) == len(committed)
    return {
        "ok": same_len and not diffs,
        "rows_rebuilt": len(rebuilt),
        "rows_committed": len(committed),
        "differences": len(diffs),
        "examples": diffs[:10],
    }


def header_of(splits_dir: str | Path) -> dict[str, list[str]]:
    out = {}
    for s in SPLITS:
        with open(Path(splits_dir) / f"{s}.csv", newline="") as f:
            out[s] = next(csv.reader(f))
    return out


def verify(ann_dir: str | Path, v1_rows: list[dict], v2_dir: str | Path) -> dict:
    """Rebuild v2 from v1 + annotations with P1's code, compare with the committed v2."""
    rep = audit(ann_dir, v1_rows)
    if rep["missing_annotation_files"]:
        raise FileNotFoundError(f"no KPF files for {rep['missing_annotation_files'][:5]}")
    rebuilt, changes = derive(v1_rows, rep["corrected_actor"])
    committed = read_split(v2_dir)
    headers = header_of(v2_dir)
    out = {
        "rebuild_equals_committed": compare(rebuilt, committed),
        "header_ok": all(h == list(FIELDS) for h in headers.values()),
        "invariance_vs_v1": check_invariance(v1_rows, committed),
        "no_person_actor": changes["no_person_actor"],
        "changed_actor": len(changes["changed_actor"]),
        "person_actors_per_activity": rep["person_actors_per_activity"],
    }
    out["ok"] = bool(
        out["rebuild_equals_committed"]["ok"] and out["header_ok"] and out["invariance_vs_v1"]["ok"]
    )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--v1-ref", default=V1_REF, help="git commit of split v1")
    p.add_argument("--v2", type=Path, default=Path("data/splits"))
    a = p.parse_args(argv)
    r = verify(a.ann_dir, read_split_at(a.v1_ref), a.v2)
    print(json.dumps(r, indent=1))
    if not r["ok"]:
        raise SystemExit("split v2 check failed")


if __name__ == "__main__":
    main()
