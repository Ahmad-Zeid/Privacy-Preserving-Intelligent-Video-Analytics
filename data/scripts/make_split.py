"""
make_split.py - build and freeze the Team 2 MEVA train/val/test split (P2).

Follows data/scripts/README.md and data/splits/README.md:
  * takes --data-root (default $DATA_ROOT)
  * idempotent: if the split files already exist it does nothing
    (that is what "frozen" means; pass --force only if the team agrees)
  * writes one CSV per split (train.csv, val.csv, test.csv), IDs only, no media

Each CSV row is one action window (a track-centred clip):
  window_id, clip_id, act_id, actor_id, start_frame, end_frame, label

How it splits: by DATE + HOUR groups (never by window). Every camera filming the
same hour lands in the same split, so one moment can't leak between splits.
The BALANCE classes decide which split a group goes to; classes outside BALANCE
follow their group. Among TRIES seeded arrangements it keeps the one where every
BALANCE class is closest to 70/15/15. It stops if a clip has duplicate annotation
files.

One run rebuilds the frozen split exactly:
  v1 = original v0 rows unchanged (w000000…) + enter/exit rows appended after them.
Golden clips are checked after assignment (not excluded): their groups must land in
test. Pass --golden to enable the check.

Usage (from the repo root):
  python data/scripts/make_split.py --data-root C:/Users/PC/Documents \
      --golden data/splits/golden_clips.txt
"""

import argparse
import collections
import csv
import glob
import os
import random

import yaml

# Order matches P1's configs/actions/stgcn_pose.yaml minus phone; late fusion adds
# probabilities by position so this order must not change.
# Only the BALANCE classes decide which split a group goes to; changing BALANCE,
# SEED, TRIES or RATIOS moves clips, so don't.
CLASSES = {
    "person_picks_up_object": "pick_up",
    "person_puts_down_object": "put_down",
    "person_carries_heavy_object": "carry",
    "person_transfers_object": "transfer",
    "person_enters_scene_through_structure": "enter",
    "person_exits_scene_through_structure": "exit",
    "person_sits_down": "sit_down",
    "person_stands_up": "stand_up",
}
# the 6 classes the frozen split was balanced on (v0); the others follow their group
BALANCE = ("pick_up", "put_down", "carry", "transfer", "sit_down", "stand_up")
SEED = 2026
TRIES = 200  # seeded arrangements tried; the most balanced one is kept
RATIOS = (0.70, 0.15, 0.15)  # train / val / test, measured in windows
SPLITS = ("train", "val", "test")
COLUMNS = ["window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label"]

REPO_SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")


def clip_name(path):
    # 2018-03-07.16-50-00.16-55-00.school.G330.activities.yml
    #   -> 2018-03-07.16-50-00.16-55-00.school.G330
    return os.path.basename(path).replace(".activities.yml", "")


def read_person_ids(activities_path):
    """Track IDs whose type is person, from the clip's types.yml (same folder)."""
    with open(activities_path.replace(".activities.yml", ".types.yml")) as f:
        docs = yaml.safe_load(f) or []
    people = set()
    for entry in docs:
        t = entry.get("types") if isinstance(entry, dict) else None
        if t and any(str(k).lower() == "person" for k in (t.get("cset3") or {})):
            people.add(t["id1"])
    return people


def read_activities(path):
    """Yield one dict per kept activity in a KPF activities.yml file."""
    people = read_person_ids(path)
    with open(path) as f:
        docs = yaml.safe_load(f) or []
    for entry in docs:
        act = entry.get("act") if isinstance(entry, dict) else None
        if not act:
            continue  # skip 'meta' lines
        names = act.get("act2") or act.get("act3") or {}
        name = next(iter(names), None) if isinstance(names, dict) else names
        if name not in CLASSES:
            continue
        start, end = act["timespan"][0]["tsr0"]
        actors = [a["id1"] for a in act.get("actors", [])]
        yield {
            "act_id": act.get("id2"),
            "actor_id": next((x for x in actors if x in people), actors[0] if actors else ""),
            "label": CLASSES[name],
            "start_frame": int(start),
            "end_frame": int(end),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-root",
        default=os.environ.get("DATA_ROOT"),
        help="folder that contains meva-data-repo (default $DATA_ROOT)",
    )
    p.add_argument(
        "--ann",
        default="meva-data-repo/annotation",
        help="annotation folder, relative to --data-root",
    )
    p.add_argument(
        "--golden",
        default=None,
        help="txt file, one golden clip ID per line (checked, not excluded)",
    )
    p.add_argument("--out", default=REPO_SPLITS, help="default: data/splits")
    p.add_argument("--force", action="store_true", help="overwrite an existing (frozen) split")
    args = p.parse_args()

    if not args.data_root:
        raise SystemExit("Give --data-root or set $DATA_ROOT.")

    out_files = {s: os.path.join(args.out, f"{s}.csv") for s in SPLITS}
    if all(os.path.exists(f) for f in out_files.values()) and not args.force:
        print("Split already exists in", os.path.abspath(args.out), "- frozen, nothing to do.")
        return

    golden = set()
    if args.golden:
        golden = {line.strip() for line in open(args.golden) if line.strip()}

    ann_dir = os.path.join(args.data_root, args.ann)
    files = sorted(glob.glob(os.path.join(ann_dir, "**", "*.activities.yml"), recursive=True))
    names_seen = collections.Counter(clip_name(f) for f in files)
    dups = sorted(n for n, c in names_seen.items() if c > 1)
    if dups:
        raise SystemExit(
            f"{len(dups)} clips have more than one activities.yml (e.g. {dups[0]}). "
            "Pick one annotation version per clip with --ann before splitting."
        )

    # BALANCE windows drive the group assignment; extra windows follow their group
    windows, extra = [], []
    for path in files:
        clip = clip_name(path)
        for a in read_activities(path):
            date, start = clip.split(".")[:2]  # 2018-03-07, 16-50-00
            a.update(clip_id=clip, group=f"{date}.{start[:2]}")
            if a["label"] in BALANCE:
                windows.append(a)
            else:
                extra.append(a)

    if not windows:
        raise SystemExit(
            f"No BALANCE windows found under {ann_dir} - check the path and YAML format."
        )

    # ---- group = date + hour (all cameras filming the same hour stay together,
    # so one moment seen from several views can't leak between splits)
    groups = collections.defaultdict(collections.Counter)  # group -> label counts
    for w in windows:
        groups[w["group"]][w["label"]] += 1
    labels = sorted(BALANCE)
    class_total = collections.Counter(w["label"] for w in windows)

    def score(assign):
        # sum of squared gaps between each class's share and the 70/15/15 target
        err = 0.0
        for lab in labels:
            got = collections.Counter()
            for g, s in assign.items():
                got[s] += groups[g][lab]
            for s, r in zip(SPLITS, RATIOS, strict=True):
                err += (got[s] / class_total[lab] - r) ** 2
        return err

    def greedy(order):
        # biggest groups first; each goes where it reduces the error most
        assign, have = {}, {s: collections.Counter() for s in SPLITS}
        for g in order:
            best = None
            for s in SPLITS:
                e = 0.0
                for lab in labels:
                    for s2, r in zip(SPLITS, RATIOS, strict=True):
                        n = have[s2][lab] + (groups[g][lab] if s2 == s else 0)
                        e += (n / class_total[lab] - r) ** 2
                if best is None or e < best[0]:
                    best = (e, s)
            assign[g] = best[1]
            have[best[1]].update(groups[g])
        return assign

    rng = random.Random(SEED)
    names = sorted(groups)
    best_assign, best_err = None, None
    for _ in range(TRIES):
        rng.shuffle(names)
        order = sorted(names, key=lambda g: -sum(groups[g].values()) * rng.uniform(0.5, 1.5))
        a = greedy(order)
        e = score(a)
        if best_err is None or e < best_err:
            best_assign, best_err = a, e
    split_of_group = best_assign

    # ---- golden check (groups must land in test)
    if golden:
        not_in_test = []
        for clip in sorted(golden):
            parts = clip.split(".")
            if len(parts) < 2:
                continue
            g = f"{parts[0]}.{parts[1][:2]}"
            if g in split_of_group and split_of_group[g] != "test":
                not_in_test.append(clip)
        msg = f"golden clips: {len(golden)}, not in test: {len(not_in_test)}"
        if not_in_test:
            msg += f"  e.g. {not_in_test[0]}"
        print(msg)

    os.makedirs(args.out, exist_ok=True)
    writers, handles = {}, {}
    for s in SPLITS:
        handles[s] = open(out_files[s], "w", newline="")
        writers[s] = csv.DictWriter(handles[s], fieldnames=COLUMNS, extrasaction="ignore")
        writers[s].writeheader()

    # write BALANCE windows first (ids w000000…) — these must stay byte-identical to v0
    for i, w in enumerate(windows):
        w["window_id"] = f"w{i:06d}"
        writers[split_of_group[w["group"]]].writerow(w)

    # write extra windows (enter/exit) after, ids continuing from len(windows)
    next_id = len(windows)
    skipped_extra = collections.Counter()
    for w in extra:
        if w["group"] not in split_of_group:
            skipped_extra[w["label"]] += 1
            continue
        w["window_id"] = f"w{next_id:06d}"
        next_id += 1
        writers[split_of_group[w["group"]]].writerow(w)

    for h in handles.values():
        h.close()

    # ---- report
    all_written = windows + [w for w in extra if w["group"] in split_of_group]
    print(f"annotation files: {len(files)}")
    print(f"seed={SEED}  tries={TRIES}  grouped_by=date+hour  groups={len(groups)}")
    for s in SPLITS:
        n = sum(1 for v in split_of_group.values() if v == s)
        print(f"  {s}: {n} date-hour groups")
    print(f"\n{'class':<10}{'train':>14}{'val':>14}{'test':>14}")
    all_labels_ordered = list(CLASSES.values())
    for lab in [*all_labels_ordered, "TOTAL"]:
        c = collections.Counter(
            split_of_group[w["group"]] for w in all_written if lab == "TOTAL" or w["label"] == lab
        )
        n = sum(c.values())
        cells = "".join(f"{c[s]:>7} ({100 * c[s] / n if n else 0:4.1f}%)" for s in SPLITS)
        print(f"{lab:<10}{cells}")
    if skipped_extra:
        print(f"\nskipped (group not in assignment): {dict(skipped_extra)}")
    print("\nWarning sign: any class with < ~10 test windows -> discuss dropping it.")
    print("Wrote:", ", ".join(os.path.abspath(f) for f in out_files.values()))


if __name__ == "__main__":
    main()
