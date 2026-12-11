"""
build_manifest.py - P2's MEVA window manifest (windows.jsonl) for Team 2's action models.

Format: exactly the one in behavior/actions/pose_extract.py (P1's reader), one sample per line:
  sample_id, video, split, label, frames (~10 fps), person_boxes, object_candidates,
  object_source
plus two extra fields kept for traceability: clip_id, activity_span.

Source of truth for WHICH windows exist and their split: data/splits/{train,val,test}.csv
(written by make_split.py). This script only adds boxes and frames, so the manifest can never
disagree with the split.

Rules followed (from P1's README / audit):
  * ~10 fps: every 3rd frame of MEVA's 30 fps video (Team 1's sample rate).
  * Window: the annotated activity, widened symmetrically to at least MIN_SECONDS so the
    32-point / 10 fps model window has content, clipped to the video.
  * object_candidates = ALL non-person tracks boxed in that frame (MEVA annotations), never only
    the activity's own object -> object_source = "gt_all_objects" ("GT-object assisted").
  * person_boxes: the actor's box per frame, or null if not annotated in that frame.

Usage (from the repo root):
python data/scripts/build_manifest.py --data-root C:/Users/PC/Documents
Writes: <data-root>/manifests/meva_windows_<version>.jsonl  (boxes only, no media)
"""

import argparse
import collections
import csv
import glob
import json
import os
import re

FPS = 30  # MEVA ground-camera video
STEP = 3  # 30 fps -> 10 fps
MIN_SECONDS = 3.2  # 32 points at 10 fps (P1's window length)
SPLITS = ("train", "val", "test")
REPO_SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")

RE_ID1 = re.compile(r"'?id1'?: (\d+)")
RE_TS0 = re.compile(r"'?ts0'?: (\d+)")
RE_G0 = re.compile(r"'?g0'?: '?(\d+) (\d+) (\d+) (\d+)")
RE_TYPE = re.compile(r"'?cset3'?: \{\s*'?([A-Za-z_]+)'?")


def find_one(ann_dir, clip, kind):
    hits = glob.glob(os.path.join(ann_dir, "**", f"{clip}.{kind}.yml"), recursive=True)
    return hits[0] if hits else None


def read_types(path):
    """track id -> object type (e.g. Person, Vehicle, Bag)."""
    types = {}
    for line in open(path):
        a, t = RE_ID1.search(line), RE_TYPE.search(line)
        if a and t:
            types[int(a.group(1))] = t.group(1)
    return types


def read_geom(path):
    """-> per_track[id][frame] = box, per_frame[frame] = [(id, box), ...]"""
    per_track = collections.defaultdict(dict)
    per_frame = collections.defaultdict(list)
    last_frame = 0
    for line in open(path):
        a, t, g = RE_ID1.search(line), RE_TS0.search(line), RE_G0.search(line)
        if a and t and g:
            tid, f, box = int(a.group(1)), int(t.group(1)), [int(v) for v in g.groups()]
            per_track[tid][f] = box
            per_frame[f].append((tid, box))
            last_frame = max(last_frame, f)
    return per_track, per_frame, last_frame


def window_frames(start, end, last_frame):
    min_len = int(MIN_SECONDS * FPS)
    if end - start < min_len:
        pad = (min_len - (end - start)) // 2
        start, end = start - pad, end + pad
    start, end = max(start, 0), min(end, last_frame)
    return list(range(start, end + 1, STEP))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    p.add_argument("--ann", default="meva-data-repo/annotation", help="relative to --data-root")
    p.add_argument("--splits", default=REPO_SPLITS, help="folder with train/val/test.csv")
    p.add_argument("--version", default="v0", help="v0 = provisional split, v1 = frozen")
    p.add_argument("--out", default=None, help="default: <data-root>/manifests/")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if not a.data_root:
        raise SystemExit("Give --data-root or set $DATA_ROOT.")

    out_dir = a.out or os.path.join(a.data_root, "manifests")
    out_path = os.path.join(out_dir, f"meva_windows_{a.version}.jsonl")
    if os.path.exists(out_path) and not a.force:
        print("Manifest already exists:", out_path, "- nothing to do (use --force to rebuild).")
        return

    rows = []
    for s in SPLITS:
        with open(os.path.join(a.splits, f"{s}.csv"), newline="") as f:
            rows += [dict(r, split=s) for r in csv.DictReader(f)]
    by_clip = collections.defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)

    ann_dir = os.path.join(a.data_root, a.ann)
    os.makedirs(out_dir, exist_ok=True)
    stats = collections.Counter()
    with open(out_path, "w") as out:
        for n, (clip, clip_rows) in enumerate(sorted(by_clip.items())):
            geom, types_path = find_one(ann_dir, clip, "geom"), find_one(ann_dir, clip, "types")
            if not geom or not types_path:
                stats["skipped_no_annotation_file"] += len(clip_rows)
                continue
            types = read_types(types_path)
            per_track, per_frame, last_frame = read_geom(geom)
            for r in clip_rows:
                actor = int(r["actor_id"]) if r["actor_id"] else None
                if types.get(actor, "").lower() != "person":
                    # 2 split rows whose activity lists no person (MEVA annotation errors: a
                    # vehicle as the actor); a person window cannot be built from them
                    stats["skipped_actor_not_person"] += 1
                    continue
                track = per_track.get(actor, {})
                if not track:
                    stats["skipped_no_person_track"] += 1
                    continue
                frames = window_frames(int(r["start_frame"]), int(r["end_frame"]), last_frame)
                person = [track.get(f) for f in frames]
                if sum(b is not None for b in person) < 2:
                    stats["skipped_too_few_person_boxes"] += 1
                    continue
                objects = [
                    [
                        box
                        for tid, box in per_frame.get(f, [])
                        if types.get(tid, "").lower() != "person"
                    ]
                    for f in frames
                ]
                sample = {
                    "sample_id": r["window_id"],
                    "video": f"meva/{clip}.r13.avi",
                    "split": r["split"],
                    "label": r["label"],
                    "frames": frames,
                    "person_boxes": person,
                    "object_candidates": objects,
                    "object_source": "gt_all_objects",
                    "clip_id": clip,
                    "activity_span": [int(r["start_frame"]), int(r["end_frame"])],
                }
                out.write(json.dumps(sample) + "\n")
                stats[f"written_{r['split']}"] += 1
            if n % 200 == 0:
                print(f"  {n}/{len(by_clip)} clips...")

    print(json.dumps(dict(stats), indent=2))
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
