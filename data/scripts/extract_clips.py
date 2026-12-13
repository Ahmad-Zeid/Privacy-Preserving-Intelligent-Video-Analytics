"""
extract_clips.py - turn MEVA videos into small person-centred clips, one video at a time.

Made for running in the cloud (Colab/Kaggle), where downloading is free: for each video it
  1. downloads it from MEVA's public S3 bucket (same lookup as download_meva.py),
  2. reads it ONCE, start to end, and for every manifest window of that video writes a small
     .mp4: the person's padded box (same crop as behavior/actions/clip_loader.py), resized,
  3. deletes the video.
So only the small clips are kept (~0.2-0.4 MB per window instead of 50-300 MB per video).

No blur here on purpose: heads get blurred later with Team 1's blur, at load time, so blur on/off
(the ablation) needs only one copy of the clips.

Idempotent: a video whose clips are all done is skipped, so a disconnected run just restarts.

Usage:
  python extract_clips.py MANIFEST.jsonl[.gz] --out /content/drive/MyDrive/meva_clips --split val
Writes: <out>/<split>/<clip_id>/<sample_id>.mp4 and <out>/index_<split>.csv
"""

import argparse
import collections
import csv
import gzip
import json
import os
import subprocess
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download_meva import s3_path  # noqa: E402

PAD = 0.2  # same padding as clip_loader._PAD
FPS_OUT = 10  # manifest frames are every 3rd frame of 30 fps video


def read_manifest(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def crop_box(person_boxes, width, height, pad=PAD):
    """Union of the person's boxes + padding, clipped to the frame (as clip_loader does)."""
    valid = [b for b in person_boxes if b is not None]
    if not valid:
        return 0, 0, width, height
    x1, y1 = min(b[0] for b in valid), min(b[1] for b in valid)
    x2, y2 = max(b[2] for b in valid), max(b[3] for b in valid)
    pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, int(x1) - pw), max(0, int(y1) - ph)
    x2, y2 = min(width, int(x2) + pw), min(height, int(y2) + ph)
    if x2 - x1 < 2 or y2 - y1 < 2:  # box outside the frame: fall back to the whole frame
        return 0, 0, width, height
    return x1, y1, x2, y2


def process_video(video_path, windows, out_dir, size):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "cannot_open"
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    need = collections.defaultdict(list)  # frame index -> windows that use it
    boxes, writers, written = {}, {}, collections.Counter()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for w in windows:
        boxes[w["sample_id"]] = crop_box(w["person_boxes"], width, height)
        tmp = os.path.join(out_dir, w["sample_id"] + ".part.mp4")
        writers[w["sample_id"]] = cv2.VideoWriter(tmp, fourcc, FPS_OUT, (size, size))
        for f in w["frames"]:
            need[f].append(w["sample_id"])

    last = max(need)
    f = 0
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        for sid in need.get(f, ()):
            x1, y1, x2, y2 = boxes[sid]
            crop = cv2.resize(frame[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
            writers[sid].write(crop)
            written[sid] += 1
        f += 1
    cap.release()

    short = 0
    for w in windows:
        sid = w["sample_id"]
        writers[sid].release()
        tmp = os.path.join(out_dir, sid + ".part.mp4")
        if written[sid] < len(w["frames"]):
            short += 1
        os.replace(tmp, os.path.join(out_dir, sid + ".mp4"))
    return f"ok ({short} windows short of frames)" if short else "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--out", required=True, help="folder for the clips (e.g. on Google Drive)")
    p.add_argument("--split", default=None, help="train / val / test (default: all)")
    p.add_argument("--limit", type=int, default=None, help="at most this many videos")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--tmp", default="/tmp/meva_video")
    p.add_argument(
        "--reverse",
        action="store_true",
        help="process videos from the end (to run a 2nd copy in parallel)",
    )
    a = p.parse_args()

    rows = read_manifest(a.manifest)
    if a.split:
        rows = [r for r in rows if r["split"] == a.split]
    by_clip = collections.defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)
    clips = sorted(by_clip, reverse=a.reverse)
    clips = clips[: a.limit] if a.limit else clips
    os.makedirs(a.tmp, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    index_path = os.path.join(a.out, f"index_{a.split or 'all'}.csv")
    new_index = not os.path.exists(index_path)
    index = open(index_path, "a", newline="")
    iw = csv.writer(index)
    if new_index:
        iw.writerow(["sample_id", "split", "label", "clip_id", "path", "n_frames"])

    stats = collections.Counter()
    t0 = time.time()
    for i, clip in enumerate(clips, 1):
        windows = by_clip[clip]
        todo = []
        for w in windows:
            d = os.path.join(a.out, w["split"], clip)
            os.makedirs(d, exist_ok=True)
            if not os.path.exists(os.path.join(d, w["sample_id"] + ".mp4")):
                todo.append(w)
        if not todo:
            stats["videos_already_done"] += 1
            continue

        src = s3_path(clip)
        if not src:
            stats["videos_not_on_s3"] += 1
            print(f"[{i}/{len(clips)}] {clip}: not found on S3")
            continue
        local = os.path.join(a.tmp, os.path.basename(src))
        cp = ["aws", "s3", "cp", "--no-sign-request", src, local, "--only-show-errors"]
        if subprocess.run(cp).returncode != 0 or not os.path.exists(local):
            stats["videos_download_failed"] += 1
            print(f"[{i}/{len(clips)}] {clip}: download failed")
            continue

        by_split = collections.defaultdict(list)
        for w in todo:
            by_split[w["split"]].append(w)
        status = []
        for s, ws in by_split.items():
            status.append(process_video(local, ws, os.path.join(a.out, s, clip), a.size))
            for w in ws:
                iw.writerow(
                    [
                        w["sample_id"],
                        s,
                        w["label"],
                        clip,
                        f"{s}/{clip}/{w['sample_id']}.mp4",
                        len(w["frames"]),
                    ]
                )
        index.flush()
        os.remove(local)
        stats["videos_done"] += 1
        stats["windows_written"] += len(todo)
        mins = (time.time() - t0) / 60
        print(
            f"[{i}/{len(clips)}] {clip}: {len(todo)} windows, {'; '.join(status)}  ({mins:.0f} min)"
        )

    index.close()
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
