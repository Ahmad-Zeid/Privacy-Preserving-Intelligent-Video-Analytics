"""
download_meva.py - download the MEVA videos a manifest needs (public bucket, no login).

Idempotent: videos already on disk are skipped. Needs the AWS CLI (`pip install awscli`).

Usage:
  python data/scripts/download_meva.py MANIFEST --data-root $DATA_ROOT [--split val] [--limit 5]
Saves to: <data-root>/meva/<clip>.r13.avi   (the "video" path in the manifest)
"""

import argparse
import json
import os
import subprocess

BUCKET = "s3://mevadata-public-01/drops-123-r13"


def s3_path(clip):
    # clips sit in <date>/<hour>/, but the hour folder can differ from the start hour
    date, start = clip.split(".")[:2]
    h = int(start[:2])
    for folder in (h, h + 1, h - 1):
        p = f"{BUCKET}/{date}/{folder:02d}/{clip}.r13.avi"
        cmd = ["aws", "s3", "ls", "--no-sign-request", p]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return p
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    p.add_argument("--split", default=None, help="only this split (train/val/test)")
    p.add_argument("--limit", type=int, default=None, help="at most this many videos")
    a = p.parse_args()
    if not a.data_root:
        raise SystemExit("Give --data-root or set $DATA_ROOT.")

    videos = []
    with open(a.manifest) as f:
        for line in f:
            s = json.loads(line)
            if (a.split is None or s["split"] == a.split) and s["video"] not in videos:
                videos.append(s["video"])
    if a.limit:
        videos = videos[: a.limit]

    for i, rel in enumerate(videos, 1):
        dst = os.path.join(a.data_root, rel)
        if os.path.exists(dst):
            continue
        clip = os.path.basename(rel).replace(".r13.avi", "")
        src = s3_path(clip)
        if src is None:
            print("NOT FOUND:", clip)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cp = ["aws", "s3", "cp", "--no-sign-request", src, dst, "--only-show-errors"]
        subprocess.run(cp)
        print(f"[{i}/{len(videos)}] {clip}")


if __name__ == "__main__":
    main()
