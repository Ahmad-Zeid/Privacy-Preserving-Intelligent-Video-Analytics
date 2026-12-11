"""SAM 3 draft boxes for the golden detection frames (A), to correct by hand in CVAT (P2).

    from perception.labeling.golden_prelabels import prelabel
    prelabel("configs/labeling/golden_A_prelabels.yaml", out_dir=DRIVE_FOLDER)

For each row of data/splits/golden_detection_frames.csv, and for the config's practice frames:
download the clip from MEVA, take the frame, delete the video, let SAM 3 find boxes on the full
frame (the settings in the config), and save the frame 1280 px wide. Then write in out_dir:

    images_practice.zip            5 practice frames from a validation clip (guide §5)
    prelabels_practice_coco.json   their SAM 3 drafts, for practicing corrections
    images_scratch.zip             label_order 1..scratch_frames: a CVAT task labeled WITHOUT drafts
    images.zip                     the other golden frames: a CVAT task labeled from the drafts
    prelabels_coco.json            SAM 3 drafts for images.zip (COCO 1.0, CVAT imports it)
    manifest.csv                   one row per frame: clip, time, CVAT task, scale, number of drafts
    run.json                       git commit, settings, counts

SAM 3 also labels the scratch frames; those drafts stay in out_dir/frames/ for the anchoring check
(docs/labeling/golden_detection_guide.md) and are never shown to the labeler. Each finished frame is
saved at once, so a rerun after a disconnect skips it. Needs a GPU and HF_TOKEN with SAM 3 access.
Golden frames come from test clips: never train on them. out_dir must be outside the repo.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from perception.detector.train import git_commit
from perception.labeling.sam3_labels import REPO, Sam3Labeler, clip_url, prefetch, to_coco

SAM3_KEYS = ("model", "classes", "score_threshold", "duplicate_iou", "max_width")
# CVAT task -> (images zip, drafts COCO file or None: labeled from scratch)
TASKS = {
    "practice": ("images_practice.zip", "prelabels_practice_coco.json"),
    "scratch": ("images_scratch.zip", None),
    "drafts": ("images.zip", "prelabels_coco.json"),
}


def load_settings(config: str | Path) -> dict[str, Any]:
    """This run's settings. The config states its SAM 3 settings itself: exactly SAM3_KEYS."""
    cfg = yaml.safe_load(Path(config).read_text())
    if not isinstance(cfg["sam3"], dict) or set(cfg["sam3"]) != set(SAM3_KEYS):
        raise ValueError(f"{config}: `sam3` must give exactly {SAM3_KEYS}")
    return cfg


def read_rows(csv_path: str | Path) -> list[dict[str, Any]]:
    """The golden frames in labeling order; label_order must run 1, 2, 3, ..."""
    with open(csv_path, newline="") as f:
        rows = [
            r | {k: int(r[k]) for k in ("label_order", "time_s", "frame")}
            for r in csv.DictReader(f)
        ]
    rows.sort(key=lambda r: r["label_order"])
    if [r["label_order"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"{csv_path}: label_order must be 1..{len(rows)} without gaps")
    return rows


def practice_rows(practice: dict[str, Any], golden: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The practice frames; their clip must be a validation clip, never a golden or test clip."""
    clip = practice["clip"]
    if clip not in (REPO / practice["split"]).read_text().split():
        raise ValueError(f"practice clip {clip} is not in {practice['split']}")
    test = (REPO / "data/splits/detector_test.txt").read_text().split()
    if clip in test or clip in {r["clip"] for r in golden}:
        raise ValueError(f"practice clip {clip} is a test clip")
    site = clip.split(".")[3]
    return [
        {"label_order": k, "clip": clip, "site": site, "time_s": t, "frame": t * practice["fps"]}
        | {"practice": True}
        for k, t in enumerate(practice["times_s"], 1)
    ]


def file_name(row: dict[str, Any]) -> str:
    if row.get("practice"):
        return f"practice_{row['label_order']}_{row['clip']}.jpg"
    return f"{row['label_order']:03d}_{row['clip']}.jpg"


def task(row: dict[str, Any], scratch_frames: int) -> str:
    if row.get("practice"):
        return "practice"
    return "scratch" if row["label_order"] <= scratch_frames else "drafts"


def grab_frame(video: Path, frame: int, time_s: float) -> np.ndarray:
    """Frame number `frame` (BGR), read in order: seeking is not exact in every video format."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if abs(frame - time_s * fps) > 1:
            raise ValueError(f"frame {frame} is not at {time_s} s in a {fps:g} fps video")
        for _ in range(frame):
            if not cap.grab():
                raise ValueError(f"{video} ends before frame {frame}")
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"{video} ends before frame {frame}")
        return bgr
    finally:
        cap.release()


def download_clip(clip: str, video: Path) -> None:
    """Download a MEVA clip to `video` (3 tries)."""
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(clip_url(clip), video)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)


def fetch_frame(row: dict[str, Any]) -> np.ndarray:
    """Download the row's clip and return its frame. The video (up to ~300 MB) is deleted
    before this returns, even after an error, so the disk never holds more videos than there
    are download workers."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "clip.avi"
        download_clip(row["clip"], video)
        return grab_frame(video, row["frame"], row["time_s"])


def label_frame(bgr: np.ndarray, labeler, max_width: int, path: Path) -> dict[str, Any]:
    """SAM 3 on the full frame; save it shrunk to max_width as `path`; boxes scaled to match."""
    import cv2

    found = labeler(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    scale = min(1.0, max_width / bgr.shape[1])
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    part = path.with_name(f"part_{path.name}")
    if not cv2.imwrite(str(part), small, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"cannot write {part}")
    os.replace(part, path)
    found["boxes"] = [[round(v * scale, 1) for v in b] for b in found["boxes"]]
    return {"width": small.shape[1], "height": small.shape[0], "scale": round(scale, 6)} | found


def cvat_coco(records: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    """COCO 1.0 for CVAT: no scores (a labeler must judge each box, not trust a number)."""
    coco = to_coco(records, classes)
    for ann in coco["annotations"]:
        del ann["score"]
        ann["segmentation"] = []
    for cat in coco["categories"]:
        cat["supercategory"] = ""
    return {"info": {}, "licenses": []} | coco


def write_zip(path: Path, files: list[Path]) -> None:
    """Flat zip (JPEGs are already compressed), written under another name first."""
    part = path.with_name(f"part_{path.name}")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    os.replace(part, path)


def check_out_dir(out_dir: Path) -> None:
    out, repo = out_dir.resolve(), REPO.resolve()
    if out.is_relative_to(repo) and not out.is_relative_to(repo / "outputs"):
        raise ValueError(f"{out_dir} is inside the repo: frames must never go into git")


def export(rows, records, frames: Path, dest: Path, settings: dict[str, Any]) -> None:
    """The zips, the COCO drafts, the manifest and run.json for the labeled rows."""
    dest.mkdir(parents=True, exist_ok=True)
    classes = settings["sam3"]["classes"]
    groups = {t: [r for r in rows if task(r, settings["scratch_frames"]) == t] for t in TASKS}
    for t, (images, drafts) in TASKS.items():
        write_zip(dest / images, [frames / file_name(r) for r in groups[t]])
        if drafts:
            coco = cvat_coco([records[file_name(r)] for r in groups[t]], classes)
            (dest / drafts).write_text(json.dumps(coco))

    columns = ["label_order", "clip", "site", "time_s", "frame", "file_name", "cvat_task"]
    columns += ["width", "height", "scale", "n_drafts"]
    with open(dest / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            rec = records[file_name(r)]
            t = task(r, settings["scratch_frames"])
            w.writerow(r | rec | {"cvat_task": t, "n_drafts": len(rec["boxes"])})

    shown = groups["drafts"]
    boxes = Counter(classes[lab] for r in shown for lab in records[file_name(r)]["labels"])
    run = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    run |= {"settings": settings, "frames": {t: len(g) for t, g in groups.items()}}
    run["draft_boxes"] = {c: boxes[c] for c in classes}  # in images.zip
    (dest / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def prelabel(
    config: str | Path, out_dir: str | Path, labeler=None, limit: int | None = None
) -> Path:
    """Label every frame not done yet, then export. Returns the folder with the exports.

    `limit`: only the first `limit` frames of each CVAT task, exported to out_dir/trial/.
    """
    out_dir = Path(out_dir)
    check_out_dir(out_dir)
    settings = load_settings(config)
    frames = out_dir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    saved = out_dir / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise ValueError(f"{out_dir} was made with other settings: use a new folder")
    saved.write_text(json.dumps(settings, indent=2) + "\n")

    golden = read_rows(REPO / settings["frames"])
    rows = practice_rows(settings["practice"], golden) + golden
    if limit is not None:  # a trial: the first `limit` frames of each CVAT task
        count: Counter[str] = Counter()
        trial = []
        for r in rows:
            count[task(r, settings["scratch_frames"])] += 1
            if count[task(r, settings["scratch_frames"])] <= limit:
                trial.append(r)
        rows = trial
    todo = {
        file_name(r): r for r in rows if not (frames / file_name(r)).with_suffix(".json").exists()
    }
    print(f"{len(rows) - len(todo)} frames already done, {len(todo)} to label", flush=True)
    start = time.perf_counter()
    loaded = prefetch(
        list(todo), lambda name: fetch_frame(todo[name]), settings["download_workers"]
    )
    for n, (name, bgr) in enumerate(loaded, 1):
        labeler = labeler or Sam3Labeler(settings["sam3"])
        rec = label_frame(bgr, labeler, settings["sam3"]["max_width"], frames / name)
        rec = {"label_order": todo[name]["label_order"], "file_name": name} | rec
        part = frames / f"part_{name}.json"
        part.write_text(json.dumps(rec))
        os.replace(part, (frames / name).with_suffix(".json"))
        left = (time.perf_counter() - start) / n * (len(todo) - n) / 60
        print(f"{n}/{len(todo)} {name}: {len(rec['boxes'])} boxes, {left:.0f} min left", flush=True)

    records = {
        file_name(r): json.loads((frames / file_name(r)).with_suffix(".json").read_text())
        for r in rows
    }
    dest = out_dir / "trial" if limit is not None else out_dir
    export(rows, records, frames, dest, settings)
    return dest


def preview(out_dir: str | Path, n: int = 6) -> list[np.ndarray]:
    """The first n labeled frames (RGB) with their SAM 3 drafts drawn, to check them by eye."""
    import cv2

    frames = Path(out_dir) / "frames"
    classes = json.loads((Path(out_dir) / "settings.json").read_text())["sam3"]["classes"]
    out = []
    for meta in sorted(m for m in frames.glob("*.json") if not m.name.startswith("part_"))[:n]:
        rec = json.loads(meta.read_text())
        bgr = cv2.imread(str(frames / rec["file_name"]))
        for (x0, y0, x1, y1), score, lab in zip(
            rec["boxes"], rec["scores"], rec["labels"], strict=True
        ):
            color = (0, 200, 0) if classes[lab] == "person" else (0, 0, 255)
            cv2.rectangle(bgr, (round(x0), round(y0)), (round(x1), round(y1)), color, 2)
            text = f"{classes[lab]} {score:.2f}"
            cv2.putText(bgr, text, (round(x0), max(round(y0) - 5, 15)), 0, 0.6, color, 2)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out
