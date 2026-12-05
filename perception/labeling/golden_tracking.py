"""SAM 3 draft tracks for the golden tracking windows (B), to correct by hand in CVAT (P2).

    from perception.labeling.golden_tracking import prelabel
    prelabel("configs/labeling/golden_B_prelabels.yaml", out_dir=DRIVE_FOLDER)

For each window of data/splits/golden_tracking_windows.csv (10 s at 5 fps = 50 frames): download
the clip, take the window's frames, delete the video, let SAM 3 find boxes on each full frame
(golden A's settings), and save the frame 1280 px wide. Then the pipeline's ByteTrack links the
boxes into draft tracks, so labelers fix IDs instead of assigning each one. Writes in out_dir:

    frames/<window>/          the frames and their SAM 3 boxes (one .json per frame)
    <window>/images.zip       one CVAT task per window; CVAT frame k = window frame k
    <window>/drafts_cvat.xml  draft tracks, "CVAT for video 1.1" (CVAT import format "CVAT 1.1")
    manifest.csv              one row per frame: window, CVAT frame, source frame, time, drafts
    run.json                  git commit, settings, frames and draft tracks per window

<window> is "<n>_<clip>", n = its row in the windows file. Each finished frame is saved at once, so
a rerun after a disconnect skips it. Needs a GPU and HF_TOKEN with SAM 3 access. The windows come
from test clips: never train on them. out_dir must be outside the repo.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from perception.labeling import golden_prelabels as gp
from perception.labeling.sam3_labels import REPO, Sam3Labeler, prefetch

# One frame's SAM 3 record -> {box index: draft track ID} for the boxes the tracker confirmed.
Step = Callable[[dict[str, Any]], dict[int, int]]


def read_windows(csv_path: str | Path) -> list[dict[str, Any]]:
    """The windows in file order, each named "<n>_<clip>", with its number of frames."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    windows = []
    for n, r in enumerate(rows, 1):
        w = {"name": f"{n}_{r['clip']}", "clip": r["clip"], "site": r["site"]}
        w |= {k: float(r[k]) for k in ("start_s", "end_s", "sample_fps")}
        w["n_frames"] = round((w["end_s"] - w["start_s"]) * w["sample_fps"])
        windows.append(w)
    return windows


def window_frames(window: dict[str, Any], fps: float) -> list[int]:
    """Source frame numbers of the window: every (fps / sample_fps)th frame from start_s."""
    step = round(fps / window["sample_fps"])
    if step < 1 or abs(step * window["sample_fps"] - fps) > 0.01:
        raise ValueError(f"a {fps:g} fps video can't be sampled at {window['sample_fps']:g} fps")
    first = round(window["start_s"] * fps)
    return [first + k * step for k in range(window["n_frames"])]


def grab_window(video: Path, window: dict[str, Any], n: int) -> list[tuple[int, np.ndarray]]:
    """The window's first n frames (source frame number, BGR), read in order: seeking is not
    exact in every video format."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open {video}")
        out, i = [], 0
        for frame in window_frames(window, cap.get(cv2.CAP_PROP_FPS))[:n]:
            for _ in range(frame - i):
                if not cap.grab():
                    raise ValueError(f"{video} ends before frame {frame}")
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"{video} ends before frame {frame}")
            i = frame + 1
            out.append((frame, bgr))
        return out
    finally:
        cap.release()


def fetch_window(window: dict[str, Any], n: int) -> list[tuple[int, np.ndarray]]:
    """Download the window's clip and return its first n frames; the video is deleted at once."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "clip.avi"
        gp.download_clip(window["clip"], video)
        return grab_window(video, window, n)


def file_name(window: dict[str, Any], k: int) -> str:
    return f"{window['name']}_{k:03d}.jpg"


def bytetrack_step(tracking: dict[str, Any], fps: float, classes: list[str]) -> Step:
    """The pipeline's ByteTrack (one per class group) as a Step. Each box's index rides along in
    `data`, so the drafts keep SAM 3's own boxes, never the tracker's smoothed ones."""
    import supervision as sv

    from perception.tracking.grouped_bytetrack import GroupedTracker

    tracker = GroupedTracker(tracking, fps)

    def step(rec: dict[str, Any]) -> dict[int, int]:
        n = len(rec["boxes"])
        det = sv.Detections(
            xyxy=np.array(rec["boxes"], float).reshape(n, 4),
            confidence=np.array(rec["scores"], float),
            class_id=np.array(rec["labels"], int),
            data={"cls": np.array([classes[c] for c in rec["labels"]], str), "box": np.arange(n)},
        )
        out = tracker(det)
        if out is None:
            return {}
        return {int(b): int(t) for b, t in zip(out.data["box"], out.tracker_id, strict=True)}

    return step


def iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def link(
    records: list[dict[str, Any]], step: Step, group: dict[int, str], first_box_iou: float
) -> list[dict[str, Any]]:
    """Draft tracks [{"label": class number, "boxes": {CVAT frame: box}}], in order of first
    appearance. Every SAM 3 box is in exactly one track: a box the tracker didn't link gets a
    track of its own. A track's label is its most frequent class (SAM 3 can call the same bag a
    backpack in one frame and a handbag in the next; a CVAT track has one label).

    ByteTrack returns a new track's first box without an ID (trackers 2.7: the ID comes with the
    second box). So each track gets back its first box: the unlinked box one frame earlier, of the
    same `group` (class number -> group), that overlaps its first box most, if IoU > first_box_iou.
    """
    members: dict[tuple, list[tuple[int, int]]] = {}
    for k, rec in enumerate(records):
        ids = step(rec)
        for i in range(len(rec["boxes"])):
            key = ("id", ids[i]) if i in ids else ("box", k, i)
            members.setdefault(key, []).append((k, i))
    for key, m in members.items():
        if len({k for k, _ in m}) != len(m):
            raise ValueError(f"track {key} has two boxes in one frame")

    def box(k: int, i: int) -> list[float]:
        return records[k]["boxes"][i]

    def same_group(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return group[records[a[0]]["labels"][a[1]]] == group[records[b[0]]["labels"][b[1]]]

    unlinked = {m[0] for key, m in members.items() if key[0] == "box"}
    pairs = [  # (overlap, track, unlinked box one frame before the track's first box)
        (iou(box(*u), box(*m[0])), key, u)
        for key, m in members.items()
        if key[0] == "id"
        for u in unlinked
        if u[0] == m[0][0] - 1 and same_group(u, m[0])
    ]
    filled = set()
    for overlap, key, u in sorted(pairs, key=lambda p: -p[0]):  # best overlaps first
        if overlap > first_box_iou and u in unlinked and key not in filled:
            members[key].insert(0, u)
            del members[("box", *u)]
            unlinked.remove(u)
            filled.add(key)

    tracks = []
    for m in sorted(members.values()):  # by first frame, then box order
        labels = Counter(records[k]["labels"][i] for k, i in m)
        boxes = {k: box(k, i) for k, i in m}
        tracks.append({"label": labels.most_common(1)[0][0], "boxes": boxes})
    return tracks


def cvat_xml(tracks: list[dict[str, Any]], classes: list[str], n_frames: int) -> str:
    """CVAT for video 1.1. Every draft box is a keyframe, so CVAT never fills a gap with guessed
    boxes; an `outside` box on the frame after each run of boxes ends the track there."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for tid, t in enumerate(tracks):
        track = ET.SubElement(root, "track", id=str(tid), label=classes[t["label"]], source="auto")
        for k in sorted(t["boxes"]):
            corners = dict(
                zip(("xtl", "ytl", "xbr", "ybr"), (f"{v:.2f}" for v in t["boxes"][k]), strict=True)
            )
            box = {"keyframe": "1", "occluded": "0", "z_order": "0"} | corners
            ET.SubElement(track, "box", frame=str(k), outside="0", **box)
            if k + 1 < n_frames and k + 1 not in t["boxes"]:  # the run of boxes ends here
                ET.SubElement(track, "box", frame=str(k + 1), outside="1", **box)
    ET.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, "unicode") + "\n"


def export(windows, records, steps, frames: Path, dest: Path, settings: dict[str, Any]) -> None:
    """Per window: images.zip and drafts_cvat.xml. Then manifest.csv and run.json."""
    classes = settings["sam3"]["classes"]
    group = {classes.index(c): g for g, cs in settings["tracking"]["groups"].items() for c in cs}
    columns = ["window", "clip", "site", "cvat_frame", "source_frame", "time_s", "file_name"]
    columns += ["width", "height", "scale", "n_drafts"]
    rows, summary = [], {}
    for w in windows:
        recs = records[w["name"]]
        tracks = link(recs, steps[w["name"]], group, settings["first_box_iou"])
        (dest / w["name"]).mkdir(parents=True, exist_ok=True)
        gp.write_zip(
            dest / w["name"] / "images.zip", [frames / w["name"] / r["file_name"] for r in recs]
        )
        (dest / w["name"] / "drafts_cvat.xml").write_text(cvat_xml(tracks, classes, len(recs)))
        rows += [w | r | {"window": w["name"], "n_drafts": len(r["boxes"])} for r in recs]
        per_class = Counter(classes[t["label"]] for t in tracks)
        summary[w["name"]] = {
            "frames": len(recs),
            "draft_boxes": sum(len(r["boxes"]) for r in recs),
            "draft_tracks": {c: per_class[c] for c in classes},
            "one_frame_tracks": sum(len(t["boxes"]) == 1 for t in tracks),
        }
    with open(dest / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    run = {
        "git_commit": gp.git_commit(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    run |= {"settings": settings, "windows": summary}
    (dest / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def prelabel(
    config: str | Path,
    out_dir: str | Path,
    labeler=None,
    limit: int | None = None,
    make_step: Callable[[dict[str, Any]], Step] | None = None,
) -> Path:
    """Label every frame not done yet, link the drafts, export. Returns the folder with the exports.

    `limit`: a trial, only the first `limit` frames of the first window, exported to out_dir/trial/.
    `make_step`: window -> Step (tests); default the config's ByteTrack, fresh for each window.
    """
    out_dir = Path(out_dir)
    gp.check_out_dir(out_dir)
    settings = gp.load_settings(config)
    classes = settings["sam3"]["classes"]
    frames = out_dir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    saved = out_dir / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise ValueError(f"{out_dir} was made with other settings: use a new folder")
    saved.write_text(json.dumps(settings, indent=2) + "\n")

    windows = read_windows(REPO / settings["windows"])
    if limit is not None:
        windows = [windows[0] | {"n_frames": min(limit, windows[0]["n_frames"])}]
    by_name = {w["name"]: w for w in windows}

    def meta(w: dict[str, Any], k: int) -> Path:
        return (frames / w["name"] / file_name(w, k)).with_suffix(".json")

    todo = [
        w["name"] for w in windows if not all(meta(w, k).exists() for k in range(w["n_frames"]))
    ]
    print(f"{len(windows) - len(todo)} windows already done, {len(todo)} to label", flush=True)
    start = time.perf_counter()
    loaded = prefetch(
        todo,
        lambda name: fetch_window(by_name[name], by_name[name]["n_frames"]),
        settings["download_workers"],
    )
    for n, (name, grabbed) in enumerate(loaded, 1):
        w = by_name[name]
        (frames / name).mkdir(exist_ok=True)
        for k, (source_frame, bgr) in enumerate(grabbed):
            if meta(w, k).exists():
                continue
            labeler = labeler or Sam3Labeler(settings["sam3"])
            path = frames / name / file_name(w, k)
            rec = gp.label_frame(bgr, labeler, settings["sam3"]["max_width"], path)
            time_s = round(w["start_s"] + k / w["sample_fps"], 3)
            rec = {"file_name": path.name, "cvat_frame": k, "source_frame": source_frame} | rec
            part = path.with_name(f"part_{path.stem}.json")
            part.write_text(json.dumps(rec | {"time_s": time_s}))
            os.replace(part, meta(w, k))
        left = (time.perf_counter() - start) / n * (len(todo) - n) / 60
        print(f"{n}/{len(todo)} {name}: {len(grabbed)} frames, {left:.0f} min left", flush=True)

    records = {
        w["name"]: [json.loads(meta(w, k).read_text()) for k in range(w["n_frames"])]
        for w in windows
    }
    make_step = make_step or (
        lambda w: bytetrack_step(settings["tracking"], w["sample_fps"], classes)
    )
    steps = {w["name"]: make_step(w) for w in windows}
    dest = out_dir / "trial" if limit is not None else out_dir
    export(windows, records, steps, frames, dest, settings)
    return dest


def preview(dest: str | Path, window: str | None = None, every: int = 10) -> list[np.ndarray]:
    """Every `every`th frame (RGB) of one window (default: the first) with its draft tracks drawn,
    read back from images.zip and drafts_cvat.xml: the same ID should stay on the same object."""
    import cv2

    dest = Path(dest)
    window = window or sorted(p.parent.name for p in dest.glob("*/drafts_cvat.xml"))[0]
    boxes: dict[int, list] = {}
    for track in ET.parse(dest / window / "drafts_cvat.xml").getroot().iter("track"):
        for b in track.iter("box"):
            if b.get("outside") == "0":
                xyxy = [round(float(b.get(c))) for c in ("xtl", "ytl", "xbr", "ybr")]
                boxes.setdefault(int(b.get("frame")), []).append(
                    (track.get("id"), track.get("label"), xyxy)
                )
    out = []
    with zipfile.ZipFile(dest / window / "images.zip") as z:
        for k, name in enumerate(sorted(z.namelist())):
            if k % every:
                continue
            bgr = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            for tid, label, (x0, y0, x1, y1) in boxes.get(k, []):
                color = tuple(int(c) for c in np.random.default_rng(int(tid)).integers(60, 255, 3))
                cv2.rectangle(bgr, (x0, y0), (x1, y1), color, 2)
                cv2.putText(bgr, f"{label} {tid}", (x0, max(y0 - 5, 15)), 0, 0.6, color, 2)
            cv2.putText(bgr, f"frame {k}", (10, 30), 0, 1.0, (255, 255, 255), 2)
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out
