"""CVAT exports of the golden tracking windows (B) -> MOTChallenge ground truth for TrackEval (P2).

    from perception.labeling.golden_tracking_truth import build
    build(cvat=f"{OUT_DIR}/cvat", frames=f"{OUT_DIR}/frames", out=f"{OUT_DIR}/ground_truth")

Reads cvat/<window_id>.xml ("CVAT for video 1.1", one per window; only read, never changed) and
writes two TrackEval sets, one for people and one for bags (backpack, handbag and suitcase merged):

    out/seqmaps/GoldenB_person-test.txt, GoldenB_bag-test.txt   "name" + the window ids
    out/GoldenB_<set>-test/<window_id>/gt/gt.txt                 the answer key
    out/GoldenB_<set>-test/<window_id>/seqinfo.ini               frame rate, length, image size
    out/GoldenB_<set>-test/<window_id>/img1/000001.jpg ...       the 50 labeled frames, in order

gt.txt rows: frame, id, x, y, w, h, flag, class, visibility.
- Frames 1..50 (CVAT frame 0 -> 1). Boxes in pixels of the 1280-px frames, 0-based as in CVAT.
- IDs 1..N per window and set, in order of first appearance. A CVAT track is one ID, so an object
  that leaves and comes back keeps its ID.
- Every object: flag 1, class 1. TrackEval only scores class 1 ("pedestrian"); in the bag set,
  class 1 means bag. Visibility 1 (not recorded).
- Each `ignore` box goes into both sets as flag 0, class 8 ("distractor"), IDs after N. TrackEval
  removes a tracker box matched to it (IoU >= 0.5) instead of counting a false positive, but only
  one per ignore box: run drop_ignored() on the tracker's rows first.
Guide: docs/labeling/golden_tracking_guide.md. Prints a SHA-256 for each text file it writes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from perception.labeling.golden_prelabels import check_out_dir, load_settings
from perception.labeling.golden_tracking import file_name, read_windows
from perception.labeling.sam3_labels import REPO

CONFIG = REPO / "configs/labeling/golden_B_prelabels.yaml"
IGNORE = "ignore"
SPLIT = "test"
TARGET, DISTRACTOR = 1, 8  # TrackEval's MOTChallenge classes "pedestrian" and "distractor"


def read_cvat(xml: str | Path, n_frames: int) -> list[dict[str, Any]]:
    """The tracks of a CVAT for video 1.1 export: [{"label", "boxes": {CVAT frame: x0 y0 x1 y1}}],
    in file order. Boxes where the track is outside (the object is gone) are left out."""
    root = ET.parse(xml).getroot()
    if root.find("image") is not None:
        raise ValueError(f"{xml} is a CVAT for images export: export as CVAT for video 1.1")
    tracks = []
    for track in root.iter("track"):
        boxes = {}
        for b in track.iter("box"):
            k = int(b.get("frame"))
            if not 0 <= k < n_frames:
                raise ValueError(f"{xml}: frame {k} is outside the window's {n_frames} frames")
            if b.get("outside") == "0":
                boxes[k] = [float(b.get(c)) for c in ("xtl", "ytl", "xbr", "ybr")]
        if boxes:
            tracks.append({"label": track.get("label"), "boxes": boxes})
    return tracks


def gt_rows(tracks: list[dict[str, Any]], classes: Sequence[str]) -> list[tuple]:
    """MOTChallenge rows for the tracks labeled one of `classes` (flag 1, class 1), plus every
    ignore track (flag 0, class 8). IDs 1..N in order of first appearance, ignore IDs after N.
    Sorted by frame, then ID."""
    targets = [t for t in tracks if t["label"] in classes]
    ignores = [t for t in tracks if t["label"] == IGNORE]
    rows = []
    for n, t in enumerate(sorted(targets, key=lambda t: min(t["boxes"])) + ignores, 1):
        flag, cls = (1, TARGET) if t["label"] != IGNORE else (0, DISTRACTOR)
        for k, (x0, y0, x1, y1) in t["boxes"].items():
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"empty box {[x0, y0, x1, y1]} in a {t['label']} track")
            rows.append((k + 1, n, x0, y0, x1 - x0, y1 - y0, flag, cls, 1))
    return sorted(rows, key=lambda r: (r[0], r[1]))


def mot_text(rows: list[tuple]) -> str:
    return "".join(
        f"{f},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{flag},{cls},{vis}\n"
        for f, i, x, y, w, h, flag, cls, vis in rows
    )


def drop_ignored(tracker_rows: Sequence, gt: Sequence, min_ioa: float = 0.5) -> list:
    """The tracker's MOTChallenge rows (frame, id, x, y, w, h, ...) without those mostly inside an
    ignore box of the same frame: intersection over the tracker box's OWN area > min_ioa (Caltech,
    Dollar et al. 2012, Sec. 3.2 and Eqn. 1-2). Several boxes may fall in one ignore box. `gt` is
    gt.txt's rows; its ignore boxes are flag 0, class 8. Run before TrackEval."""
    ignore: dict[int, list] = {}
    for r in gt:
        if int(r[6]) == 0 and int(r[7]) == DISTRACTOR:
            ignore.setdefault(int(r[0]), []).append([float(v) for v in r[2:6]])

    def inside(r) -> bool:
        x, y, w, h = (float(v) for v in r[2:6])
        for gx, gy, gw, gh in ignore.get(int(r[0]), []):
            iw = min(x + w, gx + gw) - max(x, gx)
            ih = min(y + h, gy + gh) - max(y, gy)
            if w * h > 0 and max(iw, 0) * max(ih, 0) / (w * h) > min_ioa:
                return True
        return False

    return [r for r in tracker_rows if not inside(r)]


def write_text(path: Path, text: str, sums: dict[str, str], root: Path) -> None:
    """Write `text` with \\n line ends (the same checksum on every OS) and note its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode()
    path.write_bytes(data)
    sums[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()


def build(
    cvat: str | Path, frames: str | Path, out: str | Path, config: str | Path = CONFIG
) -> dict[str, dict[str, int]]:
    """Write the people and bag sets into `out` (see the module docstring); print per-window
    counts and the SHA-256 of every text file. Returns the counts."""
    cvat, frames, out = Path(cvat), Path(frames), Path(out)
    check_out_dir(out)
    settings = load_settings(config)
    groups = settings["tracking"]["groups"]  # person: [person]; bag: [backpack, handbag, suitcase]
    sets = {f"GoldenB_{g}": cs for g, cs in groups.items()}
    known = set(settings["sam3"]["classes"]) | {IGNORE}
    windows = read_windows(REPO / settings["windows"])
    if missing := [w["name"] for w in windows if not (cvat / f"{w['name']}.xml").exists()]:
        raise FileNotFoundError(f"not in {cvat}: {missing}")

    sums: dict[str, str] = {}
    frame_hash = hashlib.sha256()
    counts = {}
    for w in windows:
        name, n = w["name"], w["n_frames"]
        tracks = read_cvat(cvat / f"{name}.xml", n)
        if unknown := sorted({t["label"] for t in tracks} - known):
            raise ValueError(f"{name}: labels that are not classes: {unknown}")
        pictures = [frames / name / file_name(w, k) for k in range(n)]
        size = json.loads(pictures[0].with_suffix(".json").read_text())
        ini = "[Sequence]\n" + "".join(
            f"{k}={v}\n"
            for k, v in [
                ("name", name),
                ("imDir", "img1"),
                ("frameRate", round(w["sample_fps"])),
                ("seqLength", n),
                ("imWidth", size["width"]),
                ("imHeight", size["height"]),
                ("imExt", ".jpg"),
            ]
        )
        for s, classes in sets.items():
            seq = out / f"{s}-{SPLIT}" / name
            write_text(seq / "gt" / "gt.txt", mot_text(gt_rows(tracks, classes)), sums, out)
            write_text(seq / "seqinfo.ini", ini, sums, out)
            (seq / "img1").mkdir(exist_ok=True)
            for k, p in enumerate(pictures, 1):
                shutil.copyfile(p, seq / "img1" / f"{k:06d}.jpg")
        for p in pictures:
            frame_hash.update(p.read_bytes())

        c = {}
        for g, classes in list(groups.items()) + [(IGNORE, [IGNORE])]:
            of_group = [t for t in tracks if t["label"] in classes]
            c[f"{g}_tracks"] = len(of_group)
            c[f"{g}_boxes"] = sum(len(t["boxes"]) for t in of_group)
        counts[name] = c
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in counts[name].items()))

    for s in sets:
        seqmap = "name\n" + "".join(f"{w['name']}\n" for w in windows)
        write_text(out / "seqmaps" / f"{s}-{SPLIT}.txt", seqmap, sums, out)
    total = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}
    print("total: " + ", ".join(f"{k} {v}" for k, v in total.items()), f"-> {out}")
    for path, digest in sorted(sums.items()):
        print(f"sha256 {digest}  {path}")
    n_frames = sum(w["n_frames"] for w in windows)
    print(f"sha256 {frame_hash.hexdigest()}  (all {n_frames} frames in img1/, in window order)")
    return counts
