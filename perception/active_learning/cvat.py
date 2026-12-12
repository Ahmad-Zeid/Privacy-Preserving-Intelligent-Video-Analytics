"""CVAT tasks for an active-learning round, and their corrections back to COCO (P2).

    from perception.active_learning.cvat import export_round, import_round
    export_round(f"{RUN}/round1/cvat", 1, rows, teacher_coco, images_dir, cfg["classes"])
    coco = import_round({"random": export1, ...}, f"{RUN}/round1/cvat/manifest.csv", cfg["classes"])

One CVAT job per strategy (`job` in picks.csv): <job>/images.zip and <job>/prelabels_coco.json
(SAM 3 drafts in the 4 classes, without scores). CVAT keeps no folders, so a frame
<clip>/<n>.jpg is named <clip>__<n>.jpg; manifest.csv maps the names back. The CVAT project has
exactly the 4 classes and no `ignore` label: RF-DETR's training would treat an ignore region as
background (crowd boxes are dropped before the loss), so the import refuses one.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from perception.active_learning.select import jobs
from perception.active_learning.timelog import write_template
from perception.labeling.golden_prelabels import check_out_dir, cvat_coco, write_zip
from perception.labeling.golden_truth import IGNORE, to_ground_truth

MANIFEST = ["job", "cvat_name", "frame", "clip", "strategies", "n_drafts"]


def cvat_name(frame: str) -> str:
    """clip/00150.jpg -> clip__00150.jpg (CVAT keeps no folders)."""
    return frame.replace("/", "__")


def records(coco: dict[str, Any], frames: list[str], classes: list[str]) -> list[dict[str, Any]]:
    """The frames' boxes in the form golden_prelabels.cvat_coco takes, under their CVAT names."""
    name = {c["id"]: c["name"] for c in coco["categories"]}
    image = {i["file_name"]: i for i in coco["images"]}
    out = []
    for f in frames:
        anns = [a for a in coco["annotations"] if a["image_id"] == image[f]["id"]]
        boxes = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
        rec = {"file_name": cvat_name(f), "width": image[f]["width"]}
        rec |= {"height": image[f]["height"], "boxes": boxes}
        rec["scores"] = [a.get("score", 1.0) for a in anns]
        rec["labels"] = [classes.index(name[a["category_id"]]) for a in anns]
        out.append(rec)
    return out


def export_round(
    out_dir: str | Path,
    round_no: int,
    rows: list[dict[str, Any]],
    teacher: dict[str, Any],
    images: str | Path,
    classes: list[str],
) -> Path:
    """One CVAT job per strategy, manifest.csv and an empty timing_log.csv in out_dir."""
    out = Path(out_dir)
    check_out_dir(out)
    if [c["name"] for c in teacher["categories"]] != classes:
        raise ValueError(f"drafts must have exactly the classes {classes}")
    picked_by: dict[str, list[str]] = {}
    for r in rows:
        picked_by.setdefault(r["frame"], []).append(r["strategy"])
    manifest = []
    for job, frames in jobs(rows).items():
        folder = out / job / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        for f in frames:
            shutil.copyfile(Path(images) / f, folder / cvat_name(f))
        write_zip(out / job / "images.zip", [folder / cvat_name(f) for f in frames])
        recs = records(teacher, frames, classes)
        (out / job / "prelabels_coco.json").write_text(json.dumps(cvat_coco(recs, classes)))
        for f, rec in zip(frames, recs, strict=True):
            manifest.append(
                {"job": job, "cvat_name": cvat_name(f), "frame": f, "clip": f.split("/")[0]}
                | {"strategies": ";".join(picked_by[f]), "n_drafts": len(rec["boxes"])}
            )
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, MANIFEST)
        w.writeheader()
        w.writerows(manifest)
    write_template(out / "timing_log.csv", round_no, rows)
    return out


def import_round(
    exports: dict[str, dict[str, Any]], manifest: str | Path, classes: list[str]
) -> dict[str, Any]:
    """CVAT exports (one per job) -> one COCO file of the corrected frames, original names."""
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if missing := sorted({r["job"] for r in rows} - set(exports)):
        raise ValueError(f"no CVAT export for the jobs {missing}")
    for job, export in exports.items():
        ignore = {c["id"] for c in export["categories"] if c["name"] == IGNORE}
        if any(a["category_id"] in ignore for a in export["annotations"]):
            raise ValueError(f"{job}: `ignore` boxes are not used in active learning")
        want = {r["cvat_name"] for r in rows if r["job"] == job}
        got = {i["file_name"] for i in export["images"]}
        if got != want:
            lost, extra = sorted(want - got), sorted(got - want)
            raise ValueError(f"{job} job: frames missing {lost}, not in this job {extra}")
    coco = to_ground_truth(list(exports.values()), classes)
    frame = {r["cvat_name"]: r["frame"] for r in rows}
    for image in coco["images"]:
        image["file_name"] = frame[image["file_name"]]
    coco["info"] = {"description": "active-learning corrections"}
    return coco
