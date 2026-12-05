"""CVAT exports of the golden frames -> the golden ground truth that detections are scored on (P2).

    from perception.labeling.golden_truth import build
    build([f"{OUT_DIR}/cvat/golden-scratch.json", f"{OUT_DIR}/cvat/golden-drafts.json"],
          frames=f"{OUT_DIR}/frames", out=f"{OUT_DIR}/ground_truth/test")

CVAT exports (COCO 1.0) have a fifth class, `ignore` (guide §4). Here each `ignore` box becomes a
COCO crowd region (`iscrowd: 1`) once for each of the four classes, and the `ignore` class is
dropped. COCO scoring then counts a detection inside the region neither as a hit nor as a false
alarm, and never counts an object inside it as missed. The pictures are copied next to the
annotation file, the layout evaluation/team1/detection_map.py reads (`<dataset>/<split>/`).
It prints the SHA-256 of the annotation file, so a rebuild can be checked against the frozen version
recorded in data/README.md.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from perception.labeling.golden_prelabels import check_out_dir, load_settings
from perception.labeling.sam3_labels import REPO

CONFIG = REPO / "configs/labeling/golden_A_prelabels.yaml"
IGNORE = "ignore"


def to_ground_truth(exports: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    """Several CVAT COCO exports -> one COCO file: `classes` only, ignore boxes as crowd regions."""
    gt: dict[str, Any] = {"info": {"description": "golden ground truth", "ignore_regions": 0}}
    gt["licenses"] = []
    gt |= {"images": [], "annotations": []}
    gt["categories"] = [
        {"id": i + 1, "name": c, "supercategory": ""} for i, c in enumerate(classes)
    ]
    class_id = {c: i + 1 for i, c in enumerate(classes)}
    names: set[str] = set()

    def add(image_id: int, cat: int, bbox: list[float], crowd: int) -> None:
        ann = {"id": len(gt["annotations"]) + 1, "image_id": image_id, "category_id": cat}
        ann |= {"bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": crowd}
        gt["annotations"].append(ann)

    for export in exports:
        labels = {c["id"]: c["name"] for c in export["categories"]}
        if unknown := sorted(set(labels.values()) - set(classes) - {IGNORE}):
            raise ValueError(f"labels that are not classes: {unknown}")
        new_id = {}
        for image in export["images"]:
            name = image["file_name"]
            if name.startswith("practice_"):
                raise ValueError(f"{name} is a practice frame, not a golden one")
            if name in names:
                raise ValueError(f"{name} is in two exports")
            names.add(name)
            new_id[image["id"]] = len(gt["images"]) + 1
            gt["images"].append(
                {"id": new_id[image["id"]], "file_name": name}
                | {k: image[k] for k in ("width", "height")}
            )
        for ann in export["annotations"]:
            bbox = [float(v) for v in ann["bbox"]]
            if bbox[2] <= 0 or bbox[3] <= 0:
                raise ValueError(f"empty box {bbox} in {ann}")
            image_id, label = new_id[ann["image_id"]], labels[ann["category_id"]]
            if label == IGNORE:
                gt["info"]["ignore_regions"] += 1
                for cat in class_id.values():
                    add(image_id, cat, bbox, crowd=1)
            else:
                add(image_id, class_id[label], bbox, crowd=int(ann.get("iscrowd", 0)))
    return gt


def build(
    exports: list[str | Path], frames: str | Path, out: str | Path, config: str | Path = CONFIG
) -> Path:
    """Write out/_annotations.coco.json and copy the frames it names next to it. Returns `out`."""
    classes = load_settings(config)["sam3"]["classes"]
    gt = to_ground_truth([json.loads(Path(e).read_text()) for e in exports], classes)
    if missing := [
        i["file_name"] for i in gt["images"] if not (Path(frames) / i["file_name"]).exists()
    ]:
        raise FileNotFoundError(f"not in {frames}: {missing[:3]}")
    out = Path(out)
    check_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    for image in gt["images"]:
        shutil.copyfile(Path(frames) / image["file_name"], out / image["file_name"])
    data = json.dumps(gt).encode()  # bytes, so the checksum is the same on every OS
    (out / "_annotations.coco.json").write_bytes(data)
    print(summary(gt, classes), f"-> {out}")
    print(f"sha256 of _annotations.coco.json: {hashlib.sha256(data).hexdigest()}")
    return out


def summary(gt: dict[str, Any], classes: list[str]) -> str:
    """'100 frames | person 812, backpack 40, handbag 33, suitcase 5 | ignore 12' (ignore boxes)."""
    per_class = {c: 0 for c in classes}
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            per_class[classes[a["category_id"] - 1]] += 1
    counts = ", ".join(f"{c} {n}" for c, n in per_class.items())
    return f"{len(gt['images'])} frames | {counts} | ignore {gt['info']['ignore_regions']}"
