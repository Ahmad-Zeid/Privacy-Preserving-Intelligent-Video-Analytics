"""SAM 3's 13 classes -> the 4 classes active learning uses, and COCO files -> boxes per frame.

`merge_classes` differs from `labels.classes` in perception/detector/train.py: that one drops the
boxes of classes it doesn't keep; this one first renames merged classes (briefcase and shopping bag
-> handbag, as on golden A), then drops the rest.
"""

from __future__ import annotations

from typing import Any


def merge_classes(
    coco: dict[str, Any], classes: list[str], merge: dict[str, str]
) -> dict[str, Any]:
    """The same COCO labels with only `classes`, numbered 1.. in order; `merge` renames first."""
    if outside := sorted(set(merge.values()) - set(classes)):
        raise ValueError(f"merge targets not in classes: {outside}")
    name = {c["id"]: merge.get(c["name"], c["name"]) for c in coco["categories"]}
    new = {n: i + 1 for i, n in enumerate(classes)}
    anns = [
        a | {"category_id": new[name[a["category_id"]]]}
        for a in coco["annotations"]
        if name[a["category_id"]] in new
    ]
    cats = [{"id": i, "name": n, "supercategory": ""} for n, i in new.items()]
    return coco | {"annotations": anns, "categories": cats}


def as_frames(coco: dict[str, Any]) -> dict[str, dict[str, list]]:
    """{file_name: {boxes [x0, y0, x1, y1], scores, labels (class names)}}, every image included."""
    name = {c["id"]: c["name"] for c in coco["categories"]}
    by_id = {i["id"]: i["file_name"] for i in coco["images"]}
    frames: dict[str, dict[str, list]] = {
        f: {"boxes": [], "scores": [], "labels": []} for f in by_id.values()
    }
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        f = frames[by_id[a["image_id"]]]
        f["boxes"].append([x, y, x + w, y + h])
        f["scores"].append(a.get("score", 1.0))  # human labels have no score
        f["labels"].append(name[a["category_id"]])
    return frames
