"""Detection scores (mAP) of the ready-made RF-DETR next to a fine-tuned one, per class.

    from evaluation.team1.detection_map import compare
    compare("small", dataset_dir, out="scores.json")                           # ready-made only
    compare("small", dataset_dir, out="scores.json", checkpoint="best.pth")    # both

`dataset_dir/<split>/` holds images and `_annotations.coco.json` (same layout as training). Needs
pycocotools (installed with "rfdetr[train]"). On SAM 3 labels the fine-tuned model has an advantage,
because it learned from the same teacher. Only the human-labeled golden set is a fair comparison.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from perception.detector.rfdetr_detector import SIZES
from perception.detector.train import git_commit

METRICS = ("AP", "AP50", "AP_small")


def to_results(image_id: int, xyxy, scores, names, category_ids: dict[str, int]) -> list[dict]:
    """One image's detections as COCO results. Classes the dataset doesn't have are dropped."""
    out = []
    for (x0, y0, x1, y1), s, n in zip(np.asarray(xyxy, float), scores, names, strict=True):
        if n in category_ids:
            box = [x0, y0, x1 - x0, y1 - y0]
            out.append({"image_id": image_id, "category_id": category_ids[n]})
            out[-1] |= {"bbox": [float(v) for v in box], "score": float(s)}
    return out


def summarize(precision: np.ndarray, class_names: list[str]) -> dict[str, dict[str, float | None]]:
    """COCOeval's precision[IoU, recall, class, size, max dets] -> scores per class and "all".

    "all" is the mean over classes that have labels; -1 marks "no labels of this kind".
    """

    def mean(p: np.ndarray) -> float | None:
        return round(float(p[p > -1].mean()), 4) if (p > -1).any() else None

    out = {}
    for k, name in enumerate(class_names):
        p = precision[:, :, k, :, -1]
        out[name] = dict(
            zip(METRICS, (mean(p[..., 0]), mean(p[0, :, 0]), mean(p[..., 1])), strict=True)
        )
    out["all"] = {}
    for m in METRICS:
        have = [out[n][m] for n in class_names if out[n][m] is not None]
        out["all"][m] = round(float(np.mean(have)), 4) if have else None
    return out


def score(model, dataset_dir: Path, split: str) -> dict[str, dict[str, float | None]]:
    """Run a model on every image of a split and compute its scores."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    folder = Path(dataset_dir) / split
    coco = COCO(str(folder / "_annotations.coco.json"))
    category_ids = {c["name"]: c["id"] for c in coco.dataset["categories"]}
    results = []
    for image in coco.dataset["images"]:
        det = model.predict(str(folder / image["file_name"]), threshold=0.001)
        names = det.data["class_name"]
        results += to_results(image["id"], det.xyxy, det.confidence, names, category_ids)
    coco.dataset.setdefault("info", {})
    ev = COCOeval(coco, coco.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    return summarize(ev.eval["precision"], [coco.cats[i]["name"] for i in ev.params.catIds])


def compare(
    size: str,
    dataset_dir: str | Path,
    out: str | Path,
    checkpoint: str | Path | None = None,
    split: str = "valid",
) -> dict[str, Any]:
    """Score the ready-made model, and the fine-tuned one if given. Prints a table, saves JSON."""
    import rfdetr

    cls = getattr(rfdetr, SIZES[size])
    ann = Path(dataset_dir) / split / "_annotations.coco.json"
    run: dict[str, Any] = {"git_commit": git_commit(), "model": size, "split": split}
    run |= {"dataset": str(dataset_dir), "checkpoint": str(checkpoint) if checkpoint else None}
    run["labels_sha256"] = hashlib.sha256(ann.read_bytes()).hexdigest()[:12]
    run["ready_made"] = score(cls(), dataset_dir, split)
    if checkpoint:
        run["fine_tuned"] = score(cls.from_checkpoint(str(checkpoint)), dataset_dir, split)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(run, indent=2) + "\n")

    models = [m for m in ("ready_made", "fine_tuned") if m in run]
    print(f"{'':12}" + "".join(f"{m + ' ' + k:>22}" for k in METRICS for m in models))
    for name in run["ready_made"]:
        cells = [run[m][name][k] for k in METRICS for m in models]
        print(f"{name:12}" + "".join(f"{'-' if c is None else f'{c:.3f}':>22}" for c in cells))
    return run
