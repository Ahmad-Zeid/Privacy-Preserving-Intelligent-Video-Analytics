"""Detection scores (mAP) of the ready-made RF-DETR next to a fine-tuned one, per class.

    from evaluation.team1.detection_map import compare
    compare("small", dataset_dir, out="scores.json")                           # ready-made only
    compare("small", dataset_dir, out="scores.json", checkpoint="best.pth")    # both
    # golden A (configs/detector/golden_A_scoring.yaml): split "test", briefcase scored as handbag
    compare("medium", golden_dir, out="scores.json", checkpoint="best.pth", **golden_settings)

Every model is scored twice: on the clean pictures, and on the same pictures made to look like a bad
camera. The gain from fine-tuning comes with a 95% range: if it is all above 0, it isn't luck.

`dataset_dir/<split>/` holds images and `_annotations.coco.json` (same layout as training). Needs
pycocotools (installed with "rfdetr[train]"). On SAM 3 labels the fine-tuned model has an advantage,
because it learned from the same teacher. Only the human-labeled golden set is a fair comparison.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from perception.detector.damage import damage
from perception.detector.rfdetr_detector import SIZES
from perception.detector.train import git_commit

METRICS = ("AP", "AP50", "AP_small")
RECALLS = np.linspace(0, 1, 101)


def to_results(
    image_id: int, xyxy, scores, names, category_ids: dict[str, int], rename: dict | None = None
) -> list[dict]:
    """One image's detections as COCO results. Classes the dataset doesn't have are dropped.

    `rename` scores a predicted class as another, e.g. briefcase as handbag on golden A, whose
    handbag includes briefcases and shopping bags (golden detection guide §8).
    """
    out = []
    for (x0, y0, x1, y1), s, n in zip(np.asarray(xyxy, float), scores, names, strict=True):
        n = (rename or {}).get(n, n)
        if n in category_ids:
            box = [x0, y0, x1 - x0, y1 - y0]
            out.append({"image_id": image_id, "category_id": category_ids[n]})
            out[-1] |= {"bbox": [float(v) for v in box], "score": float(s)}
    return out


def summarize(
    precision: np.ndarray, class_names: list[str], known: set[str] | None = None
) -> dict[str, dict[str, float | None]]:
    """COCOeval's precision[IoU, recall, class, size, max dets] -> scores per class and "all".

    "all" is the mean over classes that have labels; -1 marks "no labels of this kind". With
    `known`, "all known" is the same mean over those classes only.
    """

    def mean(p: np.ndarray) -> float | None:
        return round(float(p[p > -1].mean()), 4) if (p > -1).any() else None

    out = {}
    for k, name in enumerate(class_names):
        p = precision[:, :, k, :, -1]
        out[name] = dict(
            zip(METRICS, (mean(p[..., 0]), mean(p[0, :, 0]), mean(p[..., 1])), strict=True)
        )
    groups = {"all": class_names}
    if known and set(class_names) - known:
        groups["all known"] = [n for n in class_names if n in known]
    for group, names in groups.items():
        out[group] = {}
        for m in METRICS:
            have = [out[n][m] for n in names if out[n][m] is not None]
            out[group][m] = round(float(np.mean(have)), 4) if have else None
    return out


class ClassMatches:
    """One class: which boxes were right, grouped by video, so whole videos can be redrawn.

    `ignored` [IoU threshold, detection]: boxes COCOeval counts as neither right nor wrong
    (inside an ignore region, iscrowd: 1).
    """

    def __init__(self, scores, right, group, labels_per_group, ignored=None):
        order = np.argsort(-np.asarray(scores), kind="stable")
        right = np.asarray(right, bool)[:, order]  # [IoU threshold, detection]
        ignored = np.zeros_like(right) if ignored is None else np.asarray(ignored, bool)[:, order]
        self.right, self.wrong = right & ~ignored, ~right & ~ignored
        self.group = np.asarray(group, int)[order]
        self.labels = np.asarray(labels_per_group, float)

    def ap(self, weight: np.ndarray) -> float:
        """COCO's average precision with video g counted weight[g] times. NaN without labels."""
        total = (self.labels * weight).sum()
        if total == 0:
            return float("nan")
        if not len(self.group):
            return 0.0
        w = weight[self.group]
        tp, fp = np.cumsum(self.right * w, 1), np.cumsum(self.wrong * w, 1)
        precision = tp / np.maximum(tp + fp, 1e-9)
        precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
        out = []
        for rec, pre in zip(tp / total, precision, strict=True):
            at = np.searchsorted(rec, RECALLS)
            out.append(np.where(at < len(pre), pre[np.minimum(at, len(pre) - 1)], 0).mean())
        return float(np.mean(out))


def gain_range(
    before: list[ClassMatches], after: list[ClassMatches], n: int = 200, seed: int = 0
) -> dict[str, float]:
    """mAP gain with a 95% range, from redrawing the test videos n times (paired bootstrap)."""

    def gain(weight):
        return np.nanmean([a.ap(weight) for a in after]) - np.nanmean(
            [b.ap(weight) for b in before]
        )

    videos, rng = len(before[0].labels), np.random.default_rng(seed)
    draws = [
        gain(np.bincount(rng.integers(videos, size=videos), minlength=videos)) for _ in range(n)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    values = {"gain": gain(np.ones(videos)), "low": low, "high": high}
    return {k: round(float(v), 4) for k, v in values.items()} | {"videos": videos}


def class_matches(ev) -> list[ClassMatches]:
    """The detections COCOeval matched, per class. Pictures in one folder are one video; a picture
    with no folder (golden set A: one frame per clip) is a video of its own."""
    ids, areas = ev.params.imgIds, len(ev.params.areaRng)
    names = [Path(ev.cocoGt.imgs[i]["file_name"]) for i in ids]
    videos = [str(n.parent) if n.parent != Path(".") else n.name for n in names]
    number = {v: n for n, v in enumerate(sorted(set(videos)))}
    out = []
    for k in range(len(ev.params.catIds)):
        scores, right, ignored, group, labels = [], [], [], [], np.zeros(len(number))
        for i, video in enumerate(videos):
            e = ev.evalImgs[k * areas * len(ids) + i]  # first area range = all sizes
            if e is not None:
                labels[number[video]] += (np.asarray(e["gtIgnore"]) == 0).sum()
                scores += list(e["dtScores"])
                right.append(np.asarray(e["dtMatches"]) > 0)
                ignored.append(np.asarray(e["dtIgnore"], bool).reshape(len(ev.params.iouThrs), -1))
                group += [number[video]] * len(e["dtScores"])
        empty = np.zeros((len(ev.params.iouThrs), 0), bool)
        hits = np.concatenate(right, 1) if right else empty
        skip = np.concatenate(ignored, 1) if ignored else empty
        out.append(ClassMatches(scores, hits, group, labels, skip))
    return out


def evaluate(model, dataset_dir: Path, split: str, damaged: bool, rename: dict | None = None):
    """Run a model on every picture of a split and match its boxes to the labels (COCOeval)."""
    import cv2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    folder = Path(dataset_dir) / split
    coco = COCO(str(folder / "_annotations.coco.json"))
    category_ids = {c["name"]: c["id"] for c in coco.dataset["categories"]}
    results = []
    for image in coco.dataset["images"]:
        bgr = cv2.imread(str(folder / image["file_name"]))
        if damaged:
            bgr = damage(bgr, image["file_name"])
        det = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=0.001)
        names = det.data["class_name"]
        results += to_results(image["id"], det.xyxy, det.confidence, names, category_ids, rename)
    coco.dataset.setdefault("info", {})
    ev = COCOeval(coco, coco.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    return ev


def compare(
    size: str,
    dataset_dir: str | Path,
    out: str | Path,
    checkpoint: str | Path | None = None,
    split: str = "valid",
    rename: dict[str, str] | None = None,
    model_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the ready-made model, and the fine-tuned one if given. Prints a table, saves JSON."""
    import rfdetr
    from rfdetr.assets.coco_classes import COCO_CLASSES

    cls = getattr(rfdetr, SIZES[size])
    known = set(COCO_CLASSES.values() if isinstance(COCO_CLASSES, dict) else COCO_CLASSES)
    ann = Path(dataset_dir) / split / "_annotations.coco.json"
    run: dict[str, Any] = {"git_commit": git_commit(), "model": size, "split": split}
    run |= {"dataset": str(dataset_dir), "checkpoint": str(checkpoint) if checkpoint else None}
    run["model_options"] = model_options or {}
    run["rename"] = rename or {}
    run["labels_sha256"] = hashlib.sha256(ann.read_bytes()).hexdigest()[:12]
    models = {"ready_made": lambda: cls(**(model_options or {}))}
    if checkpoint:
        models["fine_tuned"] = lambda: cls.from_checkpoint(str(checkpoint), **(model_options or {}))
    matches: dict[str, dict[str, list[ClassMatches]]] = {"clean": {}, "damaged": {}}
    for name, load in models.items():
        model, run[name] = load(), {}
        for pictures in matches:
            hurt = pictures == "damaged"
            ev = evaluate(model, Path(dataset_dir), split, damaged=hurt, rename=rename)
            classes = [ev.cocoGt.cats[i]["name"] for i in ev.params.catIds]
            run[name][pictures] = summarize(ev.eval["precision"], classes, known)
            # The gain only counts objects the original model knows: it can't find the others.
            pairs = zip(class_matches(ev), classes, strict=True)
            matches[pictures][name] = [m for m, c in pairs if c in known]
        del model
        gc.collect()
    if checkpoint:
        run["gain"] = {p: gain_range(m["ready_made"], m["fine_tuned"]) for p, m in matches.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(run, indent=2) + "\n")
    print_scores(run, list(models))
    return run


def print_scores(run: dict[str, Any], models: list[str]) -> None:
    for pictures in ("clean", "damaged"):
        print(f"\n{pictures} pictures, {run['split']} videos")
        print(f"{'':12}" + "".join(f"{m + ' ' + k:>22}" for k in METRICS for m in models))
        for name in run[models[0]][pictures]:
            cells = [run[m][pictures][name][k] for k in METRICS for m in models]
            print(f"{name:12}" + "".join(f"{'-' if c is None else f'{c:.3f}':>22}" for c in cells))
        if "gain" in run:
            g = run["gain"][pictures]
            verdict = "real" if g["low"] > 0 else "could be luck" if g["high"] > 0 else "worse"
            verdict = verdict if g["videos"] >= 10 else "too few videos to tell"
            print(
                f"gain {g['gain']:+.3f}, 95% range {g['low']:+.3f} to {g['high']:+.3f}: {verdict}"
                " (objects the original model knows)"
            )
