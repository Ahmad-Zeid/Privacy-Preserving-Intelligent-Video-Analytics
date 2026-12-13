"""Missed-head rate of the pipeline's head blur on hand-labeled frames (P3).

    python -m perception.privacy.eval_missed_heads --config configs/privacy/missed_heads.yaml \
        --dataset-dir /content/golden --split test \
        --out-dir /content/drive/MyDrive/faceblind-va/runs/missed-heads

`dataset-dir/<split>/` holds the frames and `_annotations.coco.json` (the CVAT export, same
layout as `evaluation/team1/detection_map.py`). Each frame goes through exactly what the pipeline
does before tracking: RF-DETR finds people, RTMPose finds head joints, every person's head box is
blurred. Then the blur boxes are scored against the labeled heads (team1/missed_heads.py).

Writes metrics.json (git commit, configs, dataset, scores) and, with --examples N, the N worst
misses as images (blurred frame, missed head outlined in red) for the failure-case review. Golden
frames are MEVA (CC BY 4.0); never write staged-footage frames anywhere but the private Drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from evaluation.team1.missed_heads import (
    covered_fraction,
    head_inside_detection,
    matched_by_detection,
    missed_head_rate,
    proxy_heads,
)
from perception.reid.train_osnet import git_commit

REPO = Path(__file__).resolve().parents[2]


def xywh_to_xyxy(b: list[float]) -> list[float]:
    x, y, w, h = b
    return [x, y, x + w, y + h]


def load_ground_truth(
    coco: dict[str, Any], cfg: dict[str, Any]
) -> tuple[str, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """(source, heads, persons) per image id. Heads: labeled heads if the export has any, else the
    person proxy, in which case heads[i][k] is the head of persons[i][k]."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    # Crowd boxes (iscrowd: 1) are the golden set's "ignore" regions (dense groups, posters of
    # people), not single people: never turn them into heads.
    labeled = [a for a in coco["annotations"] if not a.get("iscrowd", 0)]
    heads = [a for a in labeled if names[a["category_id"]] == cfg["head_category"]]
    source = "labeled_heads" if heads else "person_proxy"
    people = [a for a in labeled if names[a["category_id"]] == cfg["person_category"]]

    def per_image(anns: list[dict[str, Any]]) -> dict[int, np.ndarray]:
        by_image: dict[int, list[list[float]]] = {im["id"]: [] for im in coco["images"]}
        for a in anns:
            by_image[a["image_id"]].append(xywh_to_xyxy(a["bbox"]))
        return {i: np.array(b, dtype=float).reshape(-1, 4) for i, b in by_image.items()}

    persons = per_image(people)
    if source == "labeled_heads":
        return source, per_image(heads), persons
    return (
        source,
        {i: proxy_heads(b, cfg["proxy_top_fraction"]) for i, b in persons.items()},
        persons,
    )


def blur_boxes_for(frame_bgr: np.ndarray, detector, blurrer) -> tuple[np.ndarray, np.ndarray]:
    """What the pipeline blurs in one frame (blurs `frame_bgr` in place).

    Returns (blur boxes, detected person boxes)."""
    h, w = frame_bgr.shape[:2]
    det = detector(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    persons = np.clip(det.xyxy[det.data["cls"] == "person"], 0, [w, h, w, h])
    _, heads = blurrer(frame_bgr, persons)
    return heads[~np.isnan(heads).any(axis=1)], persons


def save_examples(
    rows: list[tuple[float, Path, np.ndarray]], frames: dict[Path, np.ndarray], out: Path, n: int
) -> None:
    """The n least-covered heads, outlined in red on the already-blurred frame."""
    out.mkdir(parents=True, exist_ok=True)
    for k, (cov, path, head) in enumerate(sorted(rows, key=lambda r: r[0])[:n]):
        img = frames[path].copy()
        x1, y1, x2, y2 = np.round(head).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(str(out / f"{k:02d}_cov{cov:.2f}_{path.stem}.jpg"), img)


def run(config: Path, dataset_dir: Path, split: str, out_dir: Path, examples: int = 0) -> dict:
    from perception.detector.rfdetr_detector import Detector
    from perception.privacy.head_blur import HeadBlurrer

    cfg = yaml.safe_load(config.read_text())
    pcfg = yaml.safe_load((REPO / cfg["perception_config"]).read_text())
    folder = dataset_dir / split
    ann = folder / "_annotations.coco.json"
    coco = json.loads(ann.read_text())
    source, gt, gt_persons = load_ground_truth(coco, cfg)

    detector, blurrer = Detector(pcfg["detector"]), HeadBlurrer(pcfg["privacy"])
    heads, blurs, found, worst, kept = [], [], [], [], {}
    for im in coco["images"]:
        path = folder / im["file_name"]
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        blur, det_persons = blur_boxes_for(frame, detector, blurrer)
        heads.append(gt[im["id"]])
        blurs.append(blur)
        if source == "person_proxy":
            found.append(matched_by_detection(gt_persons[im["id"]], det_persons, cfg["match_iou"]))
        else:
            found.append(head_inside_detection(gt[im["id"]], det_persons))
        if examples:
            for h in gt[im["id"]]:
                cov = covered_fraction(h, blur)
                if cov < cfg["min_coverage"]:
                    worst.append((cov, path, h))
                    kept[path] = frame
    edges = cfg["size_edges_px"]
    scores = {"main": missed_head_rate(heads, blurs, cfg["min_coverage"], edges, found)}
    for c in cfg["report_coverages"]:
        scores[f"coverage_{c}"] = missed_head_rate(heads, blurs, c, edges, found)
    weights = pcfg["detector"].get("weights") or os.environ.get("FACEBLIND_DETECTOR_WEIGHTS")
    result = {
        "git_commit": git_commit(),
        "config": cfg,
        "perception_config": pcfg,
        # which detector ran: the config value, else the env var the pipeline also reads, else COCO
        "detector_weights": Path(weights).name if weights else "coco",
        "ground_truth": source,
        "dataset": {
            "dir": str(dataset_dir),
            "split": split,
            "images": len(coco["images"]),
            "sha256": hashlib.sha256(ann.read_bytes()).hexdigest()[:16],
        },
        "scores": scores,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if examples:
        save_examples(worst, kept, out_dir / "missed_examples", examples)
    m = scores["main"]
    print(f"ground truth: {source}, {m['heads']} heads in {len(coco['images'])} frames")
    print(f"missed-head rate {m['rate']:.1%} (95% CI {m['ci95'][0]:.1%}-{m['ci95'][1]:.1%})")
    for k, v in m["by_detection"].items():
        if v["heads"]:
            print(f"  {k}: {v['missed']} of {v['heads']} heads missed ({v['rate']:.1%})")
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--examples", type=int, default=0, help="save this many worst misses as images")
    a = p.parse_args(argv)
    run(a.config, a.dataset_dir, a.split, a.out_dir, a.examples)


if __name__ == "__main__":
    main()
