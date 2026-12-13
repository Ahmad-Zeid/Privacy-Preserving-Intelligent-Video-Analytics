"""Golden A detections of every seed-0 model and plain COCO, per picture (P2, notebook part f).

    from perception.active_learning.golden_dets import predict_golden
    predict_golden("configs/active_learning/analysis_v1.yaml", DATA_ROOT, RUNS, local=LOCAL)  # GPU

scores.json only keeps summary numbers, so comparing two models frame by frame (paired bootstrap)
needs their boxes again. This re-runs golden A exactly as evaluation/team1/detection_map.py
evaluate() does (cv2 picture, the same damage, threshold 0.001, the same class renames, to_results)
and saves <runs>/analysis/detections/<model>__<clean|damaged>.json. Only seed 0 kept its weights;
seeds 1-2 are compared through their saved scores. A file already written is never redone.

evaluate_dets() scores saved boxes with COCOeval, as compare() does, and keeps the per-class matches
the bootstrap needs. Needs pycocotools (installed with "rfdetr[train]"), like compare().
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from evaluation.team1.detection_map import class_matches, summarize, to_results
from perception.active_learning.rounds import CONTROL, run_dir
from perception.active_learning.score_golden import ANNOTATIONS, local_golden
from perception.detector.train import git_commit
from perception.labeling.sam3_labels import REPO

PICTURES = ("clean", "damaged")
THRESHOLD = 0.001  # as evaluate(): every box, so COCOeval sees the whole precision-recall curve
COCO_MODEL = "x0-coco"


def configs(analysis_config: str | Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(analysis config, experiment config, golden A scoring config)."""
    acfg = yaml.safe_load(Path(analysis_config).read_text())
    exp = yaml.safe_load((REPO / acfg["experiment"]).read_text())
    golden = yaml.safe_load((REPO / exp["golden"]).read_text())
    return acfg, exp, golden


def model_list(exp: dict[str, Any], runs: str | Path) -> list[dict[str, Any]]:
    """Plain COCO (round 0), then every round's strategies and the control, seed 0."""
    seed = exp["training"]["seeds"][0]
    out = [{"model": COCO_MODEL, "round": 0, "strategy": "coco", "checkpoint": None}]
    out[0]["run_json"] = Path(runs) / COCO_MODEL / "run.json"
    for k in range(1, exp["rounds"] + 1):
        for name in [*exp["strategies"], CONTROL]:
            folder = run_dir(runs, k, name, seed)
            out.append({"model": f"round_{k}-{name}", "round": k, "strategy": name})
            out[-1] |= {"checkpoint": folder / exp["checkpoint_file"]}
            out[-1]["run_json"] = folder / "run.json"
    return out


def detections_path(runs: str | Path, model: str, pictures: str) -> Path:
    return Path(runs) / "analysis" / "detections" / f"{model}__{pictures}.json"


def labels_sha(annotations: Path) -> str:
    """The answer key's hash as compare() records it (labels_sha256, 12 characters)."""
    return hashlib.sha256(annotations.read_bytes()).hexdigest()[:12]


def _cv2_read(path: Path) -> np.ndarray:
    import cv2

    return cv2.imread(str(path))


def predict_golden(
    analysis_config: str | Path,
    data_root: str | Path,
    runs: str | Path,
    local: str | Path,
    load_fn: Callable[[str, Path | None], Any] | None = None,
    read: Callable[[Path], np.ndarray] | None = None,
    damage_fn: Callable[[np.ndarray, str], np.ndarray] | None = None,
) -> list[Path]:
    """Save every model's golden A boxes (clean and damaged); returns the files. Resumable."""
    _, exp, golden = configs(analysis_config)
    models = model_list(exp, runs)
    if missing := [str(m["checkpoint"]) for m in models[1:] if not m["checkpoint"].exists()]:
        raise FileNotFoundError(f"seed-0 weights missing: {missing}")
    if load_fn is None:
        from perception.active_learning.checks import require_gpu
        from perception.active_learning.predict import load_model as load_fn

        require_gpu()
    if read is None:
        read = _cv2_read
    if damage_fn is None:
        from perception.detector.damage import damage as damage_fn
    folder = local_golden(golden, data_root, local) / golden["split"]
    gt = json.loads((folder / ANNOTATIONS).read_text())
    category_ids = {c["name"]: c["id"] for c in gt["categories"]}
    sha, commit = labels_sha(folder / ANNOTATIONS), git_commit()
    paths = []
    for m in models:
        todo = [p for p in PICTURES if not detections_path(runs, m["model"], p).exists()]
        paths += [detections_path(runs, m["model"], p) for p in PICTURES]
        if not todo:
            print(f"{m['model']}: already saved")
            continue
        print(f"{m['model']}: predicting golden A ({', '.join(todo)})", flush=True)
        model = load_fn(exp["student"]["model"], m["checkpoint"])
        for pictures in todo:
            results = []
            for image in gt["images"]:
                bgr = read(folder / image["file_name"])
                if pictures == "damaged":
                    bgr = damage_fn(bgr, image["file_name"])
                rgb = np.ascontiguousarray(bgr[..., ::-1])
                det = model.predict(rgb, threshold=THRESHOLD)
                names = det.data["class_name"]
                results += to_results(
                    image["id"], det.xyxy, det.confidence, names, category_ids, golden["rename"]
                )
            out = {
                "model": m["model"],
                "checkpoint": None if m["checkpoint"] is None else str(m["checkpoint"]),
            }
            out |= {"pictures": pictures, "threshold": THRESHOLD, "labels_sha256": sha}
            out |= {
                "git_commit": commit,
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            out["results"] = results
            path = detections_path(runs, m["model"], pictures)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"tmp_{path.name}")
            tmp.write_text(json.dumps(out))
            tmp.replace(path)  # a disconnect never leaves half a file under the real name
        del model
    return paths


def evaluate_dets(gt_path: str | Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    """COCOeval on saved boxes: {classes, matches (per class, for the bootstrap), summary}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(str(gt_path))
    coco.dataset.setdefault("info", {})
    ev = COCOeval(coco, coco.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    classes = [ev.cocoGt.cats[i]["name"] for i in ev.params.catIds]
    return {
        "classes": classes,
        "matches": class_matches(ev),
        "summary": summarize(ev.eval["precision"], classes),
    }
