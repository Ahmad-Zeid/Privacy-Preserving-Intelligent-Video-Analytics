"""Fine-tune RF-DETR on a COCO-format dataset. Shared by P1 (pseudo-labels) and P2 (human labels).

    from perception.detector.train import train
    train(config="configs/detector/rfdetr_s_pseudolabel.yaml", data_root=DATA_ROOT, seed=0)

Needs RF-DETR's training packages: pip install "rfdetr[train]"

The dataset folder (`dataset` in the config, under data_root) must look like:

    train/_annotations.coco.json + images
    valid/_annotations.coco.json + images    picks the best epoch; never the golden test set

Writes to the run folder: run.json (commit, config, seed, dataset, scores) and the checkpoints.
Running the same command again after a Colab disconnect continues from the last finished epoch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

from perception.detector.rfdetr_detector import SIZES


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def describe_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Size, classes and a content hash per split, so a run records exactly which labels it used."""
    out = {}
    for split in ("train", "valid"):
        path = dataset_dir / split / "_annotations.coco.json"
        if not path.exists():
            raise FileNotFoundError(f"dataset is missing {path}")
        raw = path.read_bytes()
        coco = json.loads(raw)
        out[split] = {
            "images": len(coco["images"]),
            "boxes": len(coco["annotations"]),
            "classes": [c["name"] for c in coco["categories"]],
            "sha256": hashlib.sha256(raw).hexdigest()[:12],
        }
    return out


def best_scores(metrics_csv: Path) -> dict[str, float]:
    """Best value over all epochs of every validation mAP column RF-DETR logged."""
    best: dict[str, float] = {}
    with metrics_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                if key.startswith("val/") and "mAP" in key and value:
                    best[key] = max(float(value), best.get(key, float("-inf")))
    return best


def train(
    config: str | Path, data_root: str | Path, seed: int = 0, out_dir: str | Path | None = None
) -> dict[str, Any]:
    """Train one config. `out_dir` defaults to runs/<name>-s<seed> next to data_root (on Drive)."""
    cfg = yaml.safe_load(Path(config).read_text())
    dataset_dir = Path(data_root) / cfg["dataset"]
    run_name = f"{cfg['name']}-s{seed}"
    out = Path(out_dir) if out_dir else Path(data_root).resolve().parent / "runs" / run_name
    run = {"config": cfg, "seed": seed, "dataset": describe_dataset(dataset_dir)}

    run_file, last = out / "run.json", out / "last.ckpt"
    if last.exists():
        old = json.loads(run_file.read_text())
        if any(old[k] != run[k] for k in run):
            raise ValueError(f"{out} holds a run with other settings or data: use a new `name`")
        print(f"continuing from {last}")
    out.mkdir(parents=True, exist_ok=True)
    run = {"run_name": run_name, "git_commit": git_commit(), **run}
    run_file.write_text(json.dumps(run, indent=2) + "\n")

    import rfdetr

    model = getattr(rfdetr, SIZES[cfg["model"]])()
    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(out),
        seed=seed,
        resume=str(last) if last.exists() else None,
        **cfg["train"],
    )
    run["best_val"] = best_scores(out / "metrics.csv")
    run_file.write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run["best_val"], indent=2))
    return run
