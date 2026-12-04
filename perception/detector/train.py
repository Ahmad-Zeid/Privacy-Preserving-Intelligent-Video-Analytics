"""Fine-tune RF-DETR on a COCO-format dataset. Shared by P1 (pseudo-labels) and P2 (human labels).

    from perception.detector.train import train
    train(config="configs/detector/rfdetr_s_pseudolabel.yaml", data_root=DATA_ROOT, seed=0)

Needs RF-DETR's training packages: pip install "rfdetr[train]"

The dataset folder (`dataset` in the config, under data_root) must look like:

    train/_annotations.coco.json + images
    valid/_annotations.coco.json + images    picks the best epoch; never the golden test set

Writes to the run folder: run.json (commit, config, seed, dataset, scores) and the checkpoints.
Running the same command again after a Colab disconnect continues from the last finished epoch. A
finished run is not repeated. From a terminal: python -m perception.detector.train --help
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import tempfile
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


def dataset_view(dataset_dir: Path, view: Path, options: dict[str, Any]) -> Path:
    """The same dataset with fewer pictures or without weak labels. Pictures are linked, not copied.

    Options: `min_score` drops training labels SAM 3 was less sure about (validation keeps all, so
    runs stay comparable); `train_images` / `valid_images` keep a fixed random part.
    """
    for split in ("train", "valid"):
        coco = json.loads((dataset_dir / split / "_annotations.coco.json").read_text())
        limit = options.get(f"{split}_images") or len(coco["images"])
        if limit < len(coco["images"]):
            coco["images"] = random.Random(0).sample(coco["images"], limit)
        ids = {i["id"] for i in coco["images"]}
        floor = options.get("min_score", 0) if split == "train" else 0
        coco["annotations"] = [
            a for a in coco["annotations"] if a["image_id"] in ids and a.get("score", 1) >= floor
        ]
        (view / split).mkdir(parents=True)
        for top in {Path(i["file_name"]).parts[0] for i in coco["images"]}:
            (view / split / top).symlink_to((dataset_dir / split / top).resolve())
        (view / split / "_annotations.coco.json").write_text(json.dumps(coco))
    return view


def run_score(run: dict[str, Any]) -> float | None:
    """A run's best validation mAP, or None if it did not finish."""
    scores = run.get("best_val") or {}
    return max((v for k, v in scores.items() if k.endswith("mAP_50_95")), default=None)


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
    out = Path(out_dir) if out_dir else Path(data_root).resolve().parent / "runs"
    out = out if out_dir else out / f"{cfg['name']}-s{seed}"
    if not cfg.get("labels"):
        return _train(cfg, dataset_dir, seed, out)
    with tempfile.TemporaryDirectory() as tmp:
        return _train(cfg, dataset_view(dataset_dir, Path(tmp), cfg["labels"]), seed, out)


def _train(cfg: dict[str, Any], dataset_dir: Path, seed: int, out: Path) -> dict[str, Any]:
    run_name = f"{cfg['name']}-s{seed}"
    run = {"config": cfg, "seed": seed, "dataset": describe_dataset(dataset_dir)}

    run_file, last = out / "run.json", out / "last.ckpt"
    if last.exists():
        old = json.loads(run_file.read_text())
        if any(old[k] != run[k] for k in run):
            raise ValueError(f"{out} holds a run with other settings or data: use a new `name`")
        if "best_val" in old:
            print(f"{out} is already finished")
            return old
        print(f"continuing from {last}")
    out.mkdir(parents=True, exist_ok=True)
    run = {"run_name": run_name, "git_commit": git_commit(), **run}
    run_file.write_text(json.dumps(run, indent=2) + "\n")

    import rfdetr

    model = getattr(rfdetr, SIZES[cfg["model"]])(**cfg.get("model_options", {}))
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


def leaderboard(runs_dir: str | Path, *patterns: str) -> list[tuple[float, str]]:
    """Finished runs, best first, by their best validation mAP. Patterns: "search/stage3-*" etc."""
    rows = []
    for f in (f for p in patterns or ("*",) for f in Path(runs_dir).glob(f"{p}/run.json")):
        score = run_score(json.loads(f.read_text()))
        if score is not None:
            rows.append((score, f.parent.relative_to(runs_dir).as_posix()))
    rows.sort(reverse=True)
    for value, name in rows:
        print(f"{value:.3f}  {name}")
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    train(a.config, a.data_root, a.seed, a.out_dir)


if __name__ == "__main__":
    main()
