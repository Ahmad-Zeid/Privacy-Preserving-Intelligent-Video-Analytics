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
import importlib.metadata
import json
import random
import subprocess
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from perception.detector.coco_start import coco_start_weights
from perception.detector.damage import damage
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


def _place(source: Path, target: Path, name: str, hurt: float) -> None:
    """Link a picture into a dataset view, or write a damaged copy of it."""
    if zlib.crc32(f"pick {name}".encode()) / 2**32 >= hurt:  # fixed choice per picture
        target.symlink_to(source.resolve())
        return
    import cv2

    cv2.imwrite(str(target), damage(cv2.imread(str(source)), name))


def only_classes(
    coco: dict[str, Any], keep: list[str], rename: dict[str, str] | None = None
) -> dict[str, Any]:
    """The same COCO labels with only `keep` classes, renumbered 1..n in that order."""
    name = {c["id"]: (rename or {}).get(c["name"], c["name"]) for c in coco["categories"]}
    if missing := sorted(set(keep) - set(name.values())):
        raise ValueError(f"classes not in the labels: {missing}")
    new = {n: i + 1 for i, n in enumerate(keep)}
    anns = [
        a | {"category_id": new[name[a["category_id"]]]}
        for a in coco["annotations"]
        if name[a["category_id"]] in new
    ]
    cats = [{"id": i, "name": n, "supercategory": ""} for n, i in new.items()]
    return coco | {"annotations": anns, "categories": cats}


def dataset_view(dataset_dir: Path, view: Path, options: dict[str, Any]) -> Path:
    """The same dataset with some pictures damaged, fewer pictures, or without weak labels.

    Options: `damaged_train` / `damaged_valid` is the share of pictures made to look like a bad
    camera (the others are linked, not copied); `min_score` drops training labels SAM 3 was less
    sure about (validation keeps all, so runs stay comparable); `train_images` / `valid_images` keep
    a random part; `classes` keeps only these classes, numbered 1.. in this order (the others' boxes
    are dropped, as if never labeled).
    """
    for split in ("train", "valid"):
        coco = json.loads((dataset_dir / split / "_annotations.coco.json").read_text())
        if keep := options.get("classes"):
            coco = only_classes(coco, keep, options.get("rename"))
        limit = options.get(f"{split}_images") or len(coco["images"])
        if limit < len(coco["images"]):
            coco["images"] = random.Random(0).sample(coco["images"], limit)
        ids = {i["id"] for i in coco["images"]}
        floor = options.get("min_score", 0) if split == "train" else 0
        coco["annotations"] = [
            a for a in coco["annotations"] if a["image_id"] in ids and a.get("score", 1) >= floor
        ]
        hurt = options.get(f"damaged_{split}", 0)
        names = [i["file_name"] for i in coco["images"]]
        for folder in {(view / split / n).parent for n in names}:
            folder.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor() as pool:
            jobs = [
                pool.submit(_place, dataset_dir / split / n, view / split / n, n, hurt)
                for n in names
            ]
            for job in jobs:
                job.result()
        (view / split / "_annotations.coco.json").write_text(json.dumps(coco))
    return view


# GPU memory one training picture needs, relative to Medium at 576 px (measured: 4 fit a 16 GB T4)
SIZE_MEMORY = {"nano": 0.5, "small": 0.75, "medium": 1.0, "base": 1.0, "large": 2.0}


def gpu_memory_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).total_memory / 2**30


def fit_batch(cfg: dict[str, Any], gpu_gb: float | None) -> dict[str, Any]:
    """`batch_size: auto`: as many pictures per step as the GPU holds, same pictures per update.

    The model sees the same `images_per_update` either way, so results match; a bigger GPU takes
    fewer, larger steps (faster). T4 16 GB: 4 x 4; L40S 48 GB: 8 x 2; A100 80 GB: 16 x 1.
    """
    train = dict(cfg["train"])
    if train.get("batch_size") != "auto":
        return train
    per_update = train.pop("images_per_update")
    need = SIZE_MEMORY[cfg["model"]] * (train.get("resolution", 576) / 576) ** 2
    fits = (gpu_gb or 14) / 3.5 / need  # no GPU visible: as on a T4
    batch = 1
    while batch * 2 <= min(fits, per_update):
        batch *= 2
    return train | {"batch_size": batch, "grad_accum_steps": per_update // batch}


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

    prior_scores, history = {}, []
    run_file, last = out / "run.json", out / "last.ckpt"
    if last.exists():
        old = json.loads(run_file.read_text())
        if any(old[k] != run[k] for k in run):
            raise ValueError(f"{out} holds a run with other settings or data: use a new `name`")
        if "best_val" in old:
            print(f"{out} is already finished")
            return old
        if (out / "metrics.csv").exists():
            prior_scores = best_scores(out / "metrics.csv")
        history = old.get("resume_history", []) + [
            {
                "git_commit": old.get("git_commit"),
                "checkpoint": str(last),
                "best_val_before_resume": prior_scores,
            }
        ]
        print(f"continuing from {last}")
    out.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("rfdetr", "torch", "torchvision", "transformers", "wandb"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    run = {
        "run_name": run_name,
        "git_commit": git_commit(),
        "versions": versions,
        "resume_history": history,
        **run,
    }
    run_file.write_text(json.dumps(run, indent=2) + "\n")

    import rfdetr

    size, options = getattr(rfdetr, SIZES[cfg["model"]]), dict(cfg.get("model_options", {}))
    if cfg.get("coco_start") is not None:  # each class starts from its COCO row (coco_start.py)
        coco = json.loads((dataset_dir / "train/_annotations.coco.json").read_text())
        coco_weights = size(**options).model_config.pretrain_weights
        start = out / "coco_start.pth"
        options["pretrain_weights"] = str(
            coco_start_weights(coco_weights, coco["categories"], cfg["coco_start"], start)
        )
    model = size(**options)
    steps = fit_batch(cfg, gpu_memory_gb())
    steps["notes"] = {"git_commit": run["git_commit"], "dataset": run["dataset"], "seed": seed}
    run["resolved_train"] = steps
    run_file.write_text(json.dumps(run, indent=2) + "\n")
    print(f"{steps['batch_size']} pictures per step x {steps['grad_accum_steps']} steps per update")
    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(out),
        seed=seed,
        resume=str(last) if last.exists() else None,
        **steps,
    )
    current_scores = best_scores(out / "metrics.csv")
    run["best_val"] = {
        key: max(prior_scores.get(key, float("-inf")), current_scores.get(key, float("-inf")))
        for key in prior_scores.keys() | current_scores.keys()
    }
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
