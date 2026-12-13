"""Recipe trial: fix freezing and the number of epochs once, before round 1 (P2).

    from perception.active_learning.trial import trial
    trial("configs/active_learning/al_v1.yaml", data_root="/content/data",
          backup_root=f"{DRIVE}/data", out_dir=f"{DRIVE}/runs/al-v1/trial")

20 random pool frames (1 per clip) with their raw SAM 3 labels in the 4 classes are trained twice
with configs/active_learning/recipe_v1.yaml: freeze_encoder false and true. RF-DETR scores SAM 3
valid (300 frames, 4 classes) after every epoch; both curves go in curves.csv and curves.png.
Before training, the starting model (coco_start, epoch 0) is scored on the same 300 frames next to
plain COCO; below `trial.start_check` x COCO the trial stops (checks.py). A GPU is required.
Golden A is never used. The train and valid SAM 3 archives are first copied from Drive to
data_root/archives/ (archive.local_archives) and only read there; from them, the labels, the 20
pictures and the 300 validation pictures are unpacked to data_root (local disk). Rerun after a
disconnect: archives already copied are skipped, and train() continues each run.
"""

from __future__ import annotations

import copy
import csv
import json
import random
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from perception.active_learning.archive import config_sha256, extract, local_archives, unpack
from perception.active_learning.checks import refuse_old_trial, require_gpu, start_check
from perception.active_learning.labels import merge_classes
from perception.active_learning.pool import load_pool
from perception.active_learning.select import combine, pick, write_round
from perception.active_learning.strategies import random_scores
from perception.labeling.golden_prelabels import check_out_dir
from perception.labeling.sam3_labels import REPO


def run_config(recipe: dict[str, Any], name: str, dataset: str, freeze: bool) -> dict[str, Any]:
    """The recipe for one run: its name, its dataset (under data_root) and freeze_encoder."""
    cfg = copy.deepcopy(recipe) | {"name": name, "dataset": dataset}
    cfg["model_options"] = dict(cfg.get("model_options") or {}) | {"freeze_encoder": freeze}
    return cfg


def write_split(coco: dict[str, Any], frames: list[str], source: Path, target: Path) -> None:
    """target/_annotations.coco.json with only these frames, and their pictures copied."""
    keep = [i for i in coco["images"] if i["file_name"] in set(frames)]
    ids = {i["id"] for i in keep}
    anns = [a for a in coco["annotations"] if a["image_id"] in ids]
    for image in keep:
        (target / image["file_name"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / image["file_name"], target / image["file_name"])
    (target / "_annotations.coco.json").write_text(
        json.dumps(coco | {"images": keep, "annotations": anns})
    )


def run_name(cfg: dict[str, Any], freeze: bool) -> str:
    return f"{cfg['name']}-trial-{'frozen' if freeze else 'unfrozen'}"


def valid_sample(valid: dict[str, Any], count: int, seed: int) -> list[str]:
    """The SAM 3 valid frames used for monitoring: the same seeded ones dataset_view would keep."""
    names = sorted(i["file_name"] for i in valid["images"])
    return sorted(random.Random(seed).sample(names, min(len(names), count)))


def read_curve(metrics_csv: str | Path) -> list[dict[str, float]]:
    """Validation mAP after each epoch, from RF-DETR's metrics.csv (epochs counted from 1)."""
    with open(metrics_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    columns = list(rows[0]) if rows else []
    if "val/mAP_50_95" not in columns:
        raise ValueError(f"{metrics_csv} has no val/mAP_50_95; columns: {columns}")
    return [
        {"epoch": int(float(r["epoch"])) + 1, "mAP_50_95": float(r["val/mAP_50_95"])}
        | {"mAP_50": float(r["val/mAP_50"]) if r.get("val/mAP_50") else None}
        for r in rows
        if r["val/mAP_50_95"]
    ]


def levels_off(curve: list[dict[str, float]], share: float = 0.95) -> int | None:
    """First epoch whose mAP reaches `share` of the run's best: a hint, to read with the plot."""
    if not curve:
        return None
    best = max(p["mAP_50_95"] for p in curve)
    return next(p["epoch"] for p in curve if p["mAP_50_95"] >= share * best)


def plot_curves(curves: dict[str, list[dict[str, float]]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, curve in curves.items():
        ax.plot([p["epoch"] for p in curve], [p["mAP_50_95"] for p in curve], label=name)
    ax.set(xlabel="epoch", ylabel="SAM 3 valid mAP@[.5:.95] (4 classes)")
    ax.set_title("Recipe trial: 20 frames, raw SAM 3 labels")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def trial(
    config: str | Path,
    data_root: str | Path,
    backup_root: str | Path,
    out_dir: str | Path,
    train_fn: Callable[..., Any] | None = None,
    start_scorer: Callable[..., dict[str, float | None]] | None = None,
) -> dict[str, Any]:
    """Unpack, pick, build the dataset, check the starting model (epoch 0), train both runs, save
    curves. Returns run.json. `train_fn` / `start_scorer`: fakes for tests (None = RF-DETR, GPU)."""
    if train_fn is None:
        require_gpu()  # before anything is copied: nothing trains on a CPU runtime
        from perception.detector.train import train as train_fn
    cfg = yaml.safe_load(Path(config).read_text())
    recipe = yaml.safe_load((REPO / cfg["recipe"]).read_text())
    data_root, out = Path(data_root), Path(out_dir)
    check_out_dir(out)
    names = [run_name(cfg, freeze) for freeze in cfg["trial"]["freeze_encoder"]]
    refuse_old_trial(out, names)  # never continue runs made before the start check
    labels = data_root / cfg["pseudo_labels"]
    backup = local_archives(cfg, backup_root, data_root)  # Drive -> local disk; read only there
    clips = {s: (REPO / cfg[f"{s}_clips"]).read_text().split() for s in ("train", "valid")}
    found = {s: unpack(backup, labels, s, clips[s], images=False) for s in clips}
    for s, f in found.items():
        print(f"SAM 3 {s}: {f['found']}/{f['clips']} clips, {f['frames']} frames")

    pool, _ = load_pool(cfg, data_root)
    seed = cfg["seed"]
    n = cfg["trial"]["frames"]
    picks = pick(random_scores(pool, f"{seed}-trial"), n, cfg["max_per_clip"], f"{seed}-trial")
    frames = [p["frame"] for p in picks]
    valid = merge_classes(
        json.loads((labels / "valid/_annotations.coco.json").read_text()),
        cfg["classes"],
        cfg["merge"],
    )
    valid_frames = valid_sample(valid, recipe["labels"]["valid_images"], seed)
    extract(backup, labels, "train", frames)
    extract(backup, labels, "valid", valid_frames)

    dataset = f"al/{cfg['name']}/trial"
    train = merge_classes(
        json.loads((labels / "train/_annotations.coco.json").read_text()),
        cfg["classes"],
        cfg["merge"],
    )
    write_split(train, frames, labels / "train", data_root / dataset / "train")
    write_split(valid, valid_frames, labels / "valid", data_root / dataset / "valid")
    # epoch 0: the starting model must score near plain COCO, or nothing is trained
    check = start_check(out, data_root / dataset, recipe, cfg, start_scorer)

    write_round(out, 0, combine({"random": picks}, ["random"]), cfg)
    runs, curves = {}, {}
    for freeze in cfg["trial"]["freeze_encoder"]:
        name = run_name(cfg, freeze)
        run_dir = out / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(run_config(recipe, name, dataset, freeze), sort_keys=False)
        )
        train_fn(run_dir / "config.yaml", data_root, seed, run_dir)
        curves[name] = read_curve(run_dir / "metrics.csv")
        final = run_dir / cfg["checkpoint_file"]
        runs[name] = {"freeze_encoder": freeze, "levels_off_epoch": levels_off(curves[name])}
        runs[name] |= {"final_checkpoint": str(final) if final.exists() else None}
        runs[name]["best"] = max(curves[name], key=lambda p: p["mAP_50_95"], default=None)
        runs[name]["last"] = curves[name][-1] if curves[name] else None

    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run", "epoch", "mAP_50_95", "mAP_50"])
        w.writeheader()
        for name, curve in curves.items():
            for p in curve:
                w.writerow({"run": name} | p)
    try:
        plot_curves(curves, out / "curves.png")
    except ImportError:
        print("matplotlib is not installed: no curves.png (curves.csv has the numbers)")

    run = json.loads((out / "run.json").read_text())
    run |= {"recipe": recipe, "frames": frames, "valid_frames": len(valid_frames)}
    run |= {"sam3_archives": found, "sam3_config_sha256": config_sha256(backup), "runs": runs}
    run["start_check"] = check
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    for name, r in runs.items():
        print(f"{name}: levels off at epoch {r['levels_off_epoch']}, last {r['last']}")
    return run
