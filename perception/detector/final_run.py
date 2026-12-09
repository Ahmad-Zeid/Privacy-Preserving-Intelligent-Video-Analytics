"""Colab driver for one full-pipeline detector candidate; test data never selects settings."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from evaluation.team1.detection_map import compare, evaluate, summarize
from perception.detector.coco_start import coco_start_weights
from perception.detector.rfdetr_detector import SIZES
from perception.detector.train import git_commit, only_classes, train
from perception.labeling.sam3_labels import REPO, check_clips, label


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def audit(dataset: Path, cfg: dict, *, check_images: bool = True) -> dict:
    """Require complete splits, valid boxes, and coverage of every target class."""
    labeling = yaml.safe_load((REPO / cfg["final_run"]["labeling_config"]).read_text())
    clips = {s: (REPO / f).read_text().split() for s, f in labeling["clips"].items()}
    check_clips(clips)
    if set(clips["test"]) & set(clips["train"] + clips["valid"]):
        raise ValueError("test clips overlap training/validation")
    report = {"git_commit": git_commit(), "splits": {}}
    opts, settings = cfg["labels"], cfg["final_run"]
    for split in ("train", "valid"):
        raw = (dataset / split / "_annotations.coco.json").read_bytes()
        coco = only_classes(json.loads(raw), opts["classes"], opts.get("rename"))
        images = {i["id"]: i for i in coco["images"]}
        names = [i["file_name"] for i in images.values()]
        if len(images) != len(coco["images"]) or len(set(names)) != len(names):
            raise ValueError(f"{split}: duplicate image IDs or paths")
        videos = {Path(n).parent.as_posix() for n in names}
        if videos != set(clips[split]):
            raise ValueError(f"{split}: expected all {len(clips[split])} clips, got {len(videos)}")
        for image in images.values():
            path = dataset / split / image["file_name"]
            if not path.resolve().is_relative_to((dataset / split).resolve()) or not path.is_file():
                raise ValueError(f"missing or unsafe image: {path}")
            if check_images:
                from PIL import Image

                with Image.open(path) as picture:
                    if picture.size != (image["width"], image["height"]):
                        raise ValueError(f"image dimensions disagree with annotations: {path}")
                    picture.verify()
        counts, seen, sizes = Counter(), defaultdict(set), defaultdict(list)
        classes = {c["id"]: c["name"] for c in coco["categories"]}
        for ann in coco["annotations"]:
            image = images[ann["image_id"]]
            x, y, w, h = ann["bbox"]
            if not all(math.isfinite(v) for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0:
                raise ValueError(f"{split}: invalid box {ann['id']}")
            if x + w > image["width"] + 1 or y + h > image["height"] + 1:
                raise ValueError(f"{split}: box outside image {ann['id']}")
            name = classes[ann["category_id"]]
            counts[name] += 1
            seen[name].add(Path(image["file_name"]).parent.as_posix())
            resolution = cfg["model_options"]["resolution"]
            sizes[name].append(
                min(w * resolution / image["width"], h * resolution / image["height"])
            )
        rows = {}
        for name in opts["classes"]:
            side = sorted(sizes[name])
            rows[name] = {"boxes": counts[name], "videos": len(seen[name])}
            rows[name]["median_short_side_at_model_px"] = side[len(side) // 2] if side else None
            if counts[name] < settings[f"min_{split}_boxes"]:
                raise ValueError(f"{split}: too few {name} boxes: {counts[name]}")
            if len(seen[name]) < settings[f"min_{split}_videos"]:
                raise ValueError(f"{split}: {name} occurs in too few videos: {len(seen[name])}")
        report["splits"][split] = {
            "images": len(images),
            "videos": len(videos),
            "classes": rows,
            "labels_sha256": hashlib.sha256(raw).hexdigest(),
        }
    return report


def make_view(dataset: Path, split: str, view: Path, cfg: dict, *, sample: bool = False) -> None:
    """Target-class view; cached SAM 3 labels stay unchanged."""
    coco = json.loads((dataset / split / "_annotations.coco.json").read_text())
    coco = only_classes(coco, cfg["labels"]["classes"], cfg["labels"].get("rename"))
    if sample:
        groups = defaultdict(set)
        for ann in coco["annotations"]:
            groups[ann["category_id"]].add(ann["image_id"])
        rng = random.Random(cfg["final_run"]["seed"])
        ids = set()
        for group in sorted(groups):
            pool = sorted(groups[group])
            ids.update(
                rng.sample(pool, min(len(pool), cfg["final_run"]["sanity_images_per_class"]))
            )
        coco["images"] = [i for i in coco["images"] if i["id"] in ids]
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    folder = view / split
    folder.mkdir(parents=True, exist_ok=True)
    for image in coco["images"]:
        target = folder / image["file_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((dataset / split / image["file_name"]).resolve())
    write_json(folder / "_annotations.coco.json", coco)


def sanity(dataset: Path, cfg: dict, out: Path) -> dict:
    """Score COCO and the remapped head before ANY optimizer updates, at the same resolution."""
    import rfdetr

    size = getattr(rfdetr, SIZES[cfg["model"]])
    classes = cfg["labels"]["classes"]
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(classes)]
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        make_view(dataset, "valid", view, cfg, sample=True)
        for kind in ("original", "remapped"):
            options = dict(cfg["model_options"])
            if kind == "remapped":
                weights = size(**options).model_config.pretrain_weights
                options["pretrain_weights"] = str(
                    coco_start_weights(weights, categories, cfg["coco_start"], view / "start.pth")
                )
                options["num_classes"] = len(classes)
            model = size(**options)
            if kind == "remapped":
                model.model.class_names = classes
            ev = evaluate(model, view, "valid", damaged=False, rename=cfg["labels"].get("rename"))
            scores[kind] = summarize(ev.eval["precision"], classes)
            del model
            gc.collect()
    write_json(out / "initialization.json", scores)
    for name in classes:
        before, after = (scores[k][name]["AP"] for k in ("original", "remapped"))
        if before is None or after is None:
            raise ValueError(f"initialization check has no labels for {name}")
        print(f"Before training: {name}: original={before:.4f}, remapped={after:.4f}", flush=True)
        if after < before - cfg["final_run"]["sanity_max_ap_drop"]:
            raise ValueError(
                f"{name}: remapped model regresses BEFORE training; inspect initialization.json"
            )
    return scores


def score(cfg: dict, data_root: Path, drive: Path, out: Path) -> None:
    """Final evaluation of the validation-selected checkpoint."""
    checkpoint = out / "checkpoint_best_total.pth"
    run = json.loads((out / "run.json").read_text())
    if run["config"] != cfg or "best_val" not in run or not checkpoint.is_file():
        raise ValueError("training is not finished; refusing to score an old/incomplete checkpoint")
    dataset = label(
        config=cfg["final_run"]["labeling_config"],
        data_root=data_root,
        backup=drive / "data",
        splits=("test",),
    )
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        make_view(dataset, "test", view, cfg)
        compare(
            cfg["model"],
            view,
            out / "scores_test.json",
            checkpoint,
            split="test",
            model_options=cfg["model_options"],
            rename=cfg["labels"].get("rename"),
        )
    golden = yaml.safe_load((REPO / cfg["final_run"]["golden_config"]).read_text())
    golden_dir = drive / "data" / golden["dataset"]
    if not (golden_dir / golden["split"] / "_annotations.coco.json").is_file():
        print(
            "Training and SAM 3 test scores saved. Golden A is missing at",
            golden_dir,
            "\nAdd the shared Drive shortcut and rerun only the final scoring cell.",
            flush=True,
        )
        return
    result = compare(
        cfg["model"],
        golden_dir,
        out / "scores_golden_A.json",
        checkpoint,
        split=golden["split"],
        rename=golden["rename"],
        model_options=cfg["model_options"],
    )
    print("Golden A is a final human-label evaluation. No tuning or automatic deployment.")
    print(json.dumps(result["gain"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "score"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--drive", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    settings = cfg["final_run"]
    if importlib.metadata.version("rfdetr") != settings["rfdetr_version"]:
        raise ValueError(f"install rfdetr[train]=={settings['rfdetr_version']} before this run")
    out = args.drive / "runs" / f"{cfg['name']}-s{settings['seed']}"
    dataset = args.data_root / cfg["dataset"]
    if args.phase == "prepare":
        label(
            config=settings["labeling_config"],
            data_root=args.data_root,
            backup=args.drive / "data",
            splits=("train", "valid"),
        )
        report = audit(dataset, cfg)
        write_json(out / "audit.json", report)
        print(json.dumps(report, indent=2), flush=True)
        sanity(dataset, cfg, out)
        write_json(out / "preflight.json", {"config": cfg, "audit": report})
    elif args.phase == "train":
        preflight = json.loads((out / "preflight.json").read_text())
        if preflight != {"config": cfg, "audit": audit(dataset, cfg, check_images=False)}:
            raise ValueError("settings/data/code changed after preflight: rerun prepare")
        result = train(args.config, args.data_root, seed=settings["seed"], out_dir=out)
        import wandb

        tracking = wandb.run or wandb.init(
            project=cfg["train"]["project"], name=cfg["train"]["run"], dir=str(out), config=result
        )
        tracking.config.update(result, allow_val_change=True)
        artifact = wandb.Artifact(cfg["name"], type="model", metadata={"git_commit": git_commit()})
        artifact.add_file(str(out / "checkpoint_best_total.pth"))
        artifact.add_file(str(out / "run.json"))
        tracking.log_artifact(artifact)
        tracking.finish()
    else:
        score(cfg, args.data_root, args.drive, out)


if __name__ == "__main__":
    main()
